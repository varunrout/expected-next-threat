"""Step 3: does ENT or UD predict real danger in the next 3 to 5 s beyond ball location and ball xT?

Unit: 0.2 s frames with a carrier, ball outside the opponent box, from team possessions
(stitched as in dat_audit.py). Possession weights 1/n frames, so each possession counts once.
Targets within the same team possession, horizon h in {3, 5} s:
  box   : ball enters the opponent penalty area
  shot  : a shot is taken (player-possession end_type == shot, at frame_end)
  bigxt : max ball xT over the window minus current ball xT >= 90th percentile of gains
  any   : box or shot or bigxt
  dxt   : continuous max xT gain (R^2)
Feature sets (LightGBM, 5 folds grouped by match):
  A     : ball x, ball y, |ball y|, ball xT                        (spec baseline)
  A+E, A+U (UD abs + share), A+E+U
  N     : A + naive tracking controls (max and mean teammate xT, distance-only ENT)
  N+E+U : does the movement-aware engine add beyond naive summaries of the same frame?
Gains are AUC (or R^2) differences with 95% match-bootstrap CIs (1000 resamples, predictions fixed).
Sensitivity: UD under 8 alternative (v_ball, v_def, tau) settings; frames with high
detection (ENT-weighted candidate detection >= 0.8 and ball detected).
All results are associations.
"""
import json, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, r2_score
from nte_common import load_events, stitch_possessions, xt_at, OUT, FPS

rng = np.random.default_rng(0)
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.9, verbose=-1, n_jobs=2)


def build_targets(F, pp, xt):
    shots = pp[pp.end_type == "shot"].groupby("tp").frame_end.apply(np.sort).to_dict()
    tpend = pp.groupby("tp").frame_end.max().to_dict()
    F = F.sort_values(["match_id", "frame"]).reset_index(drop=True)
    inbox = lambda x, y, L: (x > L / 2 - 16.5) & (np.abs(y) < 20.16)
    F["in_box"] = inbox(F.bx.values, F.by.values, F.L.values)
    out = {f"{t}{h}": np.zeros(len(F), np.int8) for t in ("box", "shot") for h in (3, 5)}
    for h in (3, 5):
        out[f"dxt{h}"] = np.zeros(len(F))
    # ball trajectory per possession from the 0.2 s carrier frames is too sparse when the ball is in
    # flight, so use the full 10 fps ball track from the frames table
    from nte_common import D
    for mid, g in F.groupby("match_id"):
        fr = pd.read_parquet(D / "frames" / f"match_id={mid}", columns=["frame", "ball_x", "ball_y"]).set_index("frame")
        nf = int(fr.index.max()) + 1
        bx = np.full(nf, np.nan); by = np.full(nf, np.nan)
        bx[fr.index.values] = fr.ball_x.values; by[fr.index.values] = fr.ball_y.values
        L, W = g.L.iloc[0], g.W.iloc[0]
        for i, r in zip(g.index.values, g[["frame", "tp", "sign", "xt_ball"]].itertuples(index=False)):
            f0 = int(r.frame); end = int(tpend[r.tp])
            sh = shots.get(r.tp, np.array([]))
            for h in (3, 5):
                f1 = min(f0 + h * FPS, end, nf - 1)
                xs = bx[f0 + 1:f1 + 1] * r.sign; ys = by[f0 + 1:f1 + 1] * r.sign
                m = ~np.isnan(xs)
                if m.any():
                    out[f"box{h}"][i] = inbox(xs[m], ys[m], L).any()
                    out[f"dxt{h}"][i] = max(0.0, xt_at(xt, xs[m], ys[m], L, W).max() - r.xt_ball)
                out[f"shot{h}"][i] = np.any((sh > f0) & (sh <= f0 + h * FPS))
    for k, v in out.items():
        F[k] = v
    for h in (3, 5):
        thr = np.quantile(F[f"dxt{h}"], 0.9)
        F[f"bigxt{h}"] = (F[f"dxt{h}"] >= max(thr, 1e-9)).astype(np.int8)
        F[f"any{h}"] = ((F[f"box{h}"] + F[f"shot{h}"] + F[f"bigxt{h}"]) > 0).astype(np.int8)
    return F


def cv_preds(F, feats, target, cls, folds):
    pr = np.zeros(len(F))
    for fm in folds:
        te = F.match_id.isin(fm).values
        mdl = (lgb.LGBMClassifier if cls else lgb.LGBMRegressor)(**PARAMS)
        mdl.fit(F.loc[~te, feats], F.loc[~te, target], sample_weight=F.w[~te])
        pr[te] = mdl.predict_proba(F.loc[te, feats])[:, 1] if cls else mdl.predict(F.loc[te, feats])
    return pr


def compare(F, base, extra, target, cls, folds, nboot=1000, cache=None):
    key_b = (tuple(base), target); key_x = (tuple(extra), target)
    pa = cache.get(key_b) if cache is not None and key_b in cache else cv_preds(F, base, target, cls, folds)
    pb = cache.get(key_x) if cache is not None and key_x in cache else cv_preds(F, extra, target, cls, folds)
    if cache is not None:
        cache[key_b] = pa; cache[key_x] = pb
    y = F[target].values; w = F.w.values
    met = (lambda i, p: roc_auc_score(y[i], p[i], sample_weight=w[i])) if cls else (lambda i, p: r2_score(y[i], p[i], sample_weight=w[i]))
    allr = np.arange(len(F))
    a, b = met(allr, pa), met(allr, pb)
    by = {m: np.where(F.match_id.values == m)[0] for m in F.match_id.unique()}
    ms = np.array(list(by))
    ds = []
    for _ in range(nboot):
        i = np.concatenate([by[m] for m in rng.choice(ms, len(ms))])
        if cls and y[i].min() == y[i].max():
            continue
        ds.append(met(i, pb) - met(i, pa))
    return dict(base=round(a, 4), plus=round(b, 4), gain=round(b - a, 4),
                ci95=[round(float(np.percentile(ds, 2.5)), 4), round(float(np.percentile(ds, 97.5)), 4)])


def main():
    d, matches, players = load_events()
    pp, tp = stitch_possessions(d)
    xt = np.load(OUT / "nte_xt_grid.npy")
    F = pd.read_parquet(OUT / "nte_live_frames.parquet")
    F = build_targets(F, pp, xt)
    F = F[~F.in_box].reset_index(drop=True)
    F["w"] = 1.0 / F.groupby("tp").tp.transform("size")
    F["aby"] = F.by.abs()
    F.to_parquet(OUT / "nte_step3_frames.parquet")
    ms = F.match_id.unique().copy(); rng.shuffle(ms); folds = np.array_split(ms, 5)
    A = ["bx", "by", "aby", "xt_ball"]
    E = ["ent"]; U = ["ud_base", "uds_base"]
    N = A + ["max_mate_xt", "mean_mate_xt", "ent_dist"]
    rep = dict(n_frames=int(len(F)), n_possessions=int(F.tp.nunique()), n_matches=int(F.match_id.nunique()),
               base_rates={t: round(float(np.average(F[t], weights=F.w)), 4) for t in
                           ["box3", "box5", "shot3", "shot5", "bigxt3", "bigxt5", "any3", "any5"]},
               bigxt_threshold={h: round(float(np.quantile(F[f"dxt{h}"], 0.9)), 4) for h in (3, 5)})
    cache = {}
    res = {}
    for t in ["any3", "any5", "box3", "box5", "shot5", "bigxt5"]:
        res[t] = {"A+ENT": compare(F, A, A + E, t, True, folds, cache=cache),
                  "A+UD": compare(F, A, A + U, t, True, folds, cache=cache),
                  "A+ENT+UD": compare(F, A, A + E + U, t, True, folds, cache=cache),
                  "N (naive) v A": compare(F, A, N, t, True, folds, cache=cache),
                  "N+ENT+UD v N": compare(F, N, N + E + U, t, True, folds, cache=cache),
                  "N+UD v N+ENT": compare(F, N + E, N + E + U, t, True, folds, cache=cache)}
        print(t, json.dumps(res[t]), file=sys.stderr)
    for t in ["dxt3", "dxt5"]:
        res[t] = {"A+ENT+UD": compare(F, A, A + E + U, t, False, folds, cache=cache),
                  "N+ENT+UD v N": compare(F, N, N + E + U, t, False, folds, cache=cache)}
        print(t, json.dumps(res[t]), file=sys.stderr)
    rep["validity"] = res
    # sensitivity to reach-time assumptions (any5, A + ENT + UD_cfg v A + ENT)
    sens = {}
    for k in ["base", "vb12", "vb18", "vd6", "vd8", "tau03", "tau10", "def_fav", "att_fav"]:
        sens[k] = dict(share_ent_unguarded=round(float(np.average(F["uds_" + k], weights=F.w)), 4),
                       **compare(F, A + E, A + E + ["ud_" + k, "uds_" + k], "any5", True, folds, nboot=500, cache=cache))
        print("sens", k, sens[k], file=sys.stderr)
    rep["sensitivity_reach_any5_UD_over_A+ENT"] = sens
    # detection subsets
    hd = (F.det_w >= 0.8) & F.ball_det
    det = {}
    for name, mask in {"high_detection": hd, "low_detection": ~hd}.items():
        G = F[mask].reset_index(drop=True)
        G["w"] = 1.0 / G.groupby("tp").tp.transform("size")
        det[name] = dict(n_frames=int(len(G)),
                         **{f"any5 {lab}": compare(G, b, x, "any5", True, folds, nboot=500)
                            for lab, b, x in [("A+ENT+UD v A", A, A + E + U), ("N+ENT+UD v N", N, N + E + U)]})
        print("det", name, det[name], file=sys.stderr)
    rep["detection_subsets"] = det
    rep["share_frames_high_detection"] = round(float(hd.mean()), 4)
    # simple descriptive: danger rate by UD-share quintile within ball-xT tertile
    F["xt_t"] = pd.qcut(F.xt_ball.rank(method="first"), 3, labels=["low", "mid", "high"])
    F["ud_q"] = pd.qcut(F.uds_base.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    tab = F.groupby(["xt_t", "ud_q"], observed=True).apply(lambda g: np.average(g.any5, weights=g.w)).unstack().round(3)
    rep["any5_rate_by_balltxt_tertile_x_UDshare_quintile"] = tab.astype(float).to_dict(orient="index")
    (OUT / "nte_step3_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
