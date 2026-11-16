"""Step 1c: the LIVE receiver model, trained on every carrier frame (not only 0.2 s before release).

Why: the 0.2 s model is calibrated at 0.2 s but overconfident further from release
(nte_step1_lagcheck.py), and the engine is applied at every carrier frame.
Features: FEATS_ALL + t_on_ball (time since the carrier received the ball, known live).
Training frames: every 0.2 s from reception to 0.2 s before release (max 4 s before), each pass
weighted once. 5 folds grouped by match; temperature fitted on inner OOF of training matches.
Reports top-1, log-loss, candidate ECE and top-1 confidence ECE, overall (pass-weighted) and by
time-to-release bucket; match-bootstrap CIs on overall ECE. Compares with the 0.2 s model applied
live and with a distance-only logit trained on the same frames.
"""
import json, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize_scalar
from nte_common import OUT
from nte_features import build_live_train, FEATS_ALL
from nte_step1_receiver import PARAMS, gsoftmax, fit_clogit, dist_X

FEATS_LIVE = FEATS_ALL + ["t_on_ball"]
rng = np.random.default_rng(2)


def wece(p, y, w, bins):
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, weights=w, minlength=bins); s = np.bincount(b, weights=w * p, minlength=bins)
    o = np.bincount(b, weights=w * y, minlength=bins)
    nz = n > 0
    return float(np.abs(s[nz] - o[nz]).sum() / w.sum()), [
        dict(bin=int(i), w=round(float(n[i]), 1), mean_p=round(s[i] / n[i], 4), obs=round(o[i] / n[i], 4)) for i in np.where(nz)[0]]


def summarise(df):
    top = df.loc[df.groupby("g").p.idxmax()]
    yy = df[df.y == 1]
    e, cur = wece(df.p.values, df.y.values.astype(float), df.w.values, 15)
    e1, cur1 = wece(top.p.values, top.y.values.astype(float), top.w.values, 10)
    return dict(top1=round(float(np.average(top.y, weights=top.w)), 4),
                logloss=round(float(np.average(-np.log(np.clip(yy.p, 1e-12, 1)), weights=yy.w)), 4),
                ece_candidate=round(e, 4), ece_top1_conf=round(e1, 4),
                mean_top1_conf=round(float(np.average(top.p, weights=top.w)), 4)), cur, cur1


def fit_live(tr, ms_tr, n_inner=3):
    """LightGBM on FEATS_LIVE with temperature from inner OOF. Returns (model, T)."""
    inner = np.array_split(ms_tr, n_inner); oof = np.zeros(len(tr))
    for im in inner:
        it = tr.match_id.isin(im).values
        mm = lgb.LGBMClassifier(**PARAMS).fit(tr.loc[~it, FEATS_LIVE], tr.y[~it], sample_weight=tr.w[~it])
        oof[it] = mm.predict(tr.loc[it, FEATS_LIVE], raw_score=True)
    gt = pd.factorize(tr.frame_uid)[0]; yt = tr.y.values; wt = tr.w.values; m_ = yt == 1

    def nll(a):
        p = gsoftmax(a * oof, gt)
        return -np.average(np.log(np.clip(p[m_], 1e-12, 1)), weights=wt[m_])
    T = minimize_scalar(nll, bounds=(0.2, 3), method="bounded").x
    m = lgb.LGBMClassifier(**PARAMS).fit(tr[FEATS_LIVE], tr.y, sample_weight=tr.w)
    return m, T


if __name__ == "__main__":
    C = build_live_train()
    C.to_parquet(OUT / "nte_livecands.parquet")
    C = C.sort_values(["frame_uid", "slot"]).reset_index(drop=True)
    g = pd.factorize(C.frame_uid)[0]
    ms = np.sort(C.match_id.unique()); rng.shuffle(ms); folds = np.array_split(ms, 5)
    T0 = float(np.median(json.loads((OUT / "nte_step1_report_lag2.json").read_text())["temperatures"]))
    tr2 = pd.read_parquet(OUT / "nte_passcands_lag2.parquet")
    z_live = np.zeros(len(C)); z_02 = np.zeros(len(C)); z_d = np.zeros(len(C)); temps = []
    for fm in folds:
        te = C.match_id.isin(fm).values
        tr = C[~te]
        m, T = fit_live(tr, np.setdiff1d(ms, fm)); temps.append(T)
        z_live[te] = T * m.predict(C.loc[te, FEATS_LIVE], raw_score=True)
        m2 = lgb.LGBMClassifier(**PARAMS).fit(tr2.loc[~tr2.match_id.isin(fm), FEATS_ALL], tr2.y[~tr2.match_id.isin(fm)])
        z_02[te] = T0 * m2.predict(C.loc[te, FEATS_ALL], raw_score=True)
        b = fit_clogit(dist_X(tr), pd.factorize(tr.frame_uid)[0], tr.y.values)
        z_d[te] = dist_X(C[te]) @ b
        print("fold", round(T, 3), file=sys.stderr)
    rep = dict(n_passes=int(C.pass_uid.nunique()), n_frames=int(g.max() + 1), n_rows=int(len(C)),
               chance_top1=round(float(np.average(1 / C.groupby("frame_uid").size(), weights=C.groupby("frame_uid").w.first())), 4),
               temperatures=[round(t, 3) for t in temps])
    for name, z in [("live", z_live), ("model_0.2s_applied_live", z_02), ("distance_only", z_d)]:
        df = pd.DataFrame(dict(g=g, y=C.y.values, p=gsoftmax(z, g), w=C.w.values, lag=C.lag.values, mid=C.match_id.values))
        s, cur, cur1 = summarise(df)
        s["by_time_to_release"] = {}
        for lo, hi in [(0, 0.35), (0.35, 0.75), (0.75, 1.25), (1.25, 2.25), (2.25, 4.1)]:
            sub = df[(df.lag > lo) & (df.lag <= hi)].copy()
            sub["w"] = 1.0
            s["by_time_to_release"][f"{lo}-{hi}s"] = summarise(sub)[0] | dict(n_frames=int(sub.g.nunique()))
        if name == "live":
            s["reliability_candidate"] = cur; s["reliability_top1"] = cur1
            by = {m_: np.where(df.mid.values == m_)[0] for m_ in ms}
            eb = []
            for _ in range(300):
                idx = np.concatenate([by[m_] for m_ in rng.choice(ms, len(ms))])
                d2 = df.iloc[idx]
                top = d2.loc[d2.groupby("g").p.idxmax()]
                eb.append([wece(d2.p.values, d2.y.values.astype(float), d2.w.values, 15)[0],
                           wece(top.p.values, top.y.values.astype(float), top.w.values, 10)[0]])
            eb = np.array(eb)
            s["ece_candidate_ci95"] = [round(float(x), 4) for x in np.percentile(eb[:, 0], [2.5, 97.5])]
            s["ece_top1_ci95"] = [round(float(x), 4) for x in np.percentile(eb[:, 1], [2.5, 97.5])]
        rep[name] = s
        print(name, json.dumps({k: v for k, v in s.items() if not k.startswith("reliab")}), file=sys.stderr)
    (OUT / "nte_step1_live_report.json").write_text(json.dumps(rep, indent=1))
    json.dump(dict(folds=[list(map(int, f)) for f in folds], temps=[float(t) for t in temps]), open(OUT / "nte_live_folds.json", "w"))
