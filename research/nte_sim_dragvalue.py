"""Scenario Simulator S1, step 5: drag value (level 1) and whether it comes before real danger.

Drags: follows from step 1 (nte_sim_drags.parquet). Contrast: same run types where a defender was within
5 m at the start but did not follow ("non-follows").
Evaluation frame fe: the latest frame in [f0 + 0.5 s, f1] at which a teammate (not the runner) has the ball.
Ghost: the dragged defender stays where he stood at run start (frames after f0 pinned to his f0 position;
everything else real). Engine fold models never saw the match.
Drag value DV = ENTx(real) - ENTx(ghost), where ENTx = ENT_full minus the runner's own pass term
P(pass) x P(runner) x xT(runner target). Positive DV: the follow left more danger for teammates.
Targets from fe, same team possession, h = 3 and 5 s: box entry (ball), shot, big xT gain (>= 90th
percentile of 5 s gains over carrier frames); "teammate danger" = the first danger moment comes before
the runner has the ball again. Test: logistic regression of teammate danger on z(ENT_full real),
z(ball xT) and z(DV); odds ratio per SD of DV with a match-bootstrap 95% CI (1000), plus grouped-fold
AUC gain of adding DV (5 folds grouped by match). All associations.
Writes nte_out/nte_sim_dragvalue.json and nte_out/nte_sim_dragvalue_events.parquet.
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from nte_common import MatchTrack, OUT, FPS, xt_at
from nte_sim_engine import Ctx, engine, synth_from, real_block

H = FPS
rng = np.random.default_rng(13)


def ghost_block(M, fe, f0, k):
    b = real_block(M, fe)
    fs = np.arange(fe - H, fe + 1)
    pin = fs > f0
    b["X"][pin, k] = M.X[f0, k]; b["Y"][pin, k] = M.Y[f0, k]
    return b


if __name__ == "__main__":
    cx_ = Ctx(); pp = cx_.pp; xt = cx_.xt
    R = pd.read_parquet(OUT / "nte_sim_drags.parquet")
    R = R[R.has_cand].copy()
    R["group"] = np.where(R.follow, "follow", "nonfollow")
    shots = pp[pp.end_type == "shot"].groupby("tp").frame_end.apply(np.sort).to_dict()
    tpend = pp.groupby("tp").frame_end.max().to_dict()
    gains_all = []
    rows = []
    for mid, g in R.groupby("match_id"):
        M = MatchTrack(mid, cx_.players); L, W = cx_.matches.at[mid, "pitch_length"], cx_.matches.at[mid, "pitch_width"]
        mod = cx_.MOD[cx_.fold_of[mid]]
        pm = pp[pp.match_id == mid]
        inbox = lambda x, y: (x > L / 2 - 16.5) & (np.abs(y) < 20.16)
        # big-xT threshold sample: random carrier frames of this match
        for r in pm.sample(min(300, len(pm)), random_state=1).itertuples():
            f = int(r.frame_start); s = 1 if r.attacking_side == "left_to_right" else -1
            f1 = min(f + 5 * H, int(tpend[r.tp]), M.nf - 1)
            xs, ys = M.BX[f + 1:f1 + 1] * s, M.BY[f + 1:f1 + 1] * s; m = ~np.isnan(xs)
            if m.any() and not np.isnan(M.BX[f]):
                gains_all.append(max(0.0, xt_at(xt, xs[m], ys[m], L, W).max() - xt_at(xt, np.array([M.BX[f] * s]), np.array([M.BY[f] * s]), L, W)[0]))
        ev = []
        for r in g.itertuples():
            rs = M.slot[r.player_id]
            cand = pm[(pm.team_id == r.team_id) & (pm.player_id != r.player_id) & (pm.frame_end >= r.f0 + 5) & (pm.frame_start <= r.f1)]
            if not len(cand):
                continue
            c = cand.sort_values("frame_start").iloc[-1]
            fe = int(min(r.f1, c.frame_end))
            if fe < max(r.f0 + 5, c.frame_start) or fe - H < 0 or fe + 5 * H >= M.nf:
                continue
            ks = M.slot.get(c.player_id)
            if ks is None or np.isnan(M.X[fe, ks]):
                continue
            ev.append(dict(event_id=r.event_id, group=r.group, subtype=r.subtype, team=r.team, fe=fe, f0=int(r.f0), f1=int(r.f1),
                           rs=rs, ds=int(r.def_slot), cs=ks, tob=(fe - c.frame_start) / FPS, tp=int(c.tp),
                           sign=1 if c.attacking_side == "left_to_right" else -1, targeted=r.targeted, received=r.received,
                           proj=r.proj, def_det=r.def_det))
        if not ev:
            continue
        E = pd.DataFrame(ev)
        cs = E.cs.values; tm = M.team[cs]; sg = E.sign.values.astype(float); tob = E.tob.values.astype(float)
        Sr, fr = synth_from(M, [real_block(M, f) for f in E.fe])
        Sg, fg = synth_from(M, [ghost_block(M, f, f0, k) for f, f0, k in zip(E.fe, E.f0, E.ds)])
        er = engine(cx_, Sr, fr, cs, tm, sg, tob, L, W, mod, drop_slot=E.rs.values)
        eg = engine(cx_, Sg, fg, cs, tm, sg, tob, L, W, mod, drop_slot=E.rs.values)
        E["ent_real"] = er["ent_full"]; E["ent_ghost"] = eg["ent_full"]
        E["entx_real"] = er["ent_x"]; E["entx_ghost"] = eg["ent_x"]; E["runner_real"] = er["runner_term"]; E["runner_ghost"] = eg["runner_term"]
        E["xt_ball"] = er["xt_ball"]; E["match_id"] = mid
        E["dv"] = E.entx_real - E.entx_ghost; E["dv_total"] = E.ent_real - E.ent_ghost
        E["def_move"] = np.hypot(M.X[E.fe, E.ds] - M.X[E.f0, E.ds], M.Y[E.fe, E.ds] - M.Y[E.f0, E.ds])
        # targets
        runner_pp = pm[pm.player_id.isin(M.pids[E.rs.unique()])]
        for h in (3, 5):
            for nm in ("box", "shot", "big", "any", "mate_any", "mate_boxshot"):
                E[f"{nm}{h}"] = 0
        E["dxt5"] = 0.0
        for h in (3, 5):
            for nm in ("_gx", "_fbig", "_fbs", "_runner_first"):
                E[f"{nm}{h}"] = np.nan
        for i, r in E.iterrows():
            f0 = int(r.fe); s = r.sign; end = int(tpend[r.tp])
            sh = shots.get(r.tp, np.array([]))
            rp = runner_pp[runner_pp.player_id == M.pids[r.rs]].frame_start.values
            for h in (3, 5):
                f1 = min(f0 + h * H, end, M.nf - 1)
                fs = np.arange(f0 + 1, f1 + 1)
                xs, ys = M.BX[fs] * s, M.BY[fs] * s; m = ~np.isnan(xs)
                fb = fs[m][inbox(xs[m], ys[m])] if m.any() else np.array([])
                xt0 = r.xt_ball
                gx = xt_at(xt, xs[m], ys[m], L, W) - xt0 if m.any() else np.array([])
                if h == 5:
                    E.at[i, "dxt5"] = max(0.0, gx.max()) if len(gx) else 0.0
                fsh = sh[(sh > f0) & (sh <= f0 + h * H)]
                E.at[i, f"box{h}"] = int(len(fb) > 0); E.at[i, f"shot{h}"] = int(len(fsh) > 0)
                E.at[i, f"_gx{h}"] = gx.max() if len(gx) else 0.0
                E.at[i, f"_fbig{h}"] = fs[m][np.argmax(gx)] if len(gx) else np.nan
                firsts = [x for x in (fb.min() if len(fb) else None, fsh.min() if len(fsh) else None) if x is not None]
                E.at[i, f"_fbs{h}"] = min(firsts) if firsts else np.nan
                E.at[i, f"_runner_first{h}"] = rp[(rp > f0) & (rp <= f1)].min() if ((rp > f0) & (rp <= f1)).any() else np.nan
        rows.append(E)
        print(mid, len(E), file=sys.stderr, flush=True)
    E = pd.concat(rows, ignore_index=True)
    thr = float(np.percentile(gains_all, 90))
    for h in (3, 5):
        E[f"big{h}"] = (E[f"_gx{h}"] >= thr).astype(int)
        fbig = np.where(E[f"big{h}"] == 1, E[f"_fbig{h}"], np.nan)
        fd = np.fmin(E[f"_fbs{h}"].values, fbig)
        E[f"any{h}"] = np.isfinite(fd).astype(int)
        rf = E[f"_runner_first{h}"].values
        before = ~(np.isfinite(rf) & (rf <= np.nan_to_num(fd, nan=-1)))
        E[f"mate_any{h}"] = (np.isfinite(fd) & before).astype(int)
        fbs = E[f"_fbs{h}"].values
        E[f"mate_boxshot{h}"] = (np.isfinite(fbs) & ~(np.isfinite(rf) & (rf <= np.nan_to_num(fbs, nan=-1)))).astype(int)
    E.to_parquet(OUT / "nte_sim_dragvalue_events.parquet")

    F = E[E.group == "follow"].reset_index(drop=True)
    mids = F.match_id.unique(); gi = {m: np.where(F.match_id.values == m)[0] for m in mids}

    def zs(v):
        return (v - v.mean()) / (v.std() + 1e-12)

    def fit_or(D, y, extra=("dv",)):
        X = np.c_[zs(D.ent_real.values), zs(D.xt_ball.values)] if True else None
        X = np.c_[X] if not extra else np.c_[X, np.column_stack([zs(D[e].values) for e in extra])]
        if D[y].nunique() < 2:
            return np.nan
        m = LogisticRegression(C=1e6, max_iter=2000).fit(X, D[y])
        return float(np.exp(m.coef_[0][-1]))

    def lomo_auc(D, y):
        p0 = np.zeros(len(D)); p1 = np.zeros(len(D))
        X0 = np.c_[zs(D.ent_real.values), zs(D.xt_ball.values)]; X1 = np.c_[X0, zs(D.dv.values)]  # standardised (raw ENT ~0.01 is shrunk to 0 by the default L2)
        um = np.sort(D.match_id.unique()); fl = np.array_split(np.random.default_rng(0).permutation(um), 5)
        for fm in fl:  # 5 folds grouped by match (leave-one-match-out gives AUC < 0.5 with so few positives)
            te = D.match_id.isin(fm).values
            if D[y][~te].nunique() < 2:
                continue
            p0[te] = LogisticRegression(max_iter=2000).fit(X0[~te], D[y][~te]).predict_proba(X0[te])[:, 1]
            p1[te] = LogisticRegression(max_iter=2000).fit(X1[~te], D[y][~te]).predict_proba(X1[te])[:, 1]
        return p0, p1

    rep = dict(big_xt_threshold=round(thr, 4), n_events=E.group.value_counts().to_dict(),
               n_follow_by_type=F.subtype.value_counts().to_dict())
    rep["dv_follow"] = dict(mean=round(float(F.dv.mean()), 5), median=round(float(F.dv.median()), 5),
                            share_positive=round(float((F.dv > 0).mean()), 3),
                            mean_ci=[round(float(np.percentile([F.dv.values[np.concatenate([gi[m] for m in rng.choice(mids, len(mids))])].mean() for _ in range(1000)], q)), 5) for q in (2.5, 97.5)],
                            mean_rel_to_entx=round(float(F.dv.mean() / F.entx_real.mean()), 3),
                            p10_p90=[round(float(F.dv.quantile(.1)), 5), round(float(F.dv.quantile(.9)), 5)],
                            by_type=F.groupby("subtype").dv.agg(["mean", "median", "size"]).round(5).to_dict("index"))
    NF = E[E.group == "nonfollow"]
    rep["dv_nonfollow"] = dict(mean=round(float(NF.dv.mean()), 5), median=round(float(NF.dv.median()), 5),
                               mean_abs=round(float(NF.dv.abs().mean()), 5))
    rep["dv_follow_mean_abs"] = round(float(F.dv.abs().mean()), 5)
    rep["base_rates_follow"] = {c: round(float(F[c].mean()), 3) for c in ("mate_any3", "mate_any5", "mate_boxshot5", "any5", "box5", "shot5", "big5")}
    tests = {}
    for y in ("mate_any3", "mate_any5", "mate_boxshot5", "any5"):
        orv = fit_or(F, y)
        bs = []
        for _ in range(1000):
            ix = np.concatenate([gi[m] for m in rng.choice(mids, len(mids))])
            v = fit_or(F.iloc[ix].reset_index(drop=True), y)
            if np.isfinite(v):
                bs.append(v)
        p0, p1 = lomo_auc(F, y)
        a0, a1 = roc_auc_score(F[y], p0), roc_auc_score(F[y], p1)
        dd = []
        for _ in range(1000):
            ix = np.concatenate([gi[m] for m in rng.choice(mids, len(mids))])
            yy = F[y].values[ix]
            if yy.min() == yy.max():
                continue
            dd.append(roc_auc_score(yy, p1[ix]) - roc_auc_score(yy, p0[ix]))
        tests[y] = dict(n_pos=int(F[y].sum()), or_per_sd_dv=[round(orv, 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                        auc_base=round(a0, 3), auc_with_dv=round(a1, 3),
                        auc_gain=[round(a1 - a0, 4), round(float(np.percentile(dd, 2.5)), 4), round(float(np.percentile(dd, 97.5)), 4)])
    rep["tests_follow"] = tests
    # pooled (follow + nonfollow) as sensitivity: more events, DV near 0 for non-follows by construction
    A = E.reset_index(drop=True); mA = A.match_id.unique(); gA = {m: np.where(A.match_id.values == m)[0] for m in mA}
    orv = fit_or(A, "mate_any5")
    bs = [fit_or(A.iloc[np.concatenate([gA[m] for m in rng.choice(mA, len(mA))])].reset_index(drop=True), "mate_any5") for _ in range(500)]
    rep["pooled_mate_any5_or_per_sd_dv"] = [round(orv, 3), round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3)]
    # quartile description (follows)
    q = pd.qcut(F.dv, 4, labels=False, duplicates="drop")
    rep["follow_mate_any5_by_dv_quartile"] = F.groupby(q).mate_any5.mean().round(3).to_dict()
    rep["follow_ent_real_by_dv_quartile"] = F.groupby(q).ent_real.mean().round(4).to_dict()
    (OUT / "nte_sim_dragvalue.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
