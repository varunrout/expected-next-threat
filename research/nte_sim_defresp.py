"""Scenario Simulator S1, step 3: defender response model.

Predicts each defender's 0.5 s and 1 s displacement from the frame at t plus the REAL movement of
the attackers and the ball over the next 1 s (the simulator's use case: attackers are given, defenders
respond). Lateral quantities are mirrored by the defender's own side (y_out = y * sign(y_def)).
Features:
  own      x, |y|, 1 s and 0.5 s velocity (fwd, out), speed
  ball     relative position, future 1 s displacement, ball speed now
  carrier  relative position, future 1 s displacement
  attackers the 3 nearest attackers at t: relative position, current 1 s velocity, future 1 s displacement
  role     distance to ball, rank of distance to ball among defenders (1 = nearest), goal-side of nearest
           attacker, x relative to the last defensive line, defender team's mean current velocity
  context  phase group
Model: LightGBM regressors for dx, dy_out (1 s) and dx5, dy5_out (0.5 s). Leave-one-match-out (20 folds).
Training uses a 0.4 s grid; evaluation uses every frame of the held-out match on that grid.
Baselines: frozen (no movement); constant velocity from the last 1 s and from the last 0.5 s.
Groups: near-ball (<= 15 m from the ball at t), far-side (> 15 m); goalkeepers excluded.
Median Euclidean error at 1 s with 95% match-bootstrap CIs on the paired difference.
Writes nte_out/nte_sim_defresp.json, nte_out/nte_sim_defpred.parquet (LOMO predictions),
nte_out/nte_sim_defresp_models.pkl (one model set per held-out match, for steps 4 and 5).
"""
import json, pickle, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from nte_common import OUT

rng = np.random.default_rng(5)
PH = {"build_up": 0, "create": 1, "finish": 2, "transition": 3, "quick_break": 3, "direct": 3}
PM = dict(n_estimators=150, learning_rate=0.1, num_leaves=63, min_child_samples=200, subsample=0.7, subsample_freq=1,
          colsample_bytree=0.8, verbose=-1, n_jobs=2)
TG = ["dx", "dy", "dx5", "dy5"]


def build(P):
    """Defender rows with features. P: player-frame table for one match."""
    P = P.sort_values(["frame", "slot"])
    fr = np.sort(P.frame.unique()); fi = np.searchsorted(fr, P.frame.values)
    slots = np.sort(P.slot.unique()); si = np.searchsorted(slots, P.slot.values)
    nF, K = len(fr), len(slots)

    def grid(col, fill=np.nan):
        a = np.full((nF, K), fill, np.float32); a[fi, si] = P[col].values; return a
    X, Y, VX, VY, DX, DY = (grid(c) for c in ("x", "y", "vx", "vy", "dx", "dy"))
    ATT = np.zeros((nF, K), bool); ATT[fi, si] = P.att.values
    GK = np.zeros((nF, K), bool); GK[fi, si] = P.gk.values
    VAL = ~np.isnan(X)
    attm = ATT & VAL & ~GK
    defm = ~ATT & VAL & ~GK
    D = P[~P.att.values & ~P.gk.values].copy()
    dfi = np.searchsorted(fr, D.frame.values); dsi = np.searchsorted(slots, D.slot.values)
    x, y = D.x.values, D.y.values
    s = np.where(y >= 0, 1.0, -1.0)
    # nearest attackers
    dist = np.hypot(X[dfi] - x[:, None], Y[dfi] - y[:, None])
    dist = np.where(attm[dfi], dist, np.inf)
    o = np.argsort(dist, axis=1)[:, :3]
    r = np.arange(len(D))
    F = dict(x=x, ay=np.abs(y), vx=D.vx.values, vy=D.vy.values * s, vx5=D.vx5.values, vy5=D.vy5.values * s,
             sp=np.hypot(D.vx.values, D.vy.values))
    F["bdx_rel"] = D.bx.values - x; F["bdy_rel"] = (D.by.values - y) * s
    F["bfx"] = D.bdx.values; F["bfy"] = D.bdy.values * s
    F["cdx_rel"] = D.cx.values - x; F["cdy_rel"] = (D.cy.values - y) * s
    F["cfx"] = D.cdx.values; F["cfy"] = D.cdy.values * s
    for j in range(3):
        k = o[:, j]
        ok = np.isfinite(dist[r, k])
        F[f"a{j}_d"] = np.where(ok, dist[r, k], 60)
        F[f"a{j}_rx"] = np.where(ok, X[dfi, k] - x, 0); F[f"a{j}_ry"] = np.where(ok, (Y[dfi, k] - y) * s, 0)
        F[f"a{j}_vx"] = np.where(ok, VX[dfi, k], 0); F[f"a{j}_vy"] = np.where(ok, VY[dfi, k] * s, 0)
        F[f"a{j}_fx"] = np.where(ok, DX[dfi, k], 0); F[f"a{j}_fy"] = np.where(ok, DY[dfi, k] * s, 0)
    F["a0_goalside"] = (x > F["a0_rx"] + x).astype(np.int8)
    dball = np.hypot(D.bx.values - x, D.by.values - y); F["dball"] = dball
    db_all = np.where(defm[dfi], np.hypot(X[dfi] - D.bx.values[:, None], Y[dfi] - D.by.values[:, None]), np.inf)
    F["rank_ball"] = (db_all < dball[:, None] - 1e-6).sum(1) + 1
    xd = np.where(defm[dfi], X[dfi], -np.inf)
    F["x_rel_line"] = x - xd.max(1)
    vxd = np.where(defm[dfi], VX[dfi], np.nan); vyd = np.where(defm[dfi], VY[dfi], np.nan)
    F["blk_vx"] = np.nanmean(vxd, 1); F["blk_vy"] = np.nanmean(vyd, 1) * s
    F["phase"] = D.phase.map(PH).fillna(4).values
    F = pd.DataFrame(F, index=D.index).astype(np.float32)
    T = pd.DataFrame(dict(dx=D.dx.values, dy=D.dy.values * s, dx5=D.dx5.values, dy5=D.dy5.values * s), index=D.index)
    meta = D[["match_id", "frame", "slot", "pid", "det0", "det1", "x", "y", "vx", "vy", "vx5", "vy5", "dx", "dy", "dx5", "dy5", "sign", "tp"]].copy()
    meta["s_out"] = s; meta["near"] = dball <= 15
    return F, T, meta


FEATS = None

if __name__ == "__main__":
    P = pd.read_parquet(OUT / "nte_sim_pf.parquet")
    Fs, Ts, Ms = [], [], []
    for mid, g in P.groupby("match_id"):
        g = g[(g.frame % 4) == (g.frame.min() % 4)]  # 0.4 s grid
        F, T, M = build(g); Fs.append(F); Ts.append(T); Ms.append(M)
        print("built", mid, len(F), file=sys.stderr, flush=True)
    del P
    F = pd.concat(Fs); T = pd.concat(Ts); M = pd.concat(Ms)
    FEATS = list(F.columns)
    ms = np.sort(M.match_id.unique())
    pred = np.zeros((len(F), 4), np.float32); models = {}
    mvals = M.match_id.values
    for mid in ms:
        te = mvals == mid
        tri = np.where(~te)[0]; tri = rng.choice(tri, min(200000, len(tri)), replace=False)
        mm = {}
        for j, t in enumerate(TG):
            m = lgb.LGBMRegressor(**PM).fit(F.iloc[tri], T[t].values[tri])
            pred[te, j] = m.predict(F[te]); mm[t] = m
        models[int(mid)] = mm
        print("fold", mid, file=sys.stderr, flush=True)
    with open(OUT / "nte_sim_defresp_models.pkl", "wb") as fh:
        pickle.dump(dict(models=models, feats=FEATS), fh)
    M = M.copy()
    M["p_dx"], M["p_dy_out"], M["p_dx5"], M["p_dy5_out"] = pred.T
    s = M.s_out.values
    err_m = np.hypot(pred[:, 0] - T.dx.values, pred[:, 1] - T.dy.values)
    err_f = np.hypot(T.dx.values, T.dy.values)
    err_cv = np.hypot(M.vx.values - M.dx.values, M.vy.values - M.dy.values)
    err_cv5 = np.hypot(M.vx5.values - M.dx.values, M.vy5.values - M.dy.values)
    err_m5 = np.hypot(pred[:, 2] - T.dx5.values, pred[:, 3] - T.dy5.values)
    err_cv_05 = np.hypot(M.vx5.values * .5 - M.dx5.values, M.vy5.values * .5 - M.dy5.values)
    E = M[["match_id", "frame", "slot", "near", "det0", "det1"]].copy()
    E["model"], E["frozen"], E["cv1"], E["cv05"], E["model_05s"], E["cv_05s"] = err_m, err_f, err_cv, err_cv5, err_m5, err_cv_05
    M.to_parquet(OUT / "nte_sim_defpred.parquet")
    E.to_parquet(OUT / "nte_sim_deferr.parquet")

    def boot_diff(g, a, b, B=1000):
        """Median error a minus b, with match bootstrap (resample matches, pooled median)."""
        mids = g.match_id.unique(); gi = {m: g.index[g.match_id == m] for m in mids}
        A = g[a]; Bv = g[b]; out = []
        for _ in range(B):
            sm = rng.choice(mids, len(mids)); ix = np.concatenate([gi[m] for m in sm])
            out.append(np.median(A.loc[ix]) - np.median(Bv.loc[ix]))
        return [round(float(np.median(A) - np.median(Bv)), 3), round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]

    def summ(g):
        g = g.reset_index(drop=True)
        o = dict(n=int(len(g)))
        for c in ("model", "frozen", "cv1", "cv05", "model_05s", "cv_05s"):
            o[f"median_{c}"] = round(float(g[c].median()), 3)
        o["p90_model"] = round(float(g.model.quantile(.9)), 2); o["p90_cv05"] = round(float(g.cv05.quantile(.9)), 2)
        o["model_minus_cv05"] = boot_diff(g, "model", "cv05", 300)
        o["model_minus_cv1"] = boot_diff(g, "model", "cv1", 300)
        o["share_model_better_than_cv05"] = round(float((g.model < g.cv05).mean()), 3)
        o["per_match_median_ratio_model_cv05"] = g.groupby("match_id").apply(lambda h: h.model.median() / h.cv05.median()).describe().round(3).to_dict()
        return o

    rep = dict(n_rows=int(len(E)), near_ball=summ(E[E.near]), far_side=summ(E[~E.near]),
               near_ball_detected=summ(E[E.near & E.det0 & E.det1]), far_side_detected=summ(E[~E.near & E.det0 & E.det1]),
               far_side_undetected=summ(E[~E.near & ~(E.det0 & E.det1)]))
    imp = pd.Series(np.mean([models[m]["dx"].feature_importances_ for m in models], 0), index=FEATS).sort_values(ascending=False)
    rep["top_features_dx"] = imp.head(12).round(0).to_dict()
    (OUT / "nte_sim_defresp.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
