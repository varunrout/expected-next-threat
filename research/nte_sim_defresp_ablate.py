"""Scenario Simulator S1, step 3 add-on: does the defender model RESPOND to attacker movement, or only extrapolate better?

(a) Ablation: same model without any future information (ball, carrier and nearest-attacker future
    displacement removed), i.e. a pure forecaster. 5 folds grouped by match (cheaper than LOMO; the
    full model is refitted under the same folds so the comparison is like for like).
(b) Response slope: for near-ball defenders, shift the nearest attacker's future 1 s displacement by
    +/- 2 m along x and along y (mirrored-out frame) and record the change in the predicted defender
    displacement (finite-difference slope; 1 = moves one for one with the attacker).
Writes nte_out/nte_sim_defresp_ablate.json.
"""
import json, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from nte_common import OUT
from nte_sim_defresp import build, PM

rng = np.random.default_rng(9)
FUT = ["bfx", "bfy", "cfx", "cfy", "a0_fx", "a0_fy", "a1_fx", "a1_fy", "a2_fx", "a2_fy"]

if __name__ == "__main__":
    P = pd.read_parquet(OUT / "nte_sim_pf.parquet")
    Fs, Ts, Ms = [], [], []
    for mid, g in P.groupby("match_id"):
        g = g[(g.frame % 4) == (g.frame.min() % 4)]
        F, T, M = build(g); Fs.append(F); Ts.append(T); Ms.append(M)
    del P
    F = pd.concat(Fs); T = pd.concat(Ts); M = pd.concat(Ms)
    full = list(F.columns); nofut = [c for c in full if c not in FUT]
    ms = np.sort(M.match_id.unique()); folds = np.array_split(rng.permutation(ms), 5)
    err = {"full": np.zeros(len(F)), "nofut": np.zeros(len(F))}
    slopes = []
    for k, fm in enumerate(folds):
        te = M.match_id.isin(fm).values
        tri = np.where(~te)[0]; tri = rng.choice(tri, min(200000, len(tri)), replace=False)
        for name, cols in (("full", full), ("nofut", nofut)):
            px = lgb.LGBMRegressor(**PM).fit(F.iloc[tri][cols], T.dx.values[tri])
            py = lgb.LGBMRegressor(**PM).fit(F.iloc[tri][cols], T.dy.values[tri])
            err[name][te] = np.hypot(px.predict(F[te][cols]) - T.dx.values[te], py.predict(F[te][cols]) - T.dy.values[te])
            if name == "full":
                nb = np.where(te & M.near.values)[0]; nb = rng.choice(nb, min(5000, len(nb)), replace=False)
                X0 = F.iloc[nb][cols]
                out = {}
                for ax_, col in (("x", "a0_fx"), ("y", "a0_fy")):
                    Xp = X0.copy(); Xm = X0.copy(); Xp[col] += 2; Xm[col] -= 2
                    out[f"slope_dx_wrt_a0_f{ax_}"] = (px.predict(Xp) - px.predict(Xm)) / 4
                    out[f"slope_dy_wrt_a0_f{ax_}"] = (py.predict(Xp) - py.predict(Xm)) / 4
                d0 = X0.a0_d.values
                slopes.append(pd.DataFrame(out).assign(a0_d=d0))
        print("fold", k, file=sys.stderr, flush=True)
    near = M.near.values
    rep = dict(
        near_ball=dict(median_full=round(float(np.median(err["full"][near])), 3), median_nofuture=round(float(np.median(err["nofut"][near])), 3)),
        far_side=dict(median_full=round(float(np.median(err["full"][~near])), 3), median_nofuture=round(float(np.median(err["nofut"][~near])), 3)))
    Sl = pd.concat(slopes)
    band = pd.cut(Sl.a0_d, [0, 3, 6, 10, 60])
    rep["response_slope_near_ball"] = {str(b): {c: round(float(g[c].mean()), 3) for c in Sl.columns if c.startswith("slope")} | {"n": int(len(g))}
                                       for b, g in Sl.groupby(band)}
    rep["response_slope_near_ball_all"] = {c: round(float(Sl[c].mean()), 3) for c in Sl.columns if c.startswith("slope")}
    (OUT / "nte_sim_defresp_ablate.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
