"""Scenario Simulator S1, step 3 add-on: does the defender response model reproduce FOLLOWING?

For each detected follow (step 1), at the first 0.2 s frame on or after run start, the dragged defender's
1 s displacement is predicted by the leave-one-match-out response model (step 3) twice:
  real   : with the runner's real future 1 s movement
  hold   : the runner's future movement set to zero (he does not run), everything else unchanged
Reported along the runner's 1 s direction: actual defender movement, predicted (real), predicted (hold),
and the response ratio (pred real - pred hold) / (runner's movement). A simulator that sampled a run
for this attacker would move the defender by roughly that ratio times the run.
Writes nte_out/nte_sim_followcheck.json.
"""
import json, pickle
import numpy as np, pandas as pd
from nte_common import OUT
from nte_sim_defresp import build

if __name__ == "__main__":
    R = pd.read_parquet(OUT / "nte_sim_drags.parquet"); R = R[R.follow].copy()
    MD = pickle.load(open(OUT / "nte_sim_defresp_models.pkl", "rb")); feats = MD["feats"]
    P = pd.read_parquet(OUT / "nte_sim_pf.parquet")
    rows = []
    for mid, g in R.groupby("match_id"):
        Pm = P[P.match_id == mid]
        fr = np.sort(Pm.frame.unique())
        mods = MD["models"][int(mid)]
        for r in g.itertuples():
            j = np.searchsorted(fr, r.f0)
            if j >= len(fr) or fr[j] - r.f0 > 4:
                continue
            f = fr[j]
            Pf = Pm[Pm.frame == f]
            F, T, M = build(Pf)
            hit = (M.slot.values == r.def_slot)
            if not hit.any():
                continue
            x = F[hit].iloc[[0]]; m = M[hit].iloc[0]
            # identify which of the 3 nearest attackers is the runner (same ordering as build)
            A = Pf[Pf.att & ~Pf.gk]
            dd = np.hypot(A.x.values - m.x, A.y.values - m.y); order = A.slot.values[np.argsort(dd)][:3]
            run_slot = A.slot.values[A.pid.values == r.player_id]
            if not len(run_slot) or run_slot[0] not in order:
                continue
            k = int(np.where(order == run_slot[0])[0][0])
            ra = A[A.slot == run_slot[0]].iloc[0]
            s = m.s_out
            u = np.array([ra.dx, ra.dy * s]); un = np.hypot(*u)
            if un < 2:
                continue
            u = u / un
            xh = x.copy(); xh[f"a{k}_fx"] = 0.0; xh[f"a{k}_fy"] = 0.0
            pr = np.array([mods["dx"].predict(x[feats])[0], mods["dy"].predict(x[feats])[0]])
            ph = np.array([mods["dx"].predict(xh[feats])[0], mods["dy"].predict(xh[feats])[0]])
            act = np.array([m.dx, m.dy * s])
            rows.append(dict(match_id=mid, event_id=r.event_id, subtype=r.subtype, runner_rank=k, runner_1s=un,
                             act_along=float(act @ u), pred_real_along=float(pr @ u), pred_hold_along=float(ph @ u),
                             err_real=float(np.hypot(*(pr - act))), cv_along=float(np.array([m.vx, m.vy * s]) @ u)))
    D = pd.DataFrame(rows)
    D["response_ratio"] = (D.pred_real_along - D.pred_hold_along) / D.runner_1s
    D["actual_ratio"] = D.act_along / D.runner_1s
    rep = dict(n=int(len(D)), runner_rank_counts=D.runner_rank.value_counts().to_dict(),
               median_runner_1s=round(float(D.runner_1s.median()), 2),
               median_actual_along=round(float(D.act_along.median()), 2), median_pred_real_along=round(float(D.pred_real_along.median()), 2),
               median_pred_hold_along=round(float(D.pred_hold_along.median()), 2), median_cv_along=round(float(D.cv_along.median()), 2),
               median_actual_ratio=round(float(D.actual_ratio.median()), 2), median_response_ratio=round(float(D.response_ratio.median()), 2),
               mean_response_ratio=round(float(D.response_ratio.mean()), 2), median_err_real=round(float(D.err_real.median()), 2),
               by_type=D.groupby("subtype")[["actual_ratio", "response_ratio"]].median().round(2).to_dict("index"))
    (OUT / "nte_sim_followcheck.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
