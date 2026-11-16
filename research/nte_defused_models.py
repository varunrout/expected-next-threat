"""Defused danger, part 1: refit and save the fold models used by the engine.

The engine's per-fold models were not saved in steps 5 and 12. This refits exactly the same models
(same data, order, parameters and folds) and pickles them so counterfactual frames can be scored:
  live receiver model + temperature (nte_step1_live.fit_live), one per match fold
  action model + temperature (multiclass keep / pass / shot / other), one per fold
  carry destination mean and spread regressors (dx, dy_out), one per fold
Writes nte_defused_models.pkl. Check: nte_defused_events.py rescores real frames and compares with
nte_action_scored.parquet.
"""
import json, pickle, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize_scalar
from nte_common import OUT
from nte_step1_live import fit_live

PM = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.8, verbose=-1, n_jobs=2)
CL = ["keep", "pass", "shot", "other"]
FA = ["cx", "acy", "dgoal", "ang_goal", "vx1", "vy1_out", "sp1", "vx5", "vy5_out", "sp5", "acc", "t_on_ball", "d1", "d2",
      "close_v", "n3", "n5", "n10", "cone_d", "goal_side", "mates_ahead", "xg_here", "xt_here", "pmax", "ent", "max_mate_xt", "mean_mate_xt"]
FC = ["cx", "acy", "dgoal", "ang_goal", "vx1", "vy1_out", "sp1", "vx5", "vy5_out", "sp5", "acc", "t_on_ball", "d1", "d2", "close_v",
      "n3", "n5", "n10", "cone_d", "goal_side", "mates_ahead"]


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def fit_mc(tr, feats, ms_tr):
    inner = np.array_split(ms_tr, 3); oof = np.zeros((len(tr), 4))
    for im in inner:
        it = tr.match_id.isin(im).values
        m = lgb.LGBMClassifier(objective="multiclass", **PM).fit(tr.loc[~it, feats], tr.y[~it])
        oof[it] = m.predict(tr.loc[it, feats], raw_score=True)
    y = tr.y.values
    T = minimize_scalar(lambda a: -np.log(softmax(a * oof)[np.arange(len(y)), y] + 1e-12).mean(), bounds=(0.3, 3), method="bounded").x
    return lgb.LGBMClassifier(objective="multiclass", **PM).fit(tr[feats], tr.y), T


if __name__ == "__main__":
    folds = json.loads((OUT / "nte_live_folds.json").read_text())["folds"]
    C = pd.read_parquet(OUT / "nte_livecands.parquet")
    A = pd.read_parquet(OUT / "nte_action_frames.parquet")
    A["y"] = A.act.map({c: i for i, c in enumerate(CL)}).astype(int)
    ms_all = np.sort(A.match_id.unique())
    models = {}
    for k, fm in enumerate(folds):
        tr = C[~C.match_id.isin(fm)]
        rec, Tr = fit_live(tr, np.setdiff1d(np.sort(C.match_id.unique()), fm))
        trA = A[~A.match_id.isin(fm)]; ms_tr = np.setdiff1d(ms_all, fm)
        act, Ta = fit_mc(trA, FA, ms_tr)
        trk = trA[(trA.act == "keep") & trA.dx.notna() & trA.dy_out.notna()]
        carry = {}
        for tgt in ("dx", "dy_out"):
            inner = np.array_split(ms_tr, 3); res = np.zeros(len(trk))
            for im in inner:
                it = trk.match_id.isin(im).values
                res[it] = trk[tgt].values[it] - lgb.LGBMRegressor(**PM).fit(trk.loc[~it, FC], trk[tgt][~it]).predict(trk.loc[it, FC])
            carry[tgt] = (lgb.LGBMRegressor(**PM).fit(trk[FC], trk[tgt]), lgb.LGBMRegressor(**PM).fit(trk[FC], np.abs(res)))
        models[k] = dict(rec=rec, Tr=Tr, act=act, Ta=Ta, carry=carry, matches=list(fm))
        print("fold", k, round(Tr, 3), round(Ta, 3), file=sys.stderr, flush=True)
    with open(OUT / "nte_defused_models.pkl", "wb") as fh:
        pickle.dump(models, fh)
    print("saved", file=sys.stderr)
