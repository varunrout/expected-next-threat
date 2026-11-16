"""Full next-action engine, part 2: action model, carry destination model, ENT_full.

All predictions are out-of-match: the same 5 match folds as the live receiver model.

Action model: LightGBM multiclass (keep / pass / shot / other) on carrier features, with a
temperature fitted on inner out-of-fold scores. Baseline: the same learner on location only
(x, |y|, distance and angle to goal). Metrics: log-loss, accuracy, per-class one-v-rest ECE
(10 bins) and reliability, frame level (this is how the engine is used live).

Carry destination (keep frames only): two LightGBM regressors for the 1 s displacement
(dx forward, dy outward), plus a third for the absolute residual (heteroscedastic spread,
sd = 1.2533 * E|resid|). Expected carry value = E[xT at end], integrated over an independent
Gaussian with 5 x 5 Gauss-Hermite nodes. Baselines: stay put (xT here) and constant velocity
(xT at position + 1 s velocity). Checked against realised xT at the tracked position 1 s later.

ENT_full = P(keep) * V_carry + P(pass) * ENT_pass + P(shot) * xG_here   (other = 0)
"""
import json, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize_scalar
from sklearn.metrics import r2_score
from nte_common import OUT, xt_at

A = pd.read_parquet(OUT / "nte_action_frames.parquet")
xt = np.load(OUT / "nte_xt_grid.npy")
folds = json.loads((OUT / "nte_live_folds.json").read_text())["folds"]
CL = ["keep", "pass", "shot", "other"]
# 1 s velocity is missing for about 0.6% of frames (carrier not tracked 1 s earlier): treat as stationary
# for the constant-velocity baseline only; LightGBM handles NaN features natively.
nv = A.vx1.isna().values
A.loc[nv, "xt_cv"] = A.loc[nv, "xt_here"]
A["vx1_cv"] = A.vx1.fillna(0.0); A["vy1_out_cv"] = A.vy1_out.fillna(0.0)
A["y"] = A.act.map({c: i for i, c in enumerate(CL)}).astype(int)
FA = ["cx", "acy", "dgoal", "ang_goal", "vx1", "vy1_out", "sp1", "vx5", "vy5_out", "sp5", "acc", "t_on_ball", "d1", "d2",
      "close_v", "n3", "n5", "n10", "cone_d", "goal_side", "mates_ahead", "xg_here", "xt_here", "pmax", "ent", "max_mate_xt", "mean_mate_xt"]
FLOC = ["cx", "acy", "dgoal", "ang_goal"]
FC = ["cx", "acy", "dgoal", "ang_goal", "vx1", "vy1_out", "sp1", "vx5", "vy5_out", "sp5", "acc", "t_on_ball", "d1", "d2", "close_v",
      "n3", "n5", "n10", "cone_d", "goal_side", "mates_ahead"]
PM = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.8, verbose=-1, n_jobs=2)
rng = np.random.default_rng(3)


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


def ece1(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins); s = np.bincount(b, weights=p, minlength=bins); o = np.bincount(b, weights=y, minlength=bins)
    nz = n > 0
    return float(np.abs(s[nz] - o[nz]).sum() / len(p)), [dict(mean_p=round(s[i] / n[i], 4), obs=round(o[i] / n[i], 4), n=int(n[i])) for i in np.where(nz)[0]]


ms_all = np.sort(A.match_id.unique())
PA = np.zeros((len(A), 4)); PL = np.zeros((len(A), 4)); temps = []
K = A.act.values == "keep"
mdx = np.full(len(A), np.nan); mdy = np.full(len(A), np.nan); sdx = np.full(len(A), np.nan); sdy = np.full(len(A), np.nan)
for fm in folds:
    te = A.match_id.isin(fm).values; tr = A[~te]; ms_tr = np.setdiff1d(ms_all, fm)
    m, T = fit_mc(tr, FA, ms_tr); temps.append(T)
    PA[te] = softmax(T * m.predict(A.loc[te, FA], raw_score=True))
    m2, T2 = fit_mc(tr, FLOC, ms_tr)
    PL[te] = softmax(T2 * m2.predict(A.loc[te, FLOC], raw_score=True))
    # carry destination (train on keep frames with a valid future position)
    trk = tr[(tr.act == "keep") & tr.dx.notna() & tr.dy_out.notna()]
    for tgt, mu, sd in (("dx", mdx, sdx), ("dy_out", mdy, sdy)):
        # inner OOF residuals to train the spread model honestly
        inner = np.array_split(ms_tr, 3); res = np.zeros(len(trk))
        for im in inner:
            it = trk.match_id.isin(im).values
            res[it] = trk[tgt].values[it] - lgb.LGBMRegressor(**PM).fit(trk.loc[~it, FC], trk[tgt][~it]).predict(trk.loc[it, FC])
        rm = lgb.LGBMRegressor(**PM).fit(trk[FC], trk[tgt])
        sm = lgb.LGBMRegressor(**PM).fit(trk[FC], np.abs(res))
        mu[te] = rm.predict(A.loc[te, FC]); sd[te] = np.maximum(1.2533 * sm.predict(A.loc[te, FC]), 0.2)
    print("fold", round(T, 3), file=sys.stderr)

# expected carry value: integrate xT over Gaussian end position (5x5 Gauss-Hermite)
nodes, wts = np.polynomial.hermite_e.hermegauss(5); wts = wts / wts.sum()
sgn = np.sign(A.cy.values + 1e-6)
Vc = np.zeros(len(A))
for i, (a, wa) in enumerate(zip(nodes, wts)):
    for b, wb in zip(nodes, wts):
        ex = np.clip(A.cx.values + mdx + a * sdx, -A.L.values / 2, A.L.values / 2)
        ey = np.clip(A.cy.values + (mdy + b * sdy) * sgn, -A.W.values / 2, A.W.values / 2)
        Vc += wa * wb * xt_at(xt, ex, ey, A.L.values, A.W.values)
A["V_carry"] = Vc
for i, c in enumerate(CL):
    A["p_" + c] = PA[:, i]
A["ent_full"] = A.p_keep * A.V_carry + A.p_pass * A.ent + A.p_shot * A.xg_here
A["ent_carry_part"] = A.p_keep * A.V_carry; A["ent_shot_part"] = A.p_shot * A.xg_here; A["ent_pass_part"] = A.p_pass * A.ent
for i, c in enumerate(CL):
    A["pl_" + c] = PL[:, i]
A["mdx"], A["mdy"], A["sdx"], A["sdy"] = mdx, mdy, sdx, sdy
A.to_parquet(OUT / "nte_action_scored.parquet")

# ---------- report ----------
rep = dict(n_frames=int(len(A)), class_share={c: round(float((A.act == c).mean()), 4) for c in CL}, temperatures=[round(t, 3) for t in temps])
y = A.y.values
for name, P_ in (("engine", PA), ("location_only", PL)):
    ll = float(-np.log(P_[np.arange(len(y)), y] + 1e-12).mean()); acc = float((P_.argmax(1) == y).mean())
    per = {}
    for i, c in enumerate(CL):
        e, cur = ece1(P_[:, i], (y == i).astype(float))
        per[c] = dict(ece=round(e, 4), mean_pred=round(float(P_[:, i].mean()), 4), observed=round(float((y == i).mean()), 4), reliability=cur)
    rep["action_" + name] = dict(logloss=round(ll, 4), accuracy=round(acc, 4), per_class=per)
prior = np.bincount(y, minlength=4) / len(y)
rep["action_prior_logloss"] = round(float(-np.log(prior[y]).mean()), 4)
by = {m: np.where(A.match_id.values == m)[0] for m in ms_all}
bl = []
for _ in range(500):
    idx = np.concatenate([by[m] for m in rng.choice(ms_all, len(ms_all))])
    bl.append(-np.log(PA[idx, y[idx]] + 1e-12).mean() + np.log(PL[idx, y[idx]] + 1e-12).mean())
rep["action_logloss_gain_v_location"] = [round(float(x), 4) for x in np.percentile(bl, [2.5, 50, 97.5])]
# shot class: AUC-like check that P(shot) ranks shots
from sklearn.metrics import roc_auc_score
rep["shot_auc_engine"] = round(float(roc_auc_score(y == 2, PA[:, 2])), 4)
rep["shot_auc_xg_here_only"] = round(float(roc_auc_score(y == 2, A.xg_here)), 4)
rep["keep_auc_engine"] = round(float(roc_auc_score(y == 0, PA[:, 0])), 4)
rep["keep_auc_location"] = round(float(roc_auc_score(y == 0, PL[:, 0])), 4)

Kv = K & A.dx.notna().values & A.dy_out.notna().values
cd = A[Kv]
rep["carry_destination"] = dict(
    n_keep_frames=int(Kv.sum()),
    r2_dx=round(float(r2_score(cd.dx, mdx[Kv])), 4), r2_dy_out=round(float(r2_score(cd.dy_out, mdy[Kv])), 4),
    r2_dx_constant_velocity=round(float(r2_score(cd.dx, cd.vx1_cv)), 4), r2_dy_constant_velocity=round(float(r2_score(cd.dy_out, cd.vy1_out_cv)), 4),
    coverage_68=round(float(np.mean(np.abs(cd.dx - mdx[Kv]) <= sdx[Kv])), 4),
    coverage_68_dy=round(float(np.mean(np.abs(cd.dy_out - mdy[Kv]) <= sdy[Kv])), 4))
xf = cd.xt_future.values
for lab, v in (("model_E_xT", cd.V_carry.values), ("stay_put_xT", cd.xt_here.values), ("constant_velocity_xT", cd.xt_cv.values)):
    q = pd.qcut(pd.Series(v).rank(method="first"), 10, labels=False)
    cal = pd.DataFrame(dict(p=v, o=xf, q=q)).groupby("q").mean()
    rep["carry_destination"][lab] = dict(r2_vs_realised_xT=round(float(r2_score(xf, v)), 4), mae=round(float(np.mean(np.abs(xf - v))), 5),
                                         decile_calibration=[[round(a, 4), round(b, 4)] for a, b in zip(cal.p, cal.o)])
# bootstrap: model v constant velocity on realised xT (R2)
byk = {m: np.where(cd.match_id.values == m)[0] for m in ms_all}
bb = []
for _ in range(500):
    idx = np.concatenate([byk[m] for m in rng.choice(ms_all, len(ms_all))])
    bb.append(r2_score(xf[idx], cd.V_carry.values[idx]) - r2_score(xf[idx], cd.xt_cv.values[idx]))
rep["carry_destination"]["r2_gain_v_constant_velocity_ci95"] = [round(float(x), 4) for x in np.percentile(bb, [2.5, 50, 97.5])]
rep["ent_full_summary"] = A[["ent", "ent_full", "ent_carry_part", "ent_pass_part", "ent_shot_part"]].describe().round(5).to_dict()
rep["share_of_ent_full_mean"] = {k: round(float(A[k].mean() / A.ent_full.mean()), 3) for k in ["ent_carry_part", "ent_pass_part", "ent_shot_part"]}
(OUT / "nte_action_report.json").write_text(json.dumps(rep, indent=1, default=str))
short = {k: v for k, v in rep.items() if not k.startswith("action_") and k != "ent_full_summary"}
print(json.dumps(short, indent=1, default=str))
for nm in ("action_engine", "action_location_only"):
    print(nm, rep[nm]["logloss"], rep[nm]["accuracy"], {c: (v["ece"], v["mean_pred"], v["observed"]) for c, v in rep[nm]["per_class"].items()})
print("prior logloss", rep["action_prior_logloss"])
