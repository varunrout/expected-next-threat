"""Step 1: all-teammate receiver model, leave-one-match-out CV, calibration.

Models (each gives a softmax over the carrier's outfield teammates within a pass):
  dist  : conditional logit on distance only (log d, d)            -- baseline
  pos   : LightGBM on positions + static defender geometry
  full  : LightGBM on positions + runner and passer movement (the engine)
LightGBM is fitted as a per-candidate binary model; its raw log-odds are softmaxed
within the pass with a temperature fitted on inner out-of-fold scores of the training
matches (so calibration is never tuned on the test match).
Reports top-1, top-3, mean log-loss, candidate-level reliability curve and ECE
(15 equal-width bins), top-1 confidence ECE. Match-bootstrap CIs (1000).
"""
import json, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize, minimize_scalar
from nte_common import OUT
from nte_features import FEATS_POS, FEATS_ALL

lag = int(sys.argv[1]) if len(sys.argv) > 1 else 2
C = pd.read_parquet(OUT / f"nte_passcands_lag{lag}.parquet")
C = C.sort_values(["pass_uid", "slot"]).reset_index(drop=True)
gid = pd.factorize(C.pass_uid)[0]
C["gid"] = gid
NG = gid.max() + 1
rng = np.random.default_rng(0)
PARAMS = dict(n_estimators=250, learning_rate=0.06, num_leaves=31, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=2)


def gsoftmax(z, g):
    z = z - pd.Series(z).groupby(g).transform("max").values
    e = np.exp(z)
    return e / np.bincount(g, weights=e)[g]


def nll(z, g, y):
    p = gsoftmax(z, g)
    return -np.mean(np.log(np.clip(p[y == 1], 1e-12, 1)))


def fit_clogit(Xm, g, y):
    def f(b):
        z = Xm @ b
        zm = pd.Series(z).groupby(g).transform("max").values
        e = np.exp(z - zm)
        S = np.bincount(g, weights=e)
        p = e / S[g]
        ll = -(z[y == 1] - zm[y == 1] - np.log(S[g[y == 1]])).sum()
        grad = -(Xm[y == 1].sum(0) - (p[:, None] * Xm).sum(0))
        return ll, grad
    return minimize(f, np.zeros(Xm.shape[1]), jac=True, method="L-BFGS-B").x


def dist_X(df):
    return np.c_[np.log(df.d.values + 1), df.d.values / 10]


def relabel(g):
    return pd.factorize(g)[0]


def lgb_temp_scores(tr, te, feats):
    """Fit LGBM on tr, temperature from 4-fold inner OOF on tr; return calibrated logits on te."""
    ms = tr.match_id.unique().copy(); rng.shuffle(ms)
    inner = np.array_split(ms, 3)
    oof = np.zeros(len(tr))
    for fm in inner:
        it = tr.match_id.isin(fm).values
        m = lgb.LGBMClassifier(**PARAMS).fit(tr.loc[~it, feats], tr.y[~it])
        oof[it] = m.predict(tr.loc[it, feats], raw_score=True)
    g = relabel(tr.gid.values); y = tr.y.values
    T = minimize_scalar(lambda a: nll(a * oof, g, y), bounds=(0.2, 3), method="bounded").x
    m = lgb.LGBMClassifier(**PARAMS).fit(tr[feats], tr.y)
    return T * m.predict(te[feats], raw_score=True), T, m


def run():
    preds = {k: np.zeros(len(C)) for k in ("dist", "pos", "full", "full_raw")}
    temps = []
    for mid in C.match_id.unique():
        te = (C.match_id == mid).values
        tr, ts = C[~te], C[te]
        b = fit_clogit(dist_X(tr), relabel(tr.gid.values), tr.y.values)
        preds["dist"][te] = dist_X(ts) @ b
        z, _, _ = lgb_temp_scores(tr, ts, FEATS_POS); preds["pos"][te] = z
        z, T, m = lgb_temp_scores(tr, ts, FEATS_ALL); preds["full"][te] = z; preds["full_raw"][te] = z / T
        temps.append(T)
        print(mid, round(T, 3), file=sys.stderr)
    P = {k: gsoftmax(v, gid) for k, v in preds.items()}
    return P, temps


def metrics(p, idx_rows=None):
    df = pd.DataFrame(dict(g=gid, y=C.y.values, p=p))
    if idx_rows is not None:
        df = df.iloc[idx_rows]
    top = df.loc[df.groupby("g").p.idxmax()]
    top1 = top.y.mean()
    srt = df.sort_values(["g", "p"], ascending=[True, False])
    top3 = srt.groupby("g").head(3).groupby("g").y.max().mean()
    ll = -np.log(np.clip(df.p[df.y == 1], 1e-12, 1)).mean()
    return top1, top3, ll


def ece(p, y, bins=15):
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins); s = np.bincount(b, weights=p, minlength=bins); o = np.bincount(b, weights=y, minlength=bins)
    nz = n > 0
    curve = [dict(bin=int(i), n=int(n[i]), mean_p=round(s[i] / n[i], 4), obs=round(o[i] / n[i], 4)) for i in np.where(nz)[0]]
    return float(np.sum(np.abs(s[nz] - o[nz])) / len(p)), curve


if __name__ == "__main__":
    P, temps = run()
    y = C.y.values
    rep = dict(lag_frames=lag, n_passes=int(NG), n_matches=int(C.match_id.nunique()), n_cand_rows=int(len(C)),
               chance_top1=round(float((1 / C.groupby("gid").size()).mean()), 4), temperatures=[round(t, 3) for t in temps])
    by = {m: np.where(C.match_id.values == m)[0] for m in C.match_id.unique()}
    ms = np.array(list(by))
    res = {}
    for k, p in P.items():
        t1, t3, ll = metrics(p)
        e, curve = ece(p, y)
        top = pd.DataFrame(dict(g=gid, y=y, p=p)); top = top.loc[top.groupby("g").p.idxmax()]
        e1, curve1 = ece(top.p.values, top.y.values, bins=10)
        res[k] = dict(top1=round(t1, 4), top3=round(t3, 4), logloss=round(ll, 4), ece_candidate=round(e, 4),
                      ece_top1_conf=round(e1, 4), reliability_candidate=curve, reliability_top1=curve1)
    # bootstrap CIs for full v dist and full v pos
    boots = {"full_minus_dist": [], "full_minus_pos": []}
    eboot = []
    for _ in range(1000):
        idx = np.concatenate([by[m] for m in rng.choice(ms, len(ms))])
        mf = metrics(P["full"], idx); md = metrics(P["dist"], idx); mp = metrics(P["pos"], idx)
        boots["full_minus_dist"].append([mf[0] - md[0], mf[2] - md[2]])
        boots["full_minus_pos"].append([mf[0] - mp[0], mf[2] - mp[2]])
        eboot.append(ece(P["full"][idx], y[idx])[0])
    for k, v in boots.items():
        v = np.array(v)
        res[k] = dict(top1_gain=[round(float(x), 4) for x in np.percentile(v[:, 0], [2.5, 50, 97.5])],
                      logloss_change=[round(float(x), 4) for x in np.percentile(v[:, 1], [2.5, 50, 97.5])])
    res["full"]["ece_candidate_ci95"] = [round(float(x), 4) for x in np.percentile(eboot, [2.5, 97.5])]
    # per-match spread of top-1 for the engine
    pm = [metrics(P["full"], by[m])[0] for m in ms]
    res["full"]["top1_per_match_min_max"] = [round(min(pm), 4), round(max(pm), 4)]
    # detection subset
    dmask = C.groupby("gid").det_j.transform("mean").values >= 0.8
    res["full"]["top1_cands_detected_ge_0.8"] = round(metrics(P["full"], np.where(dmask)[0])[0], 4)
    res["full"]["n_passes_detected_ge_0.8"] = int(C.gid[dmask].nunique())
    rep["models"] = res
    np.save(OUT / f"nte_step1_pfull_lag{lag}.npy", P["full"])
    np.save(OUT / f"nte_step1_pdist_lag{lag}.npy", P["dist"])
    (OUT / f"nte_step1_report_lag{lag}.json").write_text(json.dumps(rep, indent=1))
    short = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("reliab")} for k, v in res.items()}
    print(json.dumps(dict({k: v for k, v in rep.items() if k != "models"}, models=short), indent=1))
