"""Step 1b: is the receiver model (trained 0.2 s before release) still calibrated further from release?

The live engine is applied at every carrier frame, not only just before a pass. This checks the
lag-2 model on features frozen 0.5, 1.0 and 2.0 s before release (5 folds grouped by match,
temperature fixed at the step-1 median). Top-1, log-loss, candidate ECE, top-1 confidence ECE.
"""
import json, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from nte_common import OUT
from nte_features import build_pass_dataset, FEATS_ALL
from nte_step1_receiver import PARAMS, gsoftmax, ece

T = float(np.median(json.loads((OUT / "nte_step1_report_lag2.json").read_text())["temperatures"]))
tr0 = pd.read_parquet(OUT / "nte_passcands_lag2.parquet")
ms = np.sort(tr0.match_id.unique()); rng = np.random.default_rng(1); rng.shuffle(ms); folds = np.array_split(ms, 5)
models = {i: lgb.LGBMClassifier(**PARAMS).fit(tr0.loc[~tr0.match_id.isin(fm), FEATS_ALL], tr0.y[~tr0.match_id.isin(fm)]) for i, fm in enumerate(folds)}
rep = {}
for lag in (2, 5, 10, 20):
    C = build_pass_dataset(lag).sort_values(["pass_uid", "slot"]).reset_index(drop=True)
    g = pd.factorize(C.pass_uid)[0]
    z = np.zeros(len(C))
    for i, fm in enumerate(folds):
        te = C.match_id.isin(fm).values
        z[te] = T * models[i].predict(C.loc[te, FEATS_ALL], raw_score=True)
    p = gsoftmax(z, g)
    df = pd.DataFrame(dict(g=g, y=C.y.values, p=p))
    top = df.loc[df.groupby("g").p.idxmax()]
    rep[f"{lag / 10:.1f}s"] = dict(n_passes=int(g.max() + 1), top1=round(float(top.y.mean()), 4),
                                    logloss=round(float(-np.log(np.clip(df.p[df.y == 1], 1e-12, 1)).mean()), 4),
                                    ece_candidate=round(ece(p, C.y.values)[0], 4), ece_top1_conf=round(ece(top.p.values, top.y.values, 10)[0], 4),
                                    mean_top1_conf=round(float(top.p.mean()), 4))
    print(lag, rep[f"{lag / 10:.1f}s"], file=sys.stderr)
(OUT / "nte_step1_lagcheck.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
