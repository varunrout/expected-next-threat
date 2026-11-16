"""Spec freeze 2: trend memory. Associations only.

Kill test A found that just after a sharp ENT_full drop, danger in the next 5 s is 8.7 pp lower than at
other frames with the same current ENT_full. Does adding the recent trend fix this?

Trend features (only past information): ENT_full 1 s earlier in the same team possession (current
value if there is none), the change over 1 s, and the 2 s maximum.
Comparison: N + ENT_full  v  N + ENT_full + trend, for any danger, box entry and shot in 5 s.
Post-drop check: on the 409 drop events at t1, mean(observed - predicted any5) for both models.

Keep rule (pre-registered): keep trend features in v1 if the any-danger AUC gain is at least +0.002
with the CI above 0, AND the post-drop overstatement shrinks by at least half.
"""
import json
import numpy as np, pandas as pd
from nte_common import OUT, FPS
from nte_step3_validity import compare, cv_preds

S = pd.read_parquet(OUT / "nte_action_scored.parquet", columns=["match_id", "frame", "tp", "ent_full"]).sort_values(["match_id", "tp", "frame"])
S = S.reset_index(drop=True)
lag = S[["match_id", "tp", "frame", "ent_full"]].copy(); lag["frame"] += FPS
S = S.merge(lag.rename(columns={"ent_full": "ent_lag1"}), on=["match_id", "tp", "frame"], how="left")
S["ent_lag1"] = S.ent_lag1.fillna(S.ent_full)
S["ent_d1"] = S.ent_full - S.ent_lag1
# 2 s running max within possession (frames are on a 0.2 s grid, so 10 rows), past only
S["ent_max2"] = S.groupby(["match_id", "tp"]).ent_full.transform(lambda s: s.rolling(11, min_periods=1).max())
S["ent_drop_from_max"] = S.ent_max2 - S.ent_full

F = pd.read_parquet(OUT / "nte_step3_frames.parquet")
F = F.merge(S.drop(columns="tp"), on=["match_id", "frame"], how="inner")
F["aby"] = F.by.abs(); F["w"] = 1.0 / F.groupby("tp").tp.transform("size")
ms = F.match_id.unique().copy(); rng = np.random.default_rng(0); rng.shuffle(ms); fo = np.array_split(ms, 5)
N = ["bx", "by", "aby", "xt_ball", "max_mate_xt", "mean_mate_xt", "ent_dist"]
B = N + ["ent_full"]; T = B + ["ent_lag1", "ent_d1", "ent_max2", "ent_drop_from_max"]
rep = dict(n_frames=int(len(F)))
cache = {}
for t in ("any5", "box5", "shot5"):
    rep[f"{t}_trend_gain"] = compare(F, B, T, t, True, fo, nboot=500, cache=cache)
pb = cache[(tuple(B), "any5")]; pt = cache[(tuple(T), "any5")]
E = pd.read_parquet(OUT / "nte_defused_events_scored.parquet", columns=["match_id", "frame"])
E["frame"] += FPS
idx = F.reset_index()[["index", "match_id", "frame"]].merge(E, on=["match_id", "frame"])["index"].values
y = F.any5.values
rep["post_drop"] = dict(n=int(len(idx)), observed=round(float(y[idx].mean()), 4),
                        pred_base=round(float(pb[idx].mean()), 4), pred_trend=round(float(pt[idx].mean()), 4),
                        gap_base=round(float(y[idx].mean() - pb[idx].mean()), 4), gap_trend=round(float(y[idx].mean() - pt[idx].mean()), 4))
g = rep["any5_trend_gain"]; pdp = rep["post_drop"]
rep["rules"] = dict(auc_gain_ge_0002=g["gain"] >= 0.002 and g["ci95"][0] > 0,
                    gap_halved=abs(pdp["gap_trend"]) <= 0.5 * abs(pdp["gap_base"]))
rep["verdict"] = "keep trend features" if all(rep["rules"].values()) else "do not keep"
(OUT / "nte_spec_trend.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str))
