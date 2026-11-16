"""Spec freeze 1: recalibrate P(shot). Associations only.

For each outer match fold k, an isotonic map is fitted on the out-of-match P(shot) of the other four
folds (their scores came from models that never saw those matches) and applied to fold k. The other
three classes are rescaled to keep the sum at 1. ENT_full is recomputed.

Keep rule (pre-registered): keep the recalibration if shot ECE and the tail error (frames with
P(shot) >= 0.5) both fall, shot log-loss does not rise, and ENT_full's AUC for any danger and shot in
5 s does not fall by more than 0.001 (match-bootstrap CI).
"""
import json
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from nte_common import OUT
from nte_step3_validity import compare

A = pd.read_parquet(OUT / "nte_action_scored.parquet")
folds = json.loads((OUT / "nte_live_folds.json").read_text())["folds"]
y = (A.act == "shot").values.astype(int)
p = A.p_shot.values
pc = np.zeros(len(A))
for fm in folds:
    te = A.match_id.isin(fm).values
    iso = IsotonicRegression(y_min=1e-4, y_max=0.99, out_of_bounds="clip").fit(p[~te], y[~te])
    pc[te] = iso.predict(p[te])
scale = (1 - pc) / np.clip(1 - p, 1e-9, None)
A["p_shot_c"] = pc
for c in ("keep", "pass", "other"):
    A[f"p_{c}_c"] = A[f"p_{c}"] * scale
A["ent_full_c"] = A.p_keep_c * A.V_carry + A.p_pass_c * A.ent + A.p_shot_c * A.xg_here


def ece(q, y, bins=20):
    b = np.minimum((q * bins).astype(int), bins - 1); n = np.bincount(b, minlength=bins)
    s = np.bincount(b, weights=q, minlength=bins); o = np.bincount(b, weights=y, minlength=bins); nz = n > 0
    return float(np.abs(s[nz] - o[nz]).sum() / len(q))


def ll(q, y):
    q = np.clip(q, 1e-6, 1 - 1e-6); return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())


def tail(q, y, lo=0.5):
    m = q >= lo
    return dict(n=int(m.sum()), mean_p=round(float(q[m].mean()), 3) if m.any() else None, obs=round(float(y[m].mean()), 3) if m.any() else None)


def bins_table(q, y):
    edges = [0, .02, .05, .1, .2, .3, .5, .7, 1.01]; out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (q >= a) & (q < b)
        if m.sum():
            out.append(dict(bin=f"{a}-{min(b,1)}", n=int(m.sum()), mean_p=round(float(q[m].mean()), 4), obs=round(float(y[m].mean()), 4)))
    return out


rep = dict(raw=dict(ece=round(ece(p, y), 5), logloss=round(ll(p, y), 5), tail_ge_05=tail(p, y), bins=bins_table(p, y)),
           recal=dict(ece=round(ece(pc, y), 5), logloss=round(ll(pc, y), 5), tail_ge_05=tail(pc, y), bins=bins_table(pc, y)),
           corr_ent_full_raw_v_recal=round(float(np.corrcoef(A.ent_full, A.ent_full_c)[0, 1]), 5))

F = pd.read_parquet(OUT / "nte_step3_frames.parquet")
F = F.merge(A[["match_id", "frame", "ent_full", "ent_full_c"]], on=["match_id", "frame"], how="inner")
F["aby"] = F.by.abs()
ms = F.match_id.unique().copy(); rng = np.random.default_rng(0); rng.shuffle(ms); fo = np.array_split(ms, 5)
N = ["bx", "by", "aby", "xt_ball", "max_mate_xt", "mean_mate_xt", "ent_dist"]
F["w"] = 1.0 / F.groupby("tp").tp.transform("size")
for t in ("any5", "shot5"):
    c = {}
    rep[f"{t}_recal_minus_raw"] = compare(F, N + ["ent_full"], N + ["ent_full_c"], t, True, fo, nboot=500, cache=c)
r = rep
k = dict(ece_down=r["recal"]["ece"] < r["raw"]["ece"],
         tail_closer=abs(r["recal"]["tail_ge_05"]["mean_p"] - r["recal"]["tail_ge_05"]["obs"]) < abs(r["raw"]["tail_ge_05"]["mean_p"] - r["raw"]["tail_ge_05"]["obs"]) if r["recal"]["tail_ge_05"]["n"] else True,
         logloss_not_up=r["recal"]["logloss"] <= r["raw"]["logloss"] + 1e-5,
         validity_ok=all(r[f"{t}_recal_minus_raw"]["ci95"][0] > -0.001 for t in ("any5", "shot5")))
rep["rules"] = k; rep["verdict"] = "keep recalibration" if all(k.values()) else "do not keep"
A[["match_id", "frame", "p_shot_c", "p_keep_c", "p_pass_c", "p_other_c", "ent_full_c"]].to_parquet(OUT / "nte_spec_shotcal.parquet")
(OUT / "nte_spec_shotcal.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str))
