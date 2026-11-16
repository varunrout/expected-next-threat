"""Which part of the full engine adds over pass-only ENT? Decomposition (association only).

Base: Nc + ENT_pass (naive carry and shot controls plus pass-only ENT). Add one piece at a time:
  p_pass             : how likely a pass is in the next 1 s (timing only, no value)
  ent_pass_part      : P(pass) x ENT_pass
  ent_carry_part     : P(keep) x expected xT after a 1 s carry
  ent_shot_part      : P(shot) x xG
  all three parts
Same frames, weights, folds and bootstraps as nte_action_validity.py.
"""
import json, sys
import numpy as np, pandas as pd
from nte_common import OUT
from nte_step3_validity import compare

F = pd.read_parquet(OUT / "nte_step3_frames.parquet")
S = pd.read_parquet(OUT / "nte_action_scored.parquet", columns=["match_id", "frame", "ent_full", "ent_carry_part", "ent_shot_part",
                                                                 "ent_pass_part", "p_pass", "p_keep", "xt_cv", "sp1", "xg_here"])
F = F.merge(S, on=["match_id", "frame"], how="left").merge(pd.read_parquet(OUT / "nte_etype.parquet"), on=["match_id", "frame"], how="left")
F["sp1"] = F.sp1.fillna(0); F["aby"] = F.by.abs()
ms = F.match_id.unique().copy(); rng = np.random.default_rng(0); rng.shuffle(ms); folds = np.array_split(ms, 5)
A = ["bx", "by", "aby", "xt_ball"]; Nc = A + ["max_mate_xt", "mean_mate_xt", "ent_dist", "xt_cv", "sp1", "xg_here"]
B = Nc + ["ent"]
adds = {"p_pass": ["p_pass"], "ent_pass_part": ["ent_pass_part"], "ent_carry_part": ["ent_carry_part"],
        "ent_shot_part": ["ent_shot_part"], "all_three_parts": ["ent_pass_part", "ent_carry_part", "ent_shot_part"]}
res = {}
def run(G, target, label):
    G = G.reset_index(drop=True); G["w"] = 1.0 / G.groupby("tp").tp.transform("size"); c = {}
    res[label] = {k: compare(G, B, B + v, target, True, folds, nboot=500, cache=c) for k, v in adds.items()}
    print(label, json.dumps(res[label]), file=sys.stderr)
run(F, "any5", "any5")
for kind, other in (("carry", "pass"), ("pass", "carry")):
    G = F[F.etype != other].copy(); G["y"] = (G.etype == kind).astype(int); run(G, "y", f"box5_{kind}_entry")
run(F, "shot5", "shot5")
(OUT / "nte_action_decomp.json").write_text(json.dumps(res, indent=1))
