"""Full next-action engine, part 3: does adding carries (and shots) improve on pass-only ENT?

Frames, targets and weights as in step 3 (ball outside the box, possession weights, 5 match
folds, 500 match bootstraps). Box entries split into pass and carry entries.
Baselines:
  N   : ball x, y, |y|, ball xT, max and mean teammate xT, distance-only ENT   (as before)
  Nc  : N + naive carry and shot controls: xT at constant-velocity position 1 s ahead,
        carrier speed, xG at the carrier's position
Comparisons:
  N + ENT_pass          v N        (pass-only engine, reference)
  N + ENT_full          v N        (full engine)
  N + ENT_full          v N + ENT_pass   (does the full engine beat pass-only?)
  Nc + ENT_full         v Nc + ENT_pass  (same, against naive carry controls)
  Nc + ENT_full         v Nc       (does the full engine add beyond naive carry controls?)
All associations.
"""
import json, sys
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, OUT, FPS, D
from nte_step3_validity import compare

d, matches, players = load_events()
pp, tp = stitch_possessions(d)
F = pd.read_parquet(OUT / "nte_step3_frames.parquet")
S = pd.read_parquet(OUT / "nte_action_scored.parquet", columns=["match_id", "frame", "ent_full", "ent_carry_part", "ent_shot_part",
                                                                 "ent_pass_part", "p_keep", "p_shot", "V_carry", "xt_cv", "sp1", "xg_here"])
F = F.merge(S, on=["match_id", "frame"], how="left")
F["sp1"] = F.sp1.fillna(0)
F["aby"] = F.by.abs()
ET = OUT / "nte_etype.parquet"
if ET.exists():
    F = F.merge(pd.read_parquet(ET), on=["match_id", "frame"], how="left")
else:
    inbox = lambda x, y, L: (x > L / 2 - 16.5) & (np.abs(y) < 20.16)
    ivals = {k: g[["frame_start", "frame_end"]].values for k, g in pp.groupby("tp")}
    etype = np.full(len(F), "", object)
    for mid, g in F.groupby("match_id"):
        fr = pd.read_parquet(D / "frames" / f"match_id={mid}", columns=["frame", "ball_x", "ball_y"])
        nf = int(fr.frame.max()) + 1
        bx = np.full(nf, np.nan); by = np.full(nf, np.nan)
        bx[fr.frame.values] = fr.ball_x.values; by[fr.frame.values] = fr.ball_y.values
        L = g.L.iloc[0]
        for i, r in zip(g.index.values, g[["frame", "tp", "sign"]].itertuples(index=False)):
            f0 = int(r.frame); end = int(tp.at[r.tp, "f1"]); f1 = min(f0 + 5 * FPS, end, nf - 1)
            f = np.arange(f0 + 1, f1 + 1)
            if len(f) == 0:
                continue
            ib = inbox(bx[f] * r.sign, by[f] * r.sign, L)
            if ib.any():
                fe = f[np.argmax(ib)]; iv = ivals[r.tp]
                etype[i] = "carry" if np.any((iv[:, 0] <= fe) & (fe <= iv[:, 1])) else "pass"
    F["etype"] = etype
    F[["match_id", "frame", "etype"]].to_parquet(ET)
print("missing ent_full", int(F.ent_full.isna().sum()), file=sys.stderr)

ms = F.match_id.unique().copy(); rng = np.random.default_rng(0); rng.shuffle(ms); folds = np.array_split(ms, 5)
A = ["bx", "by", "aby", "xt_ball"]; N = A + ["max_mate_xt", "mean_mate_xt", "ent_dist"]; Nc = N + ["xt_cv", "sp1", "xg_here"]
rep = dict(n_frames=int(len(F)), corr_ent_pass_v_full=round(float(F[["ent", "ent_full"]].corr().iloc[0, 1]), 3))
res = {}


def run(G, target, label):
    G = G.reset_index(drop=True); G["w"] = 1.0 / G.groupby("tp").tp.transform("size"); c = {}
    o = dict(n_frames=int(len(G)), base_rate=round(float(np.average(G[target], weights=G.w)), 4))
    o["N+ENT_pass v N"] = compare(G, N, N + ["ent"], target, True, folds, nboot=500, cache=c)
    o["N+ENT_full v N"] = compare(G, N, N + ["ent_full"], target, True, folds, nboot=500, cache=c)
    o["N+ENT_full v N+ENT_pass"] = compare(G, N + ["ent"], N + ["ent_full"], target, True, folds, nboot=500, cache=c)
    o["Nc v N"] = compare(G, N, Nc, target, True, folds, nboot=500, cache=c)
    o["Nc+ENT_full v Nc"] = compare(G, Nc, Nc + ["ent_full"], target, True, folds, nboot=500, cache=c)
    o["Nc+ENT_full v Nc+ENT_pass"] = compare(G, Nc + ["ent"], Nc + ["ent_full"], target, True, folds, nboot=500, cache=c)
    res[label] = o
    print(label, json.dumps(o), file=sys.stderr)


run(F, "any5", "any5")
for kind, other in (("carry", "pass"), ("pass", "carry")):
    G = F[F.etype != other].copy(); G["y"] = (G.etype == kind).astype(int)
    run(G, "y", f"box5_{kind}_entry")
run(F, "shot5", "shot5")
run(F, "bigxt5", "bigxt5")
rep["results"] = res
(OUT / "nte_action_validity.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str))
