"""Does the receiver model earn its place? Scrambled-probability test.

ENT_shuf: in every frame, the receiver probabilities are randomly permuted across the carrier's
teammates while each teammate keeps his own xT. Same xT values, same probability distribution,
but the link "who is likely to get it" is broken. Three seeds.

If N + ENT_real beats N + ENT_shuf, the movement-aware receiver probabilities carry information.
If not, ENT's validity gain comes from the xT layout of teammates (an "attacking state" signal)
and the receiver model is decoration.

Targets (same frames and weights as step 3; 5 folds grouped by match; 500 match bootstraps):
  any5, box5 split into pass entries and carry entries (other type dropped), bigxt5, and
  nextxt: xT at the location where the next targeted pass is received (direct test of the claim;
  frames inside a player possession that ends in a targeted pass), R^2.
N = ball x, y, |y|, ball xT, max teammate xT, mean teammate xT, distance-only ENT.
All associations.
"""
import json, sys
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, xt_at, OUT, FPS, D
from nte_step3_validity import compare

d, matches, players = load_events()
pp, tp = stitch_possessions(d)
xt = np.load(OUT / "nte_xt_grid.npy")
F = pd.read_parquet(OUT / "nte_step3_frames.parquet")
F["aby"] = F.by.abs()
C = pd.read_parquet(OUT / "nte_live_cands.parquet", columns=["match_id", "frame", "slot", "P", "xt_tgt"])
C = C.sort_values(["match_id", "frame", "slot"]).reset_index(drop=True)
ent_real = (C.P * C.xt_tgt).groupby([C.match_id, C.frame]).sum()
for s in range(3):
    rng = np.random.default_rng(100 + s)
    order = np.lexsort((rng.random(len(C)), C.frame.values, C.match_id.values))  # permuted within frame
    Pp = C.P.values[order]  # group sizes match, so position i gets a random P from its own frame
    e = pd.Series(Pp * C.xt_tgt.values).groupby([C.match_id.values, C.frame.values]).sum()
    F[f"ent_shuf{s}"] = e.reindex(pd.MultiIndex.from_arrays([F.match_id, F.frame])).values
chk = ent_real.reindex(pd.MultiIndex.from_arrays([F.match_id, F.frame])).values
rep = dict(check_ent_match=float(np.nanmax(np.abs(chk - F.ent.values))),
           corr_real_v_shuf=round(float(np.corrcoef(F.ent, F.ent_shuf0)[0, 1]), 3),
           corr_shuf_v_mean_mate_xt=round(float(np.corrcoef(F.ent_shuf0, F.mean_mate_xt)[0, 1]), 3))

# ---- entry type (pass v carry) for box5, as in nte_carry_check.py ----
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

# ---- realised next-pass xT ----
pp2 = pp.join(matches[["pitch_length", "pitch_width"]], on="match_id")
tg = pp2[(pp2.end_type == "pass") & pp2.player_targeted_id.notna()].copy()
rx = tg.player_targeted_x_reception.fillna(tg.player_targeted_x_pass); ry = tg.player_targeted_y_reception.fillna(tg.player_targeted_y_pass)
tg = tg[rx.notna() & ry.notna()]
tg["nextxt"] = xt_at(xt, rx[tg.index].values, ry[tg.index].values, tg.pitch_length.values, tg.pitch_width.values)
F["nextxt"] = np.nan
for mid, g in tg.groupby("match_id"):
    m = (F.match_id == mid).values
    fr_ = F.frame.values[m]
    idx = np.where(m)[0]
    for r in g.itertuples():
        hit = (fr_ >= r.frame_start) & (fr_ <= r.frame_end)
        F.loc[idx[hit], "nextxt"] = r.nextxt
rep["n_frames"] = int(len(F)); rep["n_frames_with_next_pass"] = int(F.nextxt.notna().sum())

ms = F.match_id.unique().copy(); rng = np.random.default_rng(0); rng.shuffle(ms); folds = np.array_split(ms, 5)
A = ["bx", "by", "aby", "xt_ball"]; N = A + ["max_mate_xt", "mean_mate_xt", "ent_dist"]
res = {}


def run(G, target, cls, label):
    G = G.reset_index(drop=True)
    G["w"] = 1.0 / G.groupby("tp").tp.transform("size")
    out = dict(n_frames=int(len(G))); cache = {}
    out["N+ENT_real v N"] = compare(G, N, N + ["ent"], target, cls, folds, nboot=500, cache=cache)
    for s in range(3):
        out[f"N+ENT_shuf{s} v N"] = compare(G, N, N + [f"ent_shuf{s}"], target, cls, folds, nboot=500, cache=cache)
        out[f"N+ENT_real v N+ENT_shuf{s}"] = compare(G, N + [f"ent_shuf{s}"], N + ["ent"], target, cls, folds, nboot=500, cache=cache)
    res[label] = out
    print(label, json.dumps(out), file=sys.stderr)


run(F, "any5", True, "any5")
run(F, "bigxt5", True, "bigxt5")
for kind, other in (("pass", "carry"), ("carry", "pass")):
    G = F[F.etype != other].copy(); G["y"] = (G.etype == kind).astype(int)
    run(G, "y", True, f"box5_{kind}_entry")
run(F[F.nextxt.notna()].copy(), "nextxt", False, "next_pass_xT_R2")
rep["results"] = res
(OUT / "nte_scramble_test.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str))
