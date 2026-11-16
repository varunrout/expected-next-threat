"""How much danger comes from carries rather than passes, and does ENT see carry-driven danger?

1. Box entries (first per team possession, open-play possessions): from the tracked ball. Entry is a
   CARRY if the entry frame lies inside a player possession (someone has the ball as it crosses the
   line), a PASS if it lies between possessions (ball in flight).
2. Shots: shooter's possession. Carried in = shooter moved the ball >= 5 m before shooting;
   pass-fed = < 5 m after receiving a pass; other = started from a recovery/interception etc.
3. xT gain: within team possessions, carry gain = xT(end) - xT(start) of each player possession,
   pass gain = xT(next start) - xT(end) for completed passes. Positive gains summed.
4. Frame level: split the step-3 box-entry target (5 s) into pass entries and carry entries and
   rerun the validity comparison for each (frames whose window holds the other type are dropped).
All associations. Coordinates: events attack-normalised, tracking flipped with the team's side.
"""
import json, sys
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, xt_at, OUT, FPS, D
from nte_step3_validity import compare

d, matches, players = load_events()
pp, tp = stitch_possessions(d)
xt = np.load(OUT / "nte_xt_grid.npy")
pp = pp.join(matches[["pitch_length", "pitch_width"]], on="match_id")
rep = {}
inbox = lambda x, y, L: (x > L / 2 - 16.5) & (np.abs(y) < 20.16)

# ---- 1. box entries from tracked ball ----
ball = {}
for mid in tp.match_id.unique():
    fr = pd.read_parquet(D / "frames" / f"match_id={mid}", columns=["frame", "ball_x", "ball_y"])
    nf = int(fr.frame.max()) + 1
    bx = np.full(nf, np.nan); by = np.full(nf, np.nan)
    bx[fr.frame.values] = fr.ball_x.values; by[fr.frame.values] = fr.ball_y.values
    ball[mid] = (bx, by)
ivals = {k: g[["frame_start", "frame_end"]].values for k, g in pp.groupby("tp")}
entries = []
for k, r in tp[~tp.setpiece].iterrows():
    bx, by = ball[r.match_id]; L = matches.at[r.match_id, "pitch_length"]
    s = 1.0 if r.side == "left_to_right" else -1.0
    f = np.arange(int(r.f0), int(r.f1) + 1); f = f[f < len(bx)]
    ib = inbox(bx[f] * s, by[f] * s, L)
    if ib[0] or not ib.any():
        continue
    fe = f[np.argmax(ib)]
    iv = ivals[k]
    kind = "carry" if np.any((iv[:, 0] <= fe) & (fe <= iv[:, 1])) else "pass"
    entries.append(dict(tp=k, frame=fe, kind=kind))
E = pd.DataFrame(entries)
rep["box_entries_first_per_possession"] = dict(n=int(len(E)), share=E.kind.value_counts(normalize=True).round(3).to_dict(),
                                              counts=E.kind.value_counts().to_dict())

# ---- 2. shots ----
sh = pp[pp.end_type == "shot"].copy()
dist = np.hypot(sh.x_end - sh.x_start, sh.y_end - sh.y_start)
recv = sh.start_type.isin(["pass_reception"])
sh["kind"] = np.where(~recv, "other start (recovery, interception, set piece)", np.where(dist >= 5, "carried >= 5 m", "pass-fed (< 5 m)"))
rep["shots"] = dict(n=int(len(sh)), share=sh.kind.value_counts(normalize=True).round(3).to_dict(),
                    median_carry_m=round(float(dist.median()), 1))

# ---- 3. xT gain decomposition ----
nxt = pp.groupby(["match_id", "period"]).shift(-1)
L, W = pp.pitch_length.values, pp.pitch_width.values
x0 = xt_at(xt, pp.x_start.values, pp.y_start.values, L, W); x1 = xt_at(xt, pp.x_end.values, pp.y_end.values, L, W)
same = (nxt.tp == pp.tp).values & (pp.end_type == "pass").values
x2 = xt_at(xt, nxt.x_start.fillna(0).values, nxt.y_start.fillna(0).values, L, W)
carry_g = np.clip(x1 - x0, 0, None); pass_g = np.where(same, np.clip(x2 - x1, 0, None), 0)
pp["carry_g"] = carry_g; pp["pass_g"] = pass_g
dang = pp.tp.map(tp.danger).fillna(False).astype(bool)
for lab, m in (("all_possessions", np.ones(len(pp), bool)), ("dangerous_possessions", dang.values)):
    c, p_ = pp.carry_g[m].sum(), pp.pass_g[m].sum()
    rep.setdefault("xt_gain_positive", {})[lab] = dict(carry_share=round(float(c / (c + p_)), 3), pass_share=round(float(p_ / (c + p_)), 3))
# final third only (where danger is made)
ft = (pp.x_start > pp.pitch_length / 6).values
c, p_ = pp.carry_g[ft].sum(), pp.pass_g[ft].sum()
rep["xt_gain_positive"]["final_third_starts"] = dict(carry_share=round(float(c / (c + p_)), 3), pass_share=round(float(p_ / (c + p_)), 3))

# ---- 4. frame level: does ENT predict carry entries as well as pass entries? ----
F = pd.read_parquet(OUT / "nte_step3_frames.parquet")
F["aby"] = F.by.abs()
etype = np.full(len(F), "", object)
for mid, g in F.groupby("match_id"):
    bx, by = ball[mid]; L = g.L.iloc[0]
    for i, r in zip(g.index.values, g[["frame", "tp", "sign"]].itertuples(index=False)):
        f0 = int(r.frame); end = int(tp.at[r.tp, "f1"]); f1 = min(f0 + 5 * FPS, end, len(bx) - 1)
        f = np.arange(f0 + 1, f1 + 1)
        if len(f) == 0:
            continue
        ib = inbox(bx[f] * r.sign, by[f] * r.sign, L)
        if not ib.any():
            continue
        fe = f[np.argmax(ib)]; iv = ivals[r.tp]
        etype[i] = "carry" if np.any((iv[:, 0] <= fe) & (fe <= iv[:, 1])) else "pass"
F["etype"] = etype
rep["frame_level_box5_split"] = dict(n_frames=int(len(F)), share_frames_pass_entry=round(float((F.etype == "pass").mean()), 4),
                                     share_frames_carry_entry=round(float((F.etype == "carry").mean()), 4))
ms = F.match_id.unique().copy(); rng = np.random.default_rng(0); rng.shuffle(ms); folds = np.array_split(ms, 5)
A = ["bx", "by", "aby", "xt_ball"]; N = A + ["max_mate_xt", "mean_mate_xt", "ent_dist"]; EU = ["ent", "ud_base", "uds_base"]
res = {}
for kind, other in (("pass", "carry"), ("carry", "pass")):
    G = F[F.etype != other].reset_index(drop=True)
    G["y_" + kind] = (G.etype == kind).astype(int)
    G["w"] = 1.0 / G.groupby("tp").tp.transform("size")
    res[kind] = dict(n_frames=int(len(G)), base_rate=round(float(np.average(G["y_" + kind], weights=G.w)), 4),
                     **{"A+ENT+UD v A": compare(G, A, A + EU, "y_" + kind, True, folds, nboot=500),
                        "N+ENT+UD v N": compare(G, N, N + EU, "y_" + kind, True, folds, nboot=500)})
    print(kind, res[kind], file=sys.stderr)
rep["validity_by_entry_type_box5"] = res
(OUT / "nte_carry_check.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str))
