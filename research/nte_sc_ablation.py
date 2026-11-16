"""Ablation of SkillCorner features (possession values v option menu v causal option menu), frames > 1 s before the end of the player possession.
Does the engine beat what SkillCorner already ships? (association only)

At every carrier frame, SkillCorner's own numbers available for that moment:
  sc_epv     : possession_epv_for_start of the current player possession
  sc_xshot   : xshot_player_possession_start
  sc_xloss   : xloss_player_possession_start
  passing options active at the frame (frame_start <= f <= frame_end, same player possession):
  sc_opt_n, sc_opt_max_xthreat, sc_opt_sum_xthreat, sc_opt_ev (sum xThreat x xPass), sc_opt_ndanger
Caveat: SkillCorner's passing options are a pre-filtered menu built by SkillCorner and may use
information from around the frame (option windows are defined from tracking over time), which,
if anything, favours SkillCorner here.

Comparisons (same frames, weights, folds and bootstraps as step 3; N as before):
  N+SC v N                    SkillCorner's value over naive tracking
  N+ENT_full v N              ours
  N+ENT_full v N+SC           head to head (positive = ours better)
  N+SC+ENT_full v N+SC        does ours add beyond SkillCorner?
  N+SC+ENT_full v N+ENT_full  does SkillCorner add beyond ours?
  N+SC+ENT_pass v N+SC        pass-only engine beyond SkillCorner
Targets: any5, box5 by carry, box5 by pass, shot5, bigxt5, and nextxt (xT where the next
targeted pass is received, R^2).
"""
import json, sys
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, xt_at, OUT
from nte_step3_validity import compare

d, matches, players = load_events()
pp, tp = stitch_possessions(d)
xt = np.load(OUT / "nte_xt_grid.npy")
F = pd.read_parquet(OUT / "nte_step3_frames.parquet")
S = pd.read_parquet(OUT / "nte_action_scored.parquet", columns=["match_id", "frame", "ent_full", "xt_cv", "sp1", "xg_here"])
F = F.merge(S, on=["match_id", "frame"], how="left").merge(pd.read_parquet(OUT / "nte_etype.parquet"), on=["match_id", "frame"], how="left")
F["aby"] = F.by.abs(); F["sp1"] = F.sp1.fillna(0)

# current player possession for each frame
P = pp[["match_id", "tp", "event_id", "frame_start", "frame_end", "possession_epv_for_start", "xshot_player_possession_start",
        "xloss_player_possession_start", "end_type", "player_targeted_id", "player_targeted_x_reception", "player_targeted_y_reception",
        "player_targeted_x_pass", "player_targeted_y_pass"]].copy()
F = F.sort_values("frame").reset_index(drop=True)
parts = []
for mid, g in F.groupby("match_id"):
    m = pd.merge_asof(g.reset_index(), P[P.match_id == mid].drop(columns="match_id").sort_values("frame_start"),
                      left_on="frame", right_on="frame_start", by="tp", direction="backward")
    parts.append(m.set_index("index"))
F = pd.concat(parts).sort_index()
ok = F.frame <= F.frame_end
for c in ["event_id", "possession_epv_for_start", "xshot_player_possession_start", "xloss_player_possession_start"]:
    F.loc[~ok, c] = np.nan
F = F.rename(columns={"possession_epv_for_start": "sc_epv", "xshot_player_possession_start": "sc_xshot", "xloss_player_possession_start": "sc_xloss"})

# active passing options per frame
po = d[d.event_type == "passing_option"][["match_id", "associated_player_possession_event_id", "frame_start", "frame_end", "xthreat",
                                          "xpass_completion", "dangerous", "peak_passing_option_frame"]].rename(columns={"associated_player_possession_event_id": "event_id",
                                                                                            "frame_start": "o0", "frame_end": "o1"})
po = po.dropna(subset=["event_id"])
po["ev"] = po.xthreat * po.xpass_completion
po["dangerous"] = po.dangerous.fillna(False).astype(float)
key = F[["match_id", "event_id", "frame"]].dropna().reset_index()
J = key.merge(po, on=["match_id", "event_id"], how="inner")
J = J[(J.o0 <= J.frame) & (J.frame <= J.o1)]
Jc = J[J.peak_passing_option_frame <= J.frame]  # causal: option value measured at a peak already reached
aggc = Jc.groupby("index").agg(scc_opt_n=("xthreat", "size"), scc_opt_max_xthreat=("xthreat", "max"), scc_opt_sum_xthreat=("xthreat", "sum"),
                               scc_opt_ev=("ev", "sum"), scc_opt_ndanger=("dangerous", "sum"))
agg = J.groupby("index").agg(sc_opt_n=("xthreat", "size"), sc_opt_max_xthreat=("xthreat", "max"), sc_opt_sum_xthreat=("xthreat", "sum"),
                             sc_opt_ev=("ev", "sum"), sc_opt_ndanger=("dangerous", "sum"))
F = F.join(agg).join(aggc)
for c in ["scc_opt_n", "scc_opt_max_xthreat", "scc_opt_sum_xthreat", "scc_opt_ev", "scc_opt_ndanger"]:
    F[c] = F[c].fillna(0.0).astype(float)
F["sc_opt_n"] = F.sc_opt_n.fillna(0); F["sc_opt_ndanger"] = F.sc_opt_ndanger.fillna(0).astype(float)
for c in ["sc_opt_max_xthreat", "sc_opt_sum_xthreat", "sc_opt_ev"]:
    F[c] = F[c].fillna(0.0)

# next targeted pass reception xT (frames inside a possession ending in a targeted pass)
L = F.match_id.map(matches.pitch_length); W = F.match_id.map(matches.pitch_width)
rx = F.player_targeted_x_reception.fillna(F.player_targeted_x_pass); ry = F.player_targeted_y_reception.fillna(F.player_targeted_y_pass)
has = ok & (F.end_type == "pass") & F.player_targeted_id.notna() & rx.notna() & ry.notna()
F["nextxt"] = np.nan
F.loc[has, "nextxt"] = xt_at(xt, rx[has].values, ry[has].values, L[has].values, W[has].values)

SC = ["sc_epv", "sc_xshot", "sc_xloss", "sc_opt_n", "sc_opt_max_xthreat", "sc_opt_sum_xthreat", "sc_opt_ev", "sc_opt_ndanger"]
rep = dict(n_frames=int(len(F)), coverage=dict(share_with_sc_epv=round(float(F.sc_epv.notna().mean()), 4),
                                               share_with_active_option=round(float((F.sc_opt_n > 0).mean()), 4),
                                               mean_active_options=round(float(F.sc_opt_n.mean()), 3)),
           corr_ent_full_v_sc_epv=round(float(F[["ent_full", "sc_epv"]].corr().iloc[0, 1]), 3),
           corr_ent_v_sc_opt_max=round(float(F[["ent", "sc_opt_max_xthreat"]].corr().iloc[0, 1]), 3))
print(json.dumps(rep), file=sys.stderr)
T = pd.read_parquet(OUT / "nte_action_scored.parquet", columns=["match_id", "frame", "tte"])
F = F.merge(T, on=["match_id", "frame"], how="left")
F = F[F.tte > 1.0].reset_index(drop=True)
rep["n_frames_tte_gt_1s"] = int(len(F))
rep["share_active_options_causal"] = round(float((F.scc_opt_n > 0).mean()), 4)
ms = F.match_id.unique().copy(); rng = np.random.default_rng(0); rng.shuffle(ms); folds = np.array_split(ms, 5)
A = ["bx", "by", "aby", "xt_ball"]; N = A + ["max_mate_xt", "mean_mate_xt", "ent_dist"]
SCP = ["sc_epv", "sc_xshot", "sc_xloss"]
SCO = ["sc_opt_n", "sc_opt_max_xthreat", "sc_opt_sum_xthreat", "sc_opt_ev", "sc_opt_ndanger"]
SCC = ["scc_opt_n", "scc_opt_max_xthreat", "scc_opt_sum_xthreat", "scc_opt_ev", "scc_opt_ndanger"]
res = {}
def run(G, target, label, cls=True):
    G = G.reset_index(drop=True); G["w"] = 1.0 / G.groupby("tp").tp.transform("size"); c = {}
    o = {}
    for nm, fs in (("SC possession values (EPV, xShot, xLoss)", SCP), ("SC option menu as listed", SCO), ("SC option menu, causal", SCC),
                   ("SC possession values + causal menu", SCP + SCC)):
        o[nm + " v N"] = compare(G, N, N + fs, target, cls, folds, nboot=500, cache=c)
        o["head_to_head: ENT_full v " + nm] = compare(G, N + fs, N + ["ent_full"], target, cls, folds, nboot=500, cache=c)
        o["ENT_full beyond " + nm] = compare(G, N + fs, N + fs + ["ent_full"], target, cls, folds, nboot=500, cache=c)
    res[label] = o
    print(label, json.dumps(o), file=sys.stderr)
run(F, "any5", "any5")
run(F[F.nextxt.notna()].copy(), "nextxt", "next_pass_xT_R2", cls=False)
rep["results"] = res
(OUT / "nte_sc_ablation.json").write_text(json.dumps(rep, indent=1, default=str))
