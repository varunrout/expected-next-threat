"""Export data for the design document: one live frame with all layers, plus chart numbers."""
import json, numpy as np, pandas as pd
from nte_common import load_events, MatchTrack, OUT
d, matches, players = load_events()
S = pd.read_parquet(OUT / "nte_action_scored.parquet")
C = pd.read_parquet(OUT / "nte_live_cands.parquet")
F = pd.read_parquet(OUT / "nte_live_frames.parquet")
mid, tpi = 1996435, 2092   # goal possession used in the strips
g = S[(S.match_id == mid) & (S.tp == tpi)].sort_values("frame")
# a frame in the build-up where carry and pass both matter: max ent_full with p_keep >= 0.35
cand = g[(g.p_keep >= 0.35)]
row = cand.loc[cand.ent_full.idxmax()] if len(cand) else g.loc[g.ent_full.idxmax()]
f = int(row.frame); fr = F[(F.match_id == mid) & (F.frame == f)].iloc[0]; s = fr.sign
M = MatchTrack(mid, players)
team = M.team[int(fr.carrier_slot)]
opp = np.where((M.team != team) & ~np.isnan(M.X[f]))[0]
c = C[(C.match_id == mid) & (C.frame == f)]
sg = np.sign(row.cy + 1e-6)
out = dict(match=f"{matches.at[mid,'home_team']} v {matches.at[mid,'away_team']}", minute=int(d[(d.match_id==mid)&(d.frame_start<=f)].minute_start.max()),
  t_in=round((f - g.frame.min()) / 10, 1), L=float(matches.at[mid, "pitch_length"]), W=float(matches.at[mid, "pitch_width"]),
  carrier=[round(float(row.cx), 1), round(float(row.cy), 1)],
  carry_mu=[round(float(row.cx + row.mdx), 1), round(float(row.cy + row.mdy * sg), 1)], carry_sd=[round(float(row.sdx), 2), round(float(row.sdy), 2)],
  p=dict(keep=round(float(row.p_keep), 3), pass_=round(float(row.p_pass), 3), shot=round(float(row.p_shot), 4), other=round(float(row.p_other), 3)),
  v=dict(carry=round(float(row.V_carry), 4), pass_=round(float(row.ent), 4), shot=round(float(row.xg_here), 4)),
  ent_full=round(float(row.ent_full), 4), ball_xt=round(float(fr.xt_ball), 4),
  mates=[[round(float(q.x), 1), round(float(q.y), 1), round(float(q.P), 3), round(float(q.xt_tgt), 4)] for q in c.itertuples()],
  defs=[[round(float(M.X[f, k] * s), 1), round(float(M.Y[f, k] * s), 1)] for k in opp],
  timeline=[[round((r.frame - g.frame.min()) / 10, 1), round(float(r.ent_full), 4), round(float(r.ent_pass_part + 0), 4), round(float(r.ent_carry_part), 4), round(float(r.xt_here), 4)] for r in g.itertuples()])
rep = {k: json.loads((OUT / f"{k}.json").read_text()) for k in ["nte_step1_report_lag2", "nte_step1_live_report", "nte_action_report", "nte_action_validity", "nte_sc_ablation", "nte_sc_leakcheck", "nte_sc_compare"]}
out["rel_engine"] = rep["nte_step1_report_lag2"]["models"]["full"]["reliability_candidate"]
out["rel_live"] = rep["nte_step1_live_report"]["live"]["reliability_candidate"]
out["carry_cal"] = rep["nte_action_report"]["carry_destination"]["model_E_xT"]["decile_calibration"]
out["action_rel"] = {k: v["reliability"] for k, v in rep["nte_action_report"]["action_engine"]["per_class"].items()}
out["validity"] = {t: {k: v for k, v in r.items() if isinstance(v, dict)} for t, r in rep["nte_action_validity"]["results"].items()}
out["sc_ablation"] = rep["nte_sc_ablation"]["results"]
out["sc_leak"] = rep["nte_sc_leakcheck"]["receiver_hit_by_time_to_pass"]
out["sc_raw"] = {t: {k: v for k, v in r.items() if isinstance(v, dict)} for t, r in rep["nte_sc_compare"]["results"].items()}
json.dump(out, open(OUT / "designdoc_data.json", "w"), separators=(",", ":"))
print({k: out[k] for k in ["match", "minute", "t_in", "carrier", "carry_mu", "carry_sd", "p", "v", "ent_full", "ball_xt"]}, len(out["mates"]), len(out["defs"]), len(out["timeline"]))
