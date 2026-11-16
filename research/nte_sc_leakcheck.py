"""Is SkillCorner's passing-option menu built with hindsight? Diagnostics for the SC comparison.

1. Receiver hit rate: at carrier frames inside a possession that ends in a targeted pass, how often
   is the eventual receiver among SkillCorner's active options, by time before the pass? Compared
   with our live model's top-k hit rate where k matches the number of SC options at that frame.
   A menu that 'knows' the receiver will hit far above a model that uses only the present.
2. Head to head by time to end of the player possession (> 1 s v <= 1 s), for any5 and nextxt.
   If SkillCorner's edge sits in the last second, it is mostly timing or hindsight near the pass.
"""
import json, sys
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, MatchTrack, OUT, FPS
from nte_step3_validity import compare

d, matches, players = load_events()
pp, tp = stitch_possessions(d)
F = pd.read_parquet(OUT / "nte_step3_frames.parquet")
C = pd.read_parquet(OUT / "nte_live_cands.parquet", columns=["match_id", "frame", "slot", "P"])
po = d[d.event_type == "passing_option"][["match_id", "associated_player_possession_event_id", "player_id", "frame_start", "frame_end"]]
P = pp[["match_id", "tp", "event_id", "frame_start", "frame_end", "end_type", "player_targeted_id"]]
rows = []
for mid, g in F.groupby("match_id"):
    M = MatchTrack(mid, players)
    m = pd.merge_asof(g[["frame", "tp"]].sort_values("frame"), P[P.match_id == mid].drop(columns="match_id").sort_values("frame_start"),
                      left_on="frame", right_on="frame_start", by="tp", direction="backward")
    m = m[(m.frame <= m.frame_end) & (m.end_type == "pass") & m.player_targeted_id.notna()]
    m = m[m.player_targeted_id.isin(M.slot)]
    m["tslot"] = m.player_targeted_id.map(M.slot)
    o = po[po.match_id == mid].rename(columns={"associated_player_possession_event_id": "event_id"})
    j = m[["frame", "event_id", "player_targeted_id"]].merge(o, on="event_id", how="left")
    j["act"] = (j.frame_start <= j.frame) & (j.frame <= j.frame_end)
    j = j[j.act]
    nopt = j.groupby("frame").size(); hit = j.assign(h=j.player_id == j.player_targeted_id).groupby("frame").h.max()
    c = C[C.match_id == mid]
    c = c.merge(m[["frame", "tslot"]], on="frame")
    c["rank"] = c.groupby("frame").P.rank(ascending=False, method="first")
    m = m.set_index("frame")
    m["n_sc"] = nopt.reindex(m.index).fillna(0).values
    m["sc_hit"] = hit.reindex(m.index).fillna(False).astype(bool).values
    rk = c[c.slot == c.tslot].set_index("frame")["rank"]
    m["our_rank"] = rk.reindex(m.index).values
    m["tte"] = (m.frame_end - m.index) / FPS
    m["match_id"] = mid
    rows.append(m.reset_index())
R = pd.concat(rows, ignore_index=True)
R = R[R.n_sc > 0]
R["our_hit_k"] = R.our_rank <= R.n_sc
R["bucket"] = pd.cut(R.tte, [-0.01, 0.35, 0.75, 1.25, 2.25, 99], labels=["0-0.3 s", "0.4-0.7", "0.8-1.2", "1.3-2.2", ">2.2 s"])
tab = R.groupby("bucket", observed=True).agg(n=("sc_hit", "size"), mean_sc_options=("n_sc", "mean"), sc_hit=("sc_hit", "mean"), our_topk_hit=("our_hit_k", "mean")).round(3)
rep = dict(receiver_hit_by_time_to_pass=tab.reset_index().astype({"bucket": str}).to_dict(orient="records"),
           overall=dict(n=int(len(R)), sc_hit=round(float(R.sc_hit.mean()), 3), our_topk_hit=round(float(R.our_hit_k.mean()), 3),
                        mean_sc_options=round(float(R.n_sc.mean()), 2)))
print(json.dumps(rep, indent=1))
(OUT / "nte_sc_leakcheck.json").write_text(json.dumps(rep, indent=1))
