"""Descriptive: does ENT signal danger earlier than the ball's own xT? (association only)

For each team possession with at least 5 carrier frames: first time ENT crosses a threshold v first
time ball xT crosses the same threshold. Reported for possessions that became dangerous (shot or
box touch, event definition) and for those that did not (how often the engine 'cries wolf').
Thresholds 0.03 and 0.05 (fixed xT grid: final-third cell mean about 0.05).
"""
import json
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, OUT, FPS

d, matches, players = load_events()
pp, tp = stitch_possessions(d)
F = pd.read_parquet(OUT / "nte_live_frames.parquet").sort_values(["tp", "frame"])
danger = tp.danger
rep = {}
for thr in (0.03, 0.05):
    rows = []
    for k, g in F.groupby("tp"):
        if len(g) < 5:
            continue
        e = g.frame.values[g.ent.values >= thr]; b = g.frame.values[g.xt_ball.values >= thr]
        u = g.frame.values[g.ud_base.values >= thr]
        rows.append(dict(tp=k, danger=bool(danger.get(k, False)), ent_hit=len(e) > 0, ball_hit=len(b) > 0, ud_hit=len(u) > 0,
                         lead_s=((b[0] - e[0]) / FPS) if len(e) and len(b) else np.nan,
                         ent_first_only=len(e) > 0 and (len(b) == 0 or e[0] < b[0])))
    R = pd.DataFrame(rows)
    out = {}
    for lab, S in (("dangerous", R[R.danger]), ("not_dangerous", R[~R.danger])):
        out[lab] = dict(n=int(len(S)), share_ent_crossed=round(float(S.ent_hit.mean()), 3),
                        share_ball_xt_crossed=round(float(S.ball_hit.mean()), 3), share_ud_crossed=round(float(S.ud_hit.mean()), 3),
                        share_ent_first=round(float(S.ent_first_only.mean()), 3),
                        median_lead_s_when_both=round(float(S.lead_s.median()), 2) if S.lead_s.notna().any() else None,
                        n_both=int(S.lead_s.notna().sum()))
    rep[f"thr_{thr}"] = out
(OUT / "nte_leadtime.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
