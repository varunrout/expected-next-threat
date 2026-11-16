"""Export compact JSON for the explainer page: xT grids, 3 possession replays, report numbers."""
import json, numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, fit_xt, MatchTrack, OUT, FPS
d, matches, players = load_events()
pp, tp = stitch_possessions(d)
out = {}
out["xt_fixed"] = np.round(fit_xt(pp, matches).reshape(12, 8), 4).tolist()
out["xt_legacy"] = np.round(fit_xt(pp, matches, legacy=True).reshape(12, 8), 4).tolist()
Fa = pd.read_parquet(OUT / "nte_live_frames.parquet"); CA = pd.read_parquet(OUT / "nte_live_cands.parquet")
meta = pd.read_csv(OUT / "nte_strips_meta.csv")
reps = []
for r in meta.itertuples():
    fr = Fa[Fa.tp == r.tp].sort_values("frame")
    mid = int(fr.match_id.iloc[0]); M = MatchTrack(mid, players)
    ppt = pp[pp.tp == r.tp].sort_values("frame_start")
    rows = list(ppt.itertuples())
    def actual(f):
        for i, q in enumerate(rows):
            if q.frame_start <= f <= q.frame_end:
                t = q.player_targeted_id if pd.notna(q.player_targeted_id) else (rows[i+1].player_id if i+1 < len(rows) else None)
                return M.slot.get(t, -1) if t is not None else -1
        return -1
    frames = []
    for f in fr.itertuples():
        s = f.sign; c = CA[(CA.match_id == mid) & (CA.frame == f.frame)]
        team = M.team[int(f.carrier_slot)]
        opp = np.where((M.team != team) & ~np.isnan(M.X[f.frame]))[0]
        frames.append(dict(t=round((f.frame - fr.frame.iloc[0]) / FPS, 1), ent=round(f.ent, 4), ud=round(f.ud_base, 4), uds=round(f.uds_base, 3),
            bxt=round(f.xt_ball, 4), b=[round(f.bx, 1), round(f.by, 1)],
            car=[round(float(M.X[f.frame, int(f.carrier_slot)] * s), 1), round(float(M.Y[f.frame, int(f.carrier_slot)] * s), 1)],
            act=int(actual(f.frame)),
            a=[[int(q.slot), round(float(q.x), 1), round(float(q.y), 1), round(float(q.P), 3), round(float(q.xt_tgt), 4), int(q.ung), int(q.det)] for q in c.itertuples()],
            d=[[round(float(M.X[f.frame, k] * s), 1), round(float(M.Y[f.frame, k] * s), 1)] for k in opp]))
    ev = [dict(t=round((q.frame_end - fr.frame.iloc[0]) / FPS, 1), type=q.end_type) for q in rows if q.end_type in ("pass", "shot")]
    hm = matches.loc[mid]
    reps.append(dict(label=r.label, title=f"{hm.home_team} v {hm.away_team}", minute=int(ppt.minute_start.iloc[0]), L=float(hm.pitch_length), W=float(hm.pitch_width), frames=frames, events=ev))
out["replays"] = reps
for k in ["nte_step1_report_lag2", "nte_step1_live_report", "nte_step1_lagcheck", "nte_step3_report", "nte_leadtime"]:
    out[k] = json.loads((OUT / f"{k}.json").read_text())
json.dump(out, open(OUT / "explainer_data.json", "w"), separators=(",", ":"))
print({k: len(json.dumps(v)) for k, v in out.items()})
