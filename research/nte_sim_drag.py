"""Scenario Simulator kill test S1, step 1: drag volume.

Runs: SkillCorner off-ball runs of subtype dropping_off, coming_short, pulling_wide, pulling_half_space.
For each run, candidate defenders are opponents (not the goalkeeper) within R0 = 5 m of the runner at frame_start.
A candidate FOLLOWS if, over frame_start -> frame_end:
  - his displacement projected on the runner's displacement direction is >= 8 m, and
  - the angle between his displacement and the runner's is <= 45 degrees, and
  - he is still within 8 m of the runner at frame_end (he went with him, not elsewhere).
The dragged defender of a run is the follower with the largest projection. Loose and strict variants
are reported as sensitivity. Detection share (both players detected at start and end) is reported.
Writes nte_out/nte_sim_drags.parquet (one row per target run, with follower info) and nte_sim_drag.json.
"""
import json, sys
import numpy as np, pandas as pd
from nte_common import load_events, MatchTrack, OUT

TYPES = ["dropping_off", "coming_short", "pulling_wide", "pulling_half_space"]
R0 = 5.0


def classify(M, f0, f1, rs, opp_slots, proj_min=8.0, ang_max=45.0, end_max=8.0):
    rx0, ry0, rx1, ry1 = M.X[f0, rs], M.Y[f0, rs], M.X[f1, rs], M.Y[f1, rs]
    rd = np.array([rx1 - rx0, ry1 - ry0]); rlen = np.hypot(*rd)
    best = None
    for k in opp_slots:
        dx0, dy0 = M.X[f0, k], M.Y[f0, k]
        if np.isnan(dx0) or np.hypot(dx0 - rx0, dy0 - ry0) > R0:
            continue
        dd = np.array([M.X[f1, k] - dx0, M.Y[f1, k] - dy0]); dlen = np.hypot(*dd)
        proj = float(dd @ rd / rlen) if rlen > 0 else 0.0
        cosang = float(dd @ rd / (rlen * dlen)) if rlen > 0 and dlen > 0 else 0.0
        endd = float(np.hypot(M.X[f1, k] - rx1, M.Y[f1, k] - ry1))
        row = dict(slot=int(k), d0=float(np.hypot(dx0 - rx0, dy0 - ry0)), proj=proj, ddisp=float(dlen), cos=cosang, end_d=endd,
                   det=bool(M.DET[f0, k] and M.DET[f1, k]))
        row["follow"] = proj >= proj_min and cosang >= np.cos(np.radians(ang_max)) and endd <= end_max
        if best is None or (row["follow"], row["proj"]) > (best["follow"], best["proj"]):
            best = row
    return best, float(rlen)


if __name__ == "__main__":
    d, matches, players = load_events()
    runs = d[(d.event_type == "off_ball_run") & d.event_subtype.isin(TYPES)].copy()
    out = []
    for mid, g in runs.groupby("match_id"):
        M = MatchTrack(mid, players)
        for r in g.itertuples():
            rs = M.slot.get(r.player_id)
            f0, f1 = int(r.frame_start), int(r.frame_end)
            if rs is None or f1 >= M.nf or np.isnan(M.X[f0, rs]) or np.isnan(M.X[f1, rs]):
                continue
            opp = np.where((M.team != r.team_id) & ~M.gk)[0]
            res = {}
            for lab, kw in (("main", {}), ("loose", dict(proj_min=6.0, ang_max=60.0, end_max=10.0)),
                            ("strict", dict(proj_min=8.0, ang_max=30.0, end_max=5.0))):
                b, rlen = classify(M, f0, f1, rs, opp, **kw)
                res[lab] = b
            b = res["main"]
            row = dict(match_id=mid, event_id=r.event_id, subtype=r.event_subtype, team=r.team_shortname, team_id=r.team_id,
                       player_id=r.player_id, f0=f0, f1=f1, dur=(f1 - f0) / 10, run_len=rlen, runner_det=bool(M.DET[f0, rs] and M.DET[f1, rs]),
                       has_cand=b is not None, targeted=bool(r.targeted), received=bool(r.received),
                       phase=r.team_in_possession_phase_type, third=r.third_start, sign=1 if r.attacking_side == "left_to_right" else -1)
            if b is not None:
                row.update(def_slot=b["slot"], def_pid=int(M.pids[b["slot"]]), d0=b["d0"], proj=b["proj"], cos=b["cos"], end_d=b["end_d"],
                           def_det=b["det"], follow=b["follow"],
                           follow_loose=bool(res["loose"]["follow"]), follow_strict=bool(res["strict"]["follow"]))
                row["def_team"] = int(M.team[b["slot"]])
            out.append(row)
        print(mid, len(g), file=sys.stderr, flush=True)
    R = pd.DataFrame(out)
    for c in ("follow", "follow_loose", "follow_strict", "def_det"):
        R[c] = R[c].fillna(False).astype(bool)
    tn = d[["team_id", "team_shortname"]].dropna().drop_duplicates().set_index("team_id").team_shortname
    R["def_team_name"] = R.def_team.map(tn)
    R.to_parquet(OUT / "nte_sim_drags.parquet")
    F = R[R.follow]
    rep = dict(
        n_target_runs=int(len(R)), n_with_defender_within_5m=int(R.has_cand.sum()),
        n_follows=int(R.follow.sum()), n_follows_loose=int(R.follow_loose.sum()), n_follows_strict=int(R.follow_strict.sum()),
        n_follows_all_detected=int((R.follow & R.def_det & R.runner_det).sum()),
        by_type=R.groupby("subtype").agg(runs=("event_id", "size"), cand=("has_cand", "sum"), follows=("follow", "sum"),
                                         loose=("follow_loose", "sum"), strict=("follow_strict", "sum")).astype(int).to_dict("index"),
        follows_by_attacking_team=F.team.value_counts().to_dict(),
        follows_by_defending_team=F.def_team_name.value_counts().to_dict(),
        runs_by_attacking_team=R.team.value_counts().to_dict(),
        follows_per_match=F.groupby("match_id").size().describe().round(1).to_dict(),
        follow_rate_given_candidate=round(float(R.follow.sum() / R.has_cand.sum()), 3),
        follows_by_third=F.third.value_counts().to_dict(),
        follow_targeted_share=round(float(F.targeted.mean()), 3),
        median_follow_proj=round(float(F.proj.median()), 1), median_run_len=round(float(F.run_len.median()), 1),
        median_run_dur=round(float(F.dur.median()), 1),
    )
    (OUT / "nte_sim_drag.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
