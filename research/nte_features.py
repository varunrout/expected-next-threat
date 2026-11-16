"""Candidate features for the all-teammate receiver model (rebuilt from the Pass Disguise method).

One row per (frame, outfield teammate of the carrier). Features use positions plus
attacker movement only: receiver's last 1 s run, passer's last 0.5 s movement towards
each candidate, and static defender geometry (nearest defender, lane obstruction).
Coordinates are flipped so the team in possession attacks +x.

Run as a script to build the step-1 pass dataset (open-play targeted passes, frozen
0.2 s before release at player-possession frame_end).
"""
import sys
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, MatchTrack, OUT, FPS

FEATS_POS = ["d", "dxr", "adyr", "xj", "ayj", "dgoal_j", "rank_d", "d_rel_min", "n_cand",
             "nd_j", "nd3_j", "lane_min", "lane_n2", "xp", "ayp"]
FEATS_MOVE = ["vxj", "vyj_out", "spj", "vrad_j", "vlat_j", "vpj_to", "vp_sp", "vp_cos"]
FEATS_ALL = FEATS_POS + FEATS_MOVE


def cand_features(M, frames, pslots, teams, signs, L, W, chunk=20000):
    """frames, pslots (passer slot), teams (team in possession), signs: 1-D arrays of equal length.
    Returns DataFrame with columns: row (index into inputs), slot, features, det_j."""
    out = []
    K = len(M.pids)
    for a in range(0, len(frames), chunk):
        f = frames[a:a + chunk]; p = pslots[a:a + chunk]; t = teams[a:a + chunk]; s = signs[a:a + chunk][:, None]
        n = len(f)
        X = M.X[f] * s; Y = M.Y[f] * s
        fl1 = np.maximum(f - FPS, 0); fl5 = np.maximum(f - FPS // 2, 0)
        VX = (X - M.X[fl1] * s); VY = (Y - M.Y[fl1] * s)  # m per 1 s
        r = np.arange(n)
        xp = X[r, p]; yp = Y[r, p]
        vpx = (xp - M.X[fl5, p] * s[:, 0]) * 2; vpy = (yp - M.Y[fl5, p] * s[:, 0]) * 2  # m/s over 0.5 s
        present = ~np.isnan(X)
        mate = (M.team[None, :] == t[:, None]) & ~M.gk[None, :] & present
        mate[r, p] = False
        opp = (M.team[None, :] != t[:, None]) & present  # all opponents incl. GK for geometry
        dxr = X - xp[:, None]; dyr = Y - yp[:, None]
        d = np.hypot(dxr, dyr)
        ux = dxr / np.maximum(d, 0.1); uy = dyr / np.maximum(d, 0.1)
        # candidate-defender distances and lane geometry (n, K, K)
        DX = X[:, :, None] - np.where(opp, X, np.nan)[:, None, :]
        DY = Y[:, :, None] - np.where(opp, Y, np.nan)[:, None, :]
        DD = np.hypot(DX, DY)
        nd = np.nanmin(np.where(np.isnan(DD), np.inf, DD), axis=2)
        nd3 = np.nansum(DD < 3, axis=2)
        ox = np.where(opp, X, np.nan)[:, None, :] - xp[:, None, None]
        oy = np.where(opp, Y, np.nan)[:, None, :] - yp[:, None, None]
        seg2 = np.maximum(d ** 2, 0.01)[:, :, None]
        tt = np.clip((ox * dxr[:, :, None] + oy * dyr[:, :, None]) / seg2, 0, 1)
        px_ = tt * dxr[:, :, None] - ox; py_ = tt * dyr[:, :, None] - oy
        perp = np.hypot(px_, py_)
        perp = np.where((tt > 0.05) & (tt < 0.98), perp, np.inf)
        lane_min = np.min(np.where(np.isnan(perp), np.inf, perp), axis=2)
        lane_n2 = np.sum(perp < 2, axis=2)
        dm = np.where(mate, d, np.inf)
        rank = np.argsort(np.argsort(dm, axis=1), axis=1) + 1
        dmin = dm.min(1, keepdims=True)
        vrad = VX * ux + VY * uy
        vlat = np.abs(-VX * uy + VY * ux)
        vp_to = vpx[:, None] * ux + vpy[:, None] * uy
        vp_sp = np.hypot(vpx, vpy)
        vp_cos = vp_to / np.maximum(vp_sp[:, None], 0.3)
        ii, jj = np.nonzero(mate)
        g = lambda A: A[ii, jj]
        df = pd.DataFrame(dict(
            row=ii + a, slot=jj, d=g(d), dxr=g(dxr), adyr=np.abs(g(dyr)), xj=g(X), ayj=np.abs(g(Y)),
            dgoal_j=np.hypot(L / 2 - g(X), g(Y)), rank_d=g(rank), d_rel_min=g(d) / np.maximum(dmin[ii, 0], 0.5),
            n_cand=mate.sum(1)[ii], nd_j=np.minimum(g(nd), 40), nd3_j=g(nd3), lane_min=np.minimum(g(lane_min), 30),
            lane_n2=g(lane_n2), xp=xp[ii], ayp=np.abs(yp[ii]),
            vxj=g(VX), vyj_out=g(VY) * np.sign(g(Y) + 1e-6), spj=np.hypot(g(VX), g(VY)), vrad_j=g(vrad), vlat_j=g(vlat),
            vpj_to=g(vp_to), vp_sp=vp_sp[ii], vp_cos=g(vp_cos),
            det_j=M.DET[f[ii], jj], yj=g(Y)))
        out.append(df)
    return pd.concat(out, ignore_index=True)


def build_pass_dataset(lag=2):
    d, matches, players = load_events()
    pp, tp = stitch_possessions(d)
    ps = pp[(pp.end_type == "pass") & pp.player_targeted_id.notna() & pp.game_interruption_before.isna()
            & (pp.team_in_possession_phase_type != "set_play")].copy()
    rows = []
    for mid, g in ps.groupby("match_id"):
        M = MatchTrack(mid, players)
        L, W = matches.at[mid, "pitch_length"], matches.at[mid, "pitch_width"]
        g = g[g.player_id.isin(M.slot) & g.player_targeted_id.isin(M.slot)]
        fr = (g.frame_end.values - lag).astype(int)
        ok = (fr >= FPS) & (fr < M.nf)
        g = g[ok]; fr = fr[ok]
        ps_ = g.player_id.map(M.slot).values
        sg = np.where(g.attacking_side.values == "left_to_right", 1.0, -1.0)
        C = cand_features(M, fr, ps_, g.team_id.values, sg, L, W)
        tgt = g.player_targeted_id.map(M.slot).values
        C["y"] = (C.slot.values == tgt[C.row.values]).astype(int)
        C["pass_uid"] = mid * 100000 + g.event_id.values[C.row.values].astype(np.int64)
        C["match_id"] = mid
        C["success"] = (g.pass_outcome.values[C.row.values] == "successful")
        C = C.drop(columns="row")
        rows.append(C)
        print(mid, len(g), file=sys.stderr)
    C = pd.concat(rows, ignore_index=True)
    has = C.groupby("pass_uid").y.transform("sum") == 1  # target must be among candidates
    C = C[has].reset_index(drop=True)
    return C


def build_live_train(max_lag=40, step=2):
    """Training set for the live engine: every 0.2 s carrier frame of each open-play targeted pass,
    from reception (frame_start) up to 0.2 s before release, capped at max_lag frames before release.
    Each pass is weighted once (w = 1 / frames of that pass). Adds t_on_ball (known live) and lag
    (time to release; NOT a feature, kept only for calibration-by-lag diagnostics)."""
    d, matches, players = load_events()
    pp, tp = stitch_possessions(d)
    ps = pp[(pp.end_type == "pass") & pp.player_targeted_id.notna() & pp.game_interruption_before.isna()
            & (pp.team_in_possession_phase_type != "set_play")].copy()
    out = []
    for mid, g in ps.groupby("match_id"):
        M = MatchTrack(mid, players)
        L, W = matches.at[mid, "pitch_length"], matches.at[mid, "pitch_width"]
        g = g[g.player_id.isin(M.slot) & g.player_targeted_id.isin(M.slot)].reset_index(drop=True)
        fr, ev, lg = [], [], []
        for i, r in enumerate(g.itertuples()):
            fe = int(r.frame_end)
            lo = max(int(r.frame_start), fe - max_lag)
            fs = np.arange(fe - 2, lo - 1, -step)
            if len(fs) == 0:
                fs = np.array([fe - 2])
            fs = fs[(fs >= FPS) & (fs < M.nf)]
            fr.append(fs); ev.append(np.full(len(fs), i)); lg.append(fe - fs)
        fr = np.concatenate(fr).astype(int); ev = np.concatenate(ev).astype(int); lg = np.concatenate(lg)
        ps_ = g.player_id.map(M.slot).values[ev]
        sg = np.where(g.attacking_side.values == "left_to_right", 1.0, -1.0)[ev]
        Cf = cand_features(M, fr, ps_, g.team_id.values[ev], sg, L, W)
        rr = Cf.row.values
        e = ev[rr]
        tgt = g.player_targeted_id.map(M.slot).values
        Cf["y"] = (Cf.slot.values == tgt[e]).astype(int)
        Cf["pass_uid"] = mid * 100000 + g.event_id.values[e].astype(np.int64)
        Cf["frame_uid"] = Cf.pass_uid * 100 + lg[rr] // step
        Cf["lag"] = lg[rr] / FPS
        Cf["t_on_ball"] = (fr[rr] - g.frame_start.values[e]) / FPS
        Cf["match_id"] = mid
        out.append(Cf.drop(columns="row"))
        print(mid, len(g), file=sys.stderr)
    C = pd.concat(out, ignore_index=True)
    C = C[C.groupby("frame_uid").y.transform("sum") == 1].reset_index(drop=True)
    C["w"] = 1.0 / C.groupby("pass_uid").frame_uid.transform("nunique")
    return C


if __name__ == "__main__":
    lag = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    C = build_pass_dataset(lag)
    C.to_parquet(OUT / f"nte_passcands_lag{lag}.parquet")
    print("passes", C.pass_uid.nunique(), "cand rows", len(C), "mean cands", round(len(C) / C.pass_uid.nunique(), 2))
