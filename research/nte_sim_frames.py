"""Scenario Simulator S1: shared player-frame table for the movement library (step 2) and defender
response model (step 3).

Frames: every 0.2 s inside player possessions (carrier known), all 22 players. Coordinates are
normalised to the in-possession team's attacking direction (x towards the opponent goal).
Per player-frame: position at t, velocity over the last 1 s and 0.5 s, future displacement over
0.5 s and 1 s (targets), detection at t and t+1 s, ball and carrier state and their future movement.
Rows need the player at t-1 s, t, t+1 s (no NaN). Writes nte_out/nte_sim_pf.parquet.
"""
import sys
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, MatchTrack, OUT, FPS

H = FPS

if __name__ == "__main__":
    d, matches, players = load_events()
    pp, tp = stitch_possessions(d)
    out = []
    for mid, g in pp.groupby("match_id"):
        M = MatchTrack(mid, players)
        L, W = matches.at[mid, "pitch_length"], matches.at[mid, "pitch_width"]
        fr, cs, sg, ph, tpi = [], [], [], [], []
        for r in g.itertuples():
            k = M.slot.get(r.player_id)
            if k is None:
                continue
            fs = np.arange(int(r.frame_start), int(r.frame_end) + 1, 2)
            fs = fs[(fs >= H) & (fs + H < M.nf)]
            fr.append(fs); cs.append(np.full(len(fs), k)); sg.append(np.full(len(fs), 1 if r.attacking_side == "left_to_right" else -1))
            ph.append(np.full(len(fs), r.team_in_possession_phase_type or "none", dtype=object)); tpi.append(np.full(len(fs), r.tp))
        f = np.concatenate(fr); c = np.concatenate(cs); s = np.concatenate(sg); phs = np.concatenate(ph); tps = np.concatenate(tpi)
        f, ix = np.unique(f, return_index=True); c, s, phs, tps = c[ix], s[ix], phs[ix], tps[ix]
        n, K = len(f), len(M.pids)
        S = s[:, None].astype(np.float32)
        X0, Y0 = M.X[f] * S, M.Y[f] * S
        Xm, Ym = M.X[f - H] * S, M.Y[f - H] * S
        Xh, Yh = M.X[f - H // 2] * S, M.Y[f - H // 2] * S
        Xp5, Yp5 = M.X[f + H // 2] * S, M.Y[f + H // 2] * S
        Xp, Yp = M.X[f + H] * S, M.Y[f + H] * S
        r_ = np.arange(n)
        cx, cy = X0[r_, c], Y0[r_, c]
        bx, by = M.BX[f] * s, M.BY[f] * s
        bx = np.where(np.isnan(bx), cx, bx); by = np.where(np.isnan(by), cy, by)
        bxp, byp = M.BX[f + H] * s, M.BY[f + H] * s
        bxp = np.where(np.isnan(bxp), bx, bxp); byp = np.where(np.isnan(byp), by, byp)
        tm = M.team[c]
        att = (M.team[None, :] == tm[:, None])
        rows = np.repeat(r_, K); slots = np.tile(np.arange(K), n)
        D = pd.DataFrame(dict(match_id=mid, frame=f[rows], tp=tps[rows], slot=slots, pid=M.pids[slots], att=att.ravel(),
                              gk=M.gk[slots], is_carrier=(slots == c[rows]), phase=phs[rows], L=L, W=W, sign=s[rows],
                              x=X0.ravel(), y=Y0.ravel(), vx=(X0 - Xm).ravel(), vy=(Y0 - Ym).ravel(),
                              vx5=((X0 - Xh) * 2).ravel(), vy5=((Y0 - Yh) * 2).ravel(),
                              dx5=(Xp5 - X0).ravel(), dy5=(Yp5 - Y0).ravel(), dx=(Xp - X0).ravel(), dy=(Yp - Y0).ravel(),
                              det0=M.DET[f].ravel(), det1=M.DET[f + H].ravel(),
                              bx=bx[rows], by=by[rows], bdx=(bxp - bx)[rows], bdy=(byp - by)[rows],
                              cx=cx[rows], cy=cy[rows], cdx=(Xp[r_, c] - cx)[rows], cdy=(Yp[r_, c] - cy)[rows]))
        D = D[np.isfinite(D[["x", "vx", "vx5", "dx", "dx5"]]).all(1)]
        out.append(D)
        print(mid, n, len(D), file=sys.stderr, flush=True)
    P = pd.concat(out, ignore_index=True)
    for c_ in P.select_dtypes("float64").columns:
        P[c_] = P[c_].astype(np.float32)
    P.to_parquet(OUT / "nte_sim_pf.parquet")
    print(len(P), file=sys.stderr)
