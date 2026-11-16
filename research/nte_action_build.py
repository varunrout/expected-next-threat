"""Full next-action engine, part 1: features and labels for every carrier frame.

At each 0.2 s carrier frame, what does the carrier do within the next 1 s?
  keep  : still has the ball 1 s later (carry / dribble / hold)
  pass  : his player possession ends in a pass within 1 s
  shot  : ends in a shot within 1 s
  other : ends any other way within 1 s (possession loss, clearance, foul suffered, unknown)
For 'keep' frames, the carry target is his tracked position 1 s later (attack-normalised).

Features are carrier-centric (position, 0.5 s and 1 s velocity, time on ball, nearest and
closing defenders, defenders in a 45-degree cone ahead, goal-side defenders, teammates ahead,
xG and xT at his position) plus summaries of the pass layer from step 2 (top receiver P, ENT,
max/mean teammate xT). Output: nte_out/nte_action_frames.parquet.
"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from nte_common import load_events, stitch_possessions, xt_at, MatchTrack, OUT, FPS

H = FPS  # 1 s horizon


def fit_xg(pp, matches):
    """P(goal | shot) from distance and angle (same form as the xT goal model)."""
    pp = pp.join(matches[["pitch_length"]], on="match_id")
    sh = pp[pp.end_type == "shot"]
    half = sh.pitch_length.values / 2
    dx = half - sh.x_end.values; y = sh.y_end.values
    dist = np.hypot(dx, y); ang = np.abs(np.arctan2(7.32 * dx, dx ** 2 + y ** 2 - 3.66 ** 2))
    lr = LogisticRegression().fit(np.c_[dist, ang], sh.lead_to_goal.fillna(False).astype(bool).values)
    def xg(x, y, L):
        dx = L / 2 - x
        return lr.predict_proba(np.c_[np.hypot(dx, y), np.abs(np.arctan2(7.32 * dx, dx ** 2 + y ** 2 - 3.66 ** 2))])[:, 1]
    return xg


def main():
    d, matches, players = load_events()
    pp, tp = stitch_possessions(d)
    xt = np.load(OUT / "nte_xt_grid.npy")
    xg = fit_xg(pp, matches)
    F = pd.read_parquet(OUT / "nte_live_frames.parquet").sort_values(["match_id", "frame"]).reset_index(drop=True)
    P = pp[["tp", "frame_start", "frame_end", "end_type", "player_id", "match_id"]].sort_values("frame_start")
    out = []
    for mid, g in F.groupby("match_id"):
        M = MatchTrack(mid, players)
        L, W = matches.at[mid, "pitch_length"], matches.at[mid, "pitch_width"]
        g = g.sort_values("frame")
        lab = pd.merge_asof(g[["frame", "tp"]].reset_index(), P[P.match_id == mid].drop(columns="match_id"),
                            left_on="frame", right_on="frame_start", by="tp", direction="backward").set_index("index")
        ok = (lab.frame <= lab.frame_end).values & lab.frame_start.notna().values
        g = g[ok]; lab = lab[ok]
        f = g.frame.values.astype(int); cs = g.carrier_slot.values.astype(int); s = g.sign.values; n = len(f); r = np.arange(n)
        tte = lab.frame_end.values.astype(int) - f
        et = lab.end_type.values
        act = np.where(tte > H, "keep", np.where(et == "pass", "pass", np.where(et == "shot", "shot", "other")))
        X = M.X[f] * s[:, None]; Y = M.Y[f] * s[:, None]
        X1 = M.X[np.maximum(f - FPS, 0)] * s[:, None]; Y1 = M.Y[np.maximum(f - FPS, 0)] * s[:, None]
        X5 = M.X[np.maximum(f - FPS // 2, 0)] * s[:, None]; Y5 = M.Y[np.maximum(f - FPS // 2, 0)] * s[:, None]
        cx, cy = X[r, cs], Y[r, cs]
        vx1, vy1 = cx - X1[r, cs], cy - Y1[r, cs]
        vx5, vy5 = (cx - X5[r, cs]) * 2, (cy - Y5[r, cs]) * 2
        team = M.team[cs]
        present = ~np.isnan(X)
        opp = (M.team[None, :] != team[:, None]) & present
        mate = (M.team[None, :] == team[:, None]) & present & ~M.gk[None, :]
        mate[r, cs] = False
        dd = np.where(opp, np.hypot(X - cx[:, None], Y - cy[:, None]), np.inf)
        ds = np.sort(dd, axis=1)
        k1 = np.argmin(dd, axis=1)
        dd_prev = np.hypot(X5[r, k1] - (cx - vx5 / 2), Y5[r, k1] - (cy - vy5 / 2))
        close_v = (dd_prev - ds[:, 0]) * 2
        rx, ry = X - cx[:, None], Y - cy[:, None]
        cone = opp & (rx > 0) & (np.abs(ry) <= rx)  # 45 degrees either side of straight ahead
        cone_d = np.where(cone, np.hypot(rx, ry), np.inf).min(1)
        fx = np.full(n, np.nan); fy = np.full(n, np.nan)
        keep = act == "keep"
        fk = np.minimum(f + H, M.nf - 1)
        fx = M.X[fk, cs] * s; fy = M.Y[fk, cs] * s
        dgoal = np.hypot(L / 2 - cx, cy)
        df = pd.DataFrame(dict(
            match_id=mid, frame=f, tp=g.tp.values, act=act, tte=tte / FPS,
            cx=cx, cy=cy, acy=np.abs(cy), dgoal=dgoal, ang_goal=np.abs(np.arctan2(cy, L / 2 - cx)),
            vx1=vx1, vy1_out=vy1 * np.sign(cy + 1e-6), sp1=np.hypot(vx1, vy1), vx5=vx5, vy5_out=vy5 * np.sign(cy + 1e-6), sp5=np.hypot(vx5, vy5),
            acc=np.hypot(vx5, vy5) - np.hypot(vx1, vy1), t_on_ball=(f - lab.frame_start.values) / FPS,
            d1=np.minimum(ds[:, 0], 40), d2=np.minimum(ds[:, 1], 40), close_v=close_v,
            n3=(dd < 3).sum(1), n5=(dd < 5).sum(1), n10=(dd < 10).sum(1), cone_d=np.minimum(cone_d, 40),
            goal_side=(opp & (X > cx[:, None])).sum(1), mates_ahead=(mate & (X > cx[:, None])).sum(1),
            xg_here=xg(cx, cy, L), xt_here=xt_at(xt, cx, cy, L, W),
            xt_cv=xt_at(xt, np.clip(cx + vx1, -L / 2, L / 2), np.clip(cy + vy1, -W / 2, W / 2), L, W),
            pmax=g.pmax.values, ent=g.ent.values, max_mate_xt=g.max_mate_xt.values, mean_mate_xt=g.mean_mate_xt.values,
            det_c=M.DET[f, cs], det_d1=M.DET[f, k1], L=L, W=W,
            fx=np.where(keep, fx, np.nan), fy=np.where(keep, fy, np.nan)))
        df["dx"] = df.fx - df.cx; df["dy_out"] = (df.fy - df.cy) * np.sign(df.cy + 1e-6)
        df["xt_future"] = np.where(keep, xt_at(xt, np.nan_to_num(np.clip(df.fx, -L / 2, L / 2)), np.nan_to_num(np.clip(df.fy, -W / 2, W / 2)), L, W), np.nan)
        out.append(df)
        print(mid, len(df), file=sys.stderr)
    A = pd.concat(out, ignore_index=True)
    A.to_parquet(OUT / "nte_action_frames.parquet")
    print("frames", len(A)); print(A.act.value_counts(normalize=True).round(4))
    print(A[["sp1", "d1", "cone_d", "xg_here", "dx", "dy_out"]].describe().round(3).T)


if __name__ == "__main__":
    main()
