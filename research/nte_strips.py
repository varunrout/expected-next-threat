"""Frame strips: sanity-check the live overlay on 3 possessions.

Each strip: 5 frames through the possession (attack normalised, left to right) plus a timeline.
  attacker circle area = P(next receiver), fill = xT at his projected target,
  red ring = unguarded under the base reach model (and P >= 0.05), black square = carrier,
  gold star = the player the carrier actually passed to next, grey x = defenders, white dot = ball.
Timeline: ENT, UD (absolute) and ball xT every 0.2 s; vertical lines = pass releases, red = shot.
Possessions are picked automatically: (1) a goal with the highest pre-shot UD share,
(2) a shot possession with a large ENT rise, (3) a high-UD possession that came to nothing.
"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Arc
from nte_common import load_events, stitch_possessions, MatchTrack, OUT, FPS

d, matches, players = load_events()
pp, tp = stitch_possessions(d)
F = pd.read_parquet(OUT / "nte_step3_frames.parquet") if (OUT / "nte_step3_frames.parquet").exists() else pd.read_parquet(OUT / "nte_live_frames.parquet")
Fa = pd.read_parquet(OUT / "nte_live_frames.parquet")
CA = pd.read_parquet(OUT / "nte_live_cands.parquet")


def pick():
    g = Fa.groupby("tp")
    s = pd.DataFrame(dict(n=g.size(), uds_max=g.uds_base.max(), ud_max=g.ud_base.max(), ent_rng=g.ent.max() - g.ent.min()))
    s = s[s.n >= 15]
    goal_tp = set(pp[(pp.end_type == "shot") & pp.lead_to_goal.fillna(False).astype(bool)].tp)
    shot_tp = set(pp[pp.end_type == "shot"].tp) - goal_tp
    danger_tp = set(pp[pp.danger_ev].tp)
    a = s[s.index.isin(goal_tp)].sort_values("ud_max").index[-1]
    b = s[s.index.isin(shot_tp)].sort_values("ent_rng").index[-1]
    c = s[~s.index.isin(danger_tp)].sort_values("ud_max").index[-1]
    return [(a, "Goal"), (b, "Shot, no goal"), (c, "High UD, no danger")]


def pitch(ax, L, W):
    ax.add_patch(Rectangle((-L / 2, -W / 2), L, W, fill=False, lw=0.8, color="#888"))
    ax.plot([0, 0], [-W / 2, W / 2], color="#888", lw=0.8)
    for sgn in (-1, 1):
        ax.add_patch(Rectangle((sgn * L / 2 - (16.5 if sgn > 0 else 0), -20.16), 16.5, 40.32, fill=False, lw=0.8, color="#888"))
    ax.add_patch(Circle((0, 0), 9.15, fill=False, lw=0.8, color="#888"))
    ax.set_xlim(-L / 2 - 2, L / 2 + 2); ax.set_ylim(-W / 2 - 2, W / 2 + 2); ax.set_aspect("equal"); ax.axis("off")


def strip(tpi, label, ax_row, ax_tl):
    fr = Fa[Fa.tp == tpi].sort_values("frame")
    mid = int(fr.match_id.iloc[0]); M = MatchTrack(mid, players)
    L, W = matches.at[mid, "pitch_length"], matches.at[mid, "pitch_width"]
    ppt = pp[pp.tp == tpi].sort_values("frame_start")
    # actual next receiver for each carrier possession
    nxt = {}
    rows = list(ppt.itertuples())
    for i, r in enumerate(rows):
        tgt = r.player_targeted_id if pd.notna(r.player_targeted_id) else (rows[i + 1].player_id if i + 1 < len(rows) else None)
        nxt[(int(r.frame_start), int(r.frame_end))] = tgt
    pick_f = fr.frame.values[np.linspace(0, len(fr) - 1, len(ax_row)).astype(int)]
    for ax, f in zip(ax_row, pick_f):
        pitch(ax, L, W)
        r = fr[fr.frame == f].iloc[0]; s = r.sign
        c = CA[(CA.match_id == mid) & (CA.frame == f)]
        team = M.team[int(r.carrier_slot)]
        opp = (M.team != team) & ~np.isnan(M.X[f])
        ax.scatter(M.X[f, opp] * s, M.Y[f, opp] * s, marker="x", c="#555", s=22, lw=1.2, zorder=3)
        sc = ax.scatter(c.x, c.y, s=40 + 1400 * c.P, c=c.xt_tgt, cmap="viridis", vmin=0, vmax=0.1, edgecolor="none", alpha=0.85, zorder=4)
        u = c[c.ung & (c.P >= 0.05)]
        ax.scatter(u.x, u.y, s=40 + 1400 * u.P, facecolor="none", edgecolor="red", lw=1.6, zorder=5)
        cs = int(r.carrier_slot)
        ax.scatter([M.X[f, cs] * s], [M.Y[f, cs] * s], marker="s", c="k", s=30, zorder=6)
        tgt = [v for (a, b), v in nxt.items() if a <= f <= b]
        if tgt and tgt[0] in M.slot:
            j = M.slot[tgt[0]]
            ax.scatter([M.X[f, j] * s], [M.Y[f, j] * s], marker="*", c="gold", edgecolor="k", s=140, lw=0.6, zorder=7)
        ax.scatter([r.bx], [r.by], c="white", edgecolor="k", s=18, zorder=8)
        ax.set_title(f"t={(f - fr.frame.iloc[0]) / FPS:.1f}s  ENT {r.ent:.3f}  UD {r.uds_base:.0%}", fontsize=7.5)
    t = (fr.frame - fr.frame.iloc[0]) / FPS
    ax_tl.plot(t, fr.ent, label="ENT", color="#2a6f97"); ax_tl.plot(t, fr.ud_base, label="UD (abs)", color="#d62828")
    ax_tl.plot(t, fr.xt_ball, label="ball xT", color="#999", ls="--")
    for r in ppt.itertuples():
        if r.end_type == "pass":
            ax_tl.axvline((r.frame_end - fr.frame.iloc[0]) / FPS, color="#bbb", lw=0.6)
        if r.end_type == "shot":
            ax_tl.axvline((r.frame_end - fr.frame.iloc[0]) / FPS, color="red", lw=1.2)
    for f in pick_f:
        ax_tl.axvline((f - fr.frame.iloc[0]) / FPS, color="k", lw=0.4, ls=":")
    hm = matches.loc[mid]
    ax_tl.set_title(f"{label}: {hm.home_team} v {hm.away_team}, match {mid}, period {int(ppt.period.iloc[0])}, "
                    f"{int(ppt.minute_start.iloc[0])}' (team possession {tpi})", fontsize=8, loc="left")
    ax_tl.set_xlabel("seconds into possession", fontsize=7); ax_tl.tick_params(labelsize=7); ax_tl.legend(fontsize=6.5, loc="upper left")
    return sc, dict(tp=int(tpi), match_id=mid, label=label, frames=[int(x) for x in pick_f])


if __name__ == "__main__":
    picks = pick()
    meta = []
    for i, (tpi, label) in enumerate(picks):
        fig = plt.figure(figsize=(15, 4.6))
        gs = fig.add_gridspec(2, 5, height_ratios=[2.2, 1])
        axs = [fig.add_subplot(gs[0, k]) for k in range(5)]
        tl = fig.add_subplot(gs[1, :])
        sc, m = strip(tpi, label, axs, tl)
        cb = fig.colorbar(sc, ax=axs, fraction=0.012, pad=0.01); cb.set_label("xT at target", fontsize=7); cb.ax.tick_params(labelsize=6)
        fig.text(0.01, 0.01, "circle area = P(next receiver); red ring = unguarded (reach model: ball 15 m/s, defender 7 m/s after 0.7 s); "
                 "gold star = actual next receiver; black square = carrier; x = defenders", fontsize=6.5)
        out = OUT / f"nte_strip_{i + 1}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
        meta.append(m); print(out, m)
    pd.DataFrame(meta).to_csv(OUT / "nte_strips_meta.csv", index=False)
