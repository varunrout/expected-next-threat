"""Scenario Simulator S1: two follow-v-hold frame strips (illustration only, level 1 ghost).

For two detected drag events (picked automatically: the largest positive drag value among coming-short
runs, and the largest among other run types, both players detected), each strip has two rows:
  Follow (real): what happened, the dragged defender goes with the runner
  Hold (ghost):  the same frames, the dragged defender pinned where he stood at run start
Everything else is real in both rows. Attack is left to right. Circle area = P(next receiver),
fill = xT at the receiver's projected target; orange = runner (trail since run start); red x = dragged
defender (hollow red x in the hold row); grey x = other defenders; black square = carrier; white = ball.
Titles show ENT_full and ENTx (ENT_full without the runner's own pass term). Bottom panel: ENTx through
the run, real v ghost. Writes nte_out/nte_sim_strip_1.png, _2.png and nte_sim_strips_meta.csv.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nte_common import MatchTrack, OUT, FPS
from nte_sim_engine import Ctx, engine, synth_from, real_block
from nte_sim_dragvalue import ghost_block
from matplotlib.patches import Rectangle, Circle


def pitch(ax, L, W):
    ax.add_patch(Rectangle((-L / 2, -W / 2), L, W, fill=False, lw=0.8, color="#888"))
    ax.plot([0, 0], [-W / 2, W / 2], color="#888", lw=0.8)
    for sgn in (-1, 1):
        ax.add_patch(Rectangle((sgn * L / 2 - (16.5 if sgn > 0 else 0), -20.16), 16.5, 40.32, fill=False, lw=0.8, color="#888"))
    ax.add_patch(Circle((0, 0), 9.15, fill=False, lw=0.8, color="#888"))
    ax.set_aspect("equal"); ax.axis("off")

H = FPS


def pick(E):
    F = E[(E.group == "follow") & E.def_det & (E.fe - E.f0 >= 15)]
    a = F[F.subtype == "coming_short"].sort_values("dv").iloc[-1]
    b = F[F.subtype != "coming_short"].sort_values("dv").iloc[-1]
    return [a, b]


if __name__ == "__main__":
    cx_ = Ctx(); pp = cx_.pp
    E = pd.read_parquet(OUT / "nte_sim_dragvalue_events.parquet")
    meta = []
    for i, ev in enumerate(pick(E)):
        mid = int(ev.match_id); M = MatchTrack(mid, cx_.players)
        L, W = cx_.matches.at[mid, "pitch_length"], cx_.matches.at[mid, "pitch_width"]
        mod = cx_.MOD[cx_.fold_of[mid]]
        c = pp[(pp.match_id == mid) & (pp.tp == ev.tp) & (pp.frame_start <= ev.fe) & (pp.frame_end >= ev.fe)].iloc[0]
        lo = int(max(ev.f0, c.frame_start, H)); fe = int(ev.fe)
        allf = np.arange(lo, fe + 1, 2)
        n = len(allf); cs = np.full(n, int(ev.cs)); tm = M.team[cs]; sg = np.full(n, float(ev.sign))
        tob = (allf - c.frame_start) / FPS
        Sr, fr = synth_from(M, [real_block(M, f) for f in allf])
        Sg, fg = synth_from(M, [ghost_block(M, f, int(ev.f0), int(ev.ds)) for f in allf])
        rs = np.full(n, int(ev.rs))
        er = engine(cx_, Sr, fr, cs, tm, sg, tob, L, W, mod, drop_slot=rs)
        eg = engine(cx_, Sg, fg, cs, tm, sg, tob, L, W, mod, drop_slot=rs)
        show = np.unique(np.linspace(0, n - 1, 4).astype(int))
        fig = plt.figure(figsize=(14, 7.2))
        gs = fig.add_gridspec(3, len(show), height_ratios=[2, 2, 1.1])
        s = ev.sign
        for row, (lab, e, S, fx) in enumerate((("Follow (real)", er, Sr, fr), ("Hold (ghost)", eg, Sg, fg))):
            for j, k in enumerate(show):
                ax = fig.add_subplot(gs[row, j]); pitch(ax, L, W)
                f = fx[k]; fa = allf[k]
                opp = (M.team != tm[0]) & ~np.isnan(S.X[f])
                oth = opp.copy(); oth[int(ev.ds)] = False
                ax.scatter(S.X[f, oth] * s, S.Y[f, oth] * s, marker="x", c="#666", s=20, lw=1.1, zorder=3)
                ca = e["cand"][e["cand"].row == k]
                sc = ax.scatter(ca.x, ca.y, s=30 + 1200 * ca.P, c=ca.xt_tgt, cmap="viridis", vmin=0, vmax=0.08, edgecolor="none", alpha=0.85, zorder=4)
                tr = np.arange(int(ev.f0), fa + 1)
                ax.plot(M.X[tr, int(ev.rs)] * s, M.Y[tr, int(ev.rs)] * s, color="orange", lw=1.4, zorder=5)
                ax.scatter([M.X[fa, int(ev.rs)] * s], [M.Y[fa, int(ev.rs)] * s], facecolor="none", edgecolor="orange", s=80, lw=1.8, zorder=6)
                dx_, dy_ = S.X[f, int(ev.ds)] * s, S.Y[f, int(ev.ds)] * s
                if row == 0:
                    ax.plot(M.X[tr, int(ev.ds)] * s, M.Y[tr, int(ev.ds)] * s, color="red", lw=1.0, ls="--", zorder=5)
                    ax.scatter([dx_], [dy_], marker="x", c="red", s=50, lw=2, zorder=7)
                else:
                    ax.scatter([dx_], [dy_], marker="X", facecolor="none", edgecolor="red", s=70, lw=1.4, zorder=7)
                ax.scatter([M.X[fa, int(ev.cs)] * s], [M.Y[fa, int(ev.cs)] * s], marker="s", c="k", s=26, zorder=8)
                bx, by = M.BX[fa], M.BY[fa]
                if not np.isnan(bx):
                    ax.scatter([bx * s], [by * s], c="white", edgecolor="k", s=16, zorder=9)
                # zoom on the action
                cxm = np.nanmean([M.X[fa, int(ev.rs)] * s, M.X[fa, int(ev.cs)] * s])
                ax.set_xlim(max(-L / 2 - 1, cxm - 32), min(L / 2 + 1, cxm + 32)); ax.set_ylim(-W / 2 - 1, W / 2 + 1)
                ax.set_title(f"{lab}  t={(fa - ev.f0) / FPS:.1f}s\nENT {e['ent_full'][k]:.3f}  ENTx {e['ent_x'][k]:.3f}", fontsize=7.5)
        axt = fig.add_subplot(gs[2, :])
        t = (allf - ev.f0) / FPS
        axt.plot(t, er["ent_x"], color="#2a6f97", label="ENTx follow (real)")
        axt.plot(t, eg["ent_x"], color="#d62828", ls="--", label="ENTx hold (ghost)")
        axt.set_xlabel("seconds since run start", fontsize=7); axt.tick_params(labelsize=7); axt.legend(fontsize=7)
        hm = cx_.matches.loc[mid]
        axt.set_title(f"Example {i + 1}: {ev.subtype.replace('_', ' ')} run by {ev.team}, {hm.home_team} v {hm.away_team} (match {mid}). "
                      f"Drag value at the last frame = {ev.dv:+.4f} (ENTx real minus ghost; runner's own value excluded)", fontsize=8, loc="left")
        fig.colorbar(sc, ax=fig.axes[:-1], fraction=0.012, pad=0.01).set_label("xT at target", fontsize=7)
        fig.text(0.01, 0.005, "Level 1 ghost: only the dragged defender is pinned; all other players move as they really did. "
                 "Association-level illustration, not a causal claim.", fontsize=6.5)
        out = OUT / f"nte_sim_strip_{i + 1}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
        meta.append(dict(file=out.name, match_id=mid, event_id=ev.event_id, subtype=ev.subtype, team=ev.team, dv=float(ev.dv), f0=int(ev.f0), fe=fe))
        print(out)
    pd.DataFrame(meta).to_csv(OUT / "nte_sim_strips_meta.csv", index=False)
