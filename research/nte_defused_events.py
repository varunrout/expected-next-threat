"""Defused danger kill test (idea A). Associations only, no player or team rankings.

Question: when the engine's ENT_full falls sharply while the same carrier keeps the ball, how much of
the fall is attributable to defenders moving, and does a "defusal" behave like real lost danger?

Events: same player possession, t0 in the top quartile of ENT_full, t1 = t0 + 1 s with the carrier
still on the ball, ENT_full(t1) <= 0.67 x ENT_full(t0). Events within a player possession at least
2 s apart. Sensitivity: <= 0.5 x. (Proposal said >50%; that leaves too few on-ball events, see report.)
Placebo: random high-ENT pairs (same rules) without a drop (ratio 0.9 to 1.1).

Counterfactual attribution. The engine is re-run on synthetic frames in which attackers (incl. ball)
take their state from one time and defenders from another, with the full 1 s history the features use:
  E00  attackers t0, defenders t0, clock t0      (real t0)
  E00c attackers t0, defenders t0, clock t1      (time-on-ball effect only)
  Ea   attackers t1, defenders t0, clock t1      (only attackers moved)
  Ed   attackers t0, defenders t1, clock t1      (only defenders moved)
  E11  attackers t1, defenders t1, clock t1      (real t1)
  clock part = E00c - E00
  defender part (Shapley) = 0.5 [(E11 - Ea) + (Ed - E00c)];  attacker part = 0.5 [(E11 - Ed) + (Ea - E00c)]
  interaction = E11 - Ea - Ed + E00c
Each match is scored with the fold model that never saw it.

Pre-registered kill rules (any one kills):
  K1 fewer than 200 events
  K2 flicker: more than 50% of events rebound to >= 0.9 x ENT(t0) within 2 s after t1
  K3 ill-posed: median |interaction| / |drop| > 0.35
  K4 defenders do not matter: defender share of the drop < 25%, or not above placebo (match bootstrap CI)
  K5 not real: danger after t1 (any5 at t1) not lower than ENT(t0)-matched non-drop pairs (CI includes 0)
"""
import json, pickle, sys
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, MatchTrack, xt_at, OUT, FPS
from nte_features import cand_features
from nte_step1_live import FEATS_LIVE
from nte_step1_receiver import gsoftmax
from nte_action_build import fit_xg
from nte_defused_models import FA, FC, softmax

H = FPS
d, matches, players = load_events()
pp, tp = stitch_possessions(d)
xt = np.load(OUT / "nte_xt_grid.npy")
xg = fit_xg(pp, matches)
MOD = pickle.load(open(OUT / "nte_defused_models.pkl", "rb"))
fold_of = {m: k for k, v in MOD.items() for m in v["matches"]}
rng = np.random.default_rng(11)

# ---------------- events ----------------
S = pd.read_parquet(OUT / "nte_action_scored.parquet", columns=["match_id", "frame", "tp", "tte", "ent_full", "t_on_ball"])
LF = pd.read_parquet(OUT / "nte_live_frames.parquet", columns=["match_id", "frame", "carrier_slot", "sign"])
S = S.merge(LF, on=["match_id", "frame"], how="left")
S["fe"] = S.frame + np.round(S.tte * FPS).astype(int)
q75 = float(S.ent_full.quantile(0.75))
key = ["match_id", "tp", "fe", "carrier_slot"]


def pairs(dt):
    S1 = S[key + ["frame", "ent_full", "t_on_ball"]].copy(); S1["frame"] -= dt
    return S.merge(S1, on=key + ["frame"], suffixes=("", "_1"))


Pm = pairs(H)
Pm["ratio"] = Pm.ent_full_1 / Pm.ent_full
hi = Pm[Pm.ent_full >= q75].copy()


def dedupe(E):
    E = E.sort_values(["match_id", "frame"]); keep = []; last = {}
    for i, r in zip(E.index, E[["match_id", "tp", "fe", "frame"]].itertuples(index=False)):
        k = (r.match_id, r.tp, r.fe)
        if k not in last or r.frame - last[k] >= 2 * FPS:
            keep.append(i); last[k] = r.frame
    return E.loc[keep]


EV = dedupe(hi[hi.ratio <= 0.67]).assign(kind="drop")
PL = hi[(hi.ratio >= 0.9) & (hi.ratio <= 1.1)]
PL = dedupe(PL.sample(min(len(PL), 6000), random_state=1)).sample(n=min(2000, len(PL)), random_state=2).assign(kind="placebo")
rep = dict(q75_ent_full=round(q75, 5), n_high_pairs=int(len(hi)), n_pairs_ratio_le_067=int((hi.ratio <= 0.67).sum()),
           n_pairs_ratio_le_05=int((hi.ratio <= 0.5).sum()), n_events=int(len(EV)), n_events_le_05=int((EV.ratio <= 0.5).sum()),
           n_placebo=int(len(PL)), events_per_match=EV.groupby("match_id").size().describe().round(1).to_dict(),
           share_of_high_pairs_dropping=round(float((hi.ratio <= 0.67).mean()), 4),
           share_of_high_pairs_rising_15x=round(float((hi.ratio >= 1.5).mean()), 4))
print(json.dumps(rep), file=sys.stderr)
J = pd.concat([EV, PL], ignore_index=True)


# ---------------- synthetic track and engine ----------------
class Synth:
    pass


def build_synth(M, rows, att_team):
    """rows: list of (ta, td, att_team_id). One 11-frame block per row; current frame at block end."""
    n = len(rows); K = len(M.pids); nf = n * (H + 1)
    S_ = Synth(); S_.pids = M.pids; S_.team = M.team; S_.gk = M.gk; S_.nf = nf
    S_.X = np.full((nf, K), np.nan, np.float32); S_.Y = S_.X.copy(); S_.DET = np.zeros((nf, K), bool)
    S_.BX = np.full(nf, np.nan, np.float32); S_.BY = S_.BX.copy(); S_.BDET = np.zeros(nf, bool)
    off = np.arange(-H, 1)
    for b, (ta, td, tm) in enumerate(rows):
        idx = b * (H + 1) + np.arange(H + 1)
        fa = ta + off; fd = td + off
        att = M.team == tm
        S_.X[idx[:, None], np.where(att)[0][None, :]] = M.X[fa][:, att]
        S_.Y[idx[:, None], np.where(att)[0][None, :]] = M.Y[fa][:, att]
        S_.DET[idx[:, None], np.where(att)[0][None, :]] = M.DET[fa][:, att]
        S_.X[idx[:, None], np.where(~att)[0][None, :]] = M.X[fd][:, ~att]
        S_.Y[idx[:, None], np.where(~att)[0][None, :]] = M.Y[fd][:, ~att]
        S_.DET[idx[:, None], np.where(~att)[0][None, :]] = M.DET[fd][:, ~att]
        S_.BX[idx] = M.BX[fa]; S_.BY[idx] = M.BY[fa]; S_.BDET[idx] = M.BDET[fa]
    return S_, np.arange(n) * (H + 1) + H


def engine(M, f, cs, tm, sg, tob, L, W, mod):
    """Re-implementation of steps 5, 11, 12 for arbitrary frames. Returns ENT_full and parts."""
    n = len(f); r = np.arange(n)
    Cf = cand_features(M, f, cs, tm, sg, L, W); g = Cf.row.values
    Cf["t_on_ball"] = tob[g]
    Pf = gsoftmax(mod["Tr"] * mod["rec"].predict(Cf[FEATS_LIVE], raw_score=True), g)
    fj = f[g]; sj = sg[g]; slot = Cf.slot.values
    X = M.X[fj, slot] * sj; Y = M.Y[fj, slot] * sj
    VX = np.nan_to_num(X - M.X[np.maximum(fj - FPS, 0), slot] * sj); VY = np.nan_to_num(Y - M.Y[np.maximum(fj - FPS, 0), slot] * sj)
    BX = M.BX[fj] * sj; BY = M.BY[fj] * sj
    BX = np.where(np.isnan(BX), M.X[fj, cs[g]] * sj, BX); BY = np.where(np.isnan(BY), M.Y[fj, cs[g]] * sj, BY)
    tb = np.hypot(X - BX, Y - BY) / 15
    for _ in range(2):
        tx = np.clip(X + VX * np.minimum(tb, 2), -L / 2, L / 2); ty = np.clip(Y + VY * np.minimum(tb, 2), -W / 2, W / 2)
        tb = np.hypot(tx - BX, ty - BY) / 15
    xtt = xt_at(xt, tx, ty, L, W)
    agg = pd.DataFrame(dict(row=g, e=Pf * xtt, x=xtt, p=Pf)).groupby("row").agg(ent=("e", "sum"), mx=("x", "max"), mn=("x", "mean"), pmax=("p", "max"))
    agg = agg.reindex(r)
    # action features (nte_action_build)
    s = sg
    Xa = M.X[f] * s[:, None]; Ya = M.Y[f] * s[:, None]
    X1 = M.X[np.maximum(f - FPS, 0)] * s[:, None]; Y1 = M.Y[np.maximum(f - FPS, 0)] * s[:, None]
    X5 = M.X[np.maximum(f - FPS // 2, 0)] * s[:, None]; Y5 = M.Y[np.maximum(f - FPS // 2, 0)] * s[:, None]
    cx, cy = Xa[r, cs], Ya[r, cs]
    vx1, vy1 = cx - X1[r, cs], cy - Y1[r, cs]
    vx5, vy5 = (cx - X5[r, cs]) * 2, (cy - Y5[r, cs]) * 2
    present = ~np.isnan(Xa)
    opp = (M.team[None, :] != tm[:, None]) & present
    mate = (M.team[None, :] == tm[:, None]) & present & ~M.gk[None, :]
    mate[r, cs] = False
    dd = np.where(opp, np.hypot(Xa - cx[:, None], Ya - cy[:, None]), np.inf)
    ds = np.sort(dd, axis=1); k1 = np.argmin(dd, axis=1)
    dd_prev = np.hypot(X5[r, k1] - (cx - vx5 / 2), Y5[r, k1] - (cy - vy5 / 2))
    rx, ry = Xa - cx[:, None], Ya - cy[:, None]
    cone = opp & (rx > 0) & (np.abs(ry) <= rx)
    F = pd.DataFrame(dict(cx=cx, cy=cy, acy=np.abs(cy), dgoal=np.hypot(L / 2 - cx, cy), ang_goal=np.abs(np.arctan2(cy, L / 2 - cx)),
                          vx1=vx1, vy1_out=vy1 * np.sign(cy + 1e-6), sp1=np.hypot(vx1, vy1), vx5=vx5, vy5_out=vy5 * np.sign(cy + 1e-6),
                          sp5=np.hypot(vx5, vy5), acc=np.hypot(vx5, vy5) - np.hypot(vx1, vy1), t_on_ball=tob,
                          d1=np.minimum(ds[:, 0], 40), d2=np.minimum(ds[:, 1], 40), close_v=(dd_prev - ds[:, 0]) * 2,
                          n3=(dd < 3).sum(1), n5=(dd < 5).sum(1), n10=(dd < 10).sum(1),
                          cone_d=np.minimum(np.where(cone, np.hypot(rx, ry), np.inf).min(1), 40),
                          goal_side=(opp & (Xa > cx[:, None])).sum(1), mates_ahead=(mate & (Xa > cx[:, None])).sum(1),
                          xg_here=xg(np.nan_to_num(cx), np.nan_to_num(cy), L), xt_here=xt_at(xt, np.nan_to_num(cx), np.nan_to_num(cy), L, W),
                          pmax=agg.pmax.values, ent=agg.ent.fillna(0).values, max_mate_xt=agg.mx.values, mean_mate_xt=agg.mn.values))
    PA = softmax(mod["Ta"] * mod["act"].predict(F[FA], raw_score=True))
    (mx_, sx_), (my_, sy_) = mod["carry"]["dx"], mod["carry"]["dy_out"]
    mdx = mx_.predict(F[FC]); sdx = np.maximum(1.2533 * sx_.predict(F[FC]), 0.2)
    mdy = my_.predict(F[FC]); sdy = np.maximum(1.2533 * sy_.predict(F[FC]), 0.2)
    nodes, wts = np.polynomial.hermite_e.hermegauss(5); wts = wts / wts.sum()
    sgn = np.sign(cy + 1e-6); Vc = np.zeros(n)
    for a, wa in zip(nodes, wts):
        for b, wb in zip(nodes, wts):
            ex = np.clip(cx + mdx + a * sdx, -L / 2, L / 2); ey = np.clip(cy + (mdy + b * sdy) * sgn, -W / 2, W / 2)
            Vc += wa * wb * xt_at(xt, np.nan_to_num(ex), np.nan_to_num(ey), L, W)
    ent_full = PA[:, 0] * Vc + PA[:, 1] * F.ent.values + PA[:, 2] * F.xg_here.values
    return dict(ent_full=ent_full, carry=PA[:, 0] * Vc, pas=PA[:, 1] * F.ent.values, shot=PA[:, 2] * F.xg_here.values,
                p_keep=PA[:, 0], p_pass=PA[:, 1], p_shot=PA[:, 2], d1=F.d1.values, pmax=F.pmax.values)


SCEN = {"E00": (0, 0, 0), "E00c": (0, 0, 1), "Ea": (1, 0, 1), "Ed": (0, 1, 1), "E11": (1, 1, 1)}  # (att from t1?, def from t1?, clock t1?)
out = []
for dt_label, dt in (("1s", H), ("0.6s", 6)):
    for mid, g in J.groupby("match_id"):
        M = MatchTrack(mid, players); L, W = matches.at[mid, "pitch_length"], matches.at[mid, "pitch_width"]
        mod = MOD[fold_of[mid]]
        g = g[(g.frame - H >= 0) & (g.frame + dt < M.nf)]
        cs = g.carrier_slot.values.astype(int); tm = M.team[cs]; sg = g.sign.values
        t0 = g.frame.values.astype(int); t1 = t0 + dt
        tob0 = g.t_on_ball.values; tob1 = tob0 + dt / FPS
        res = dict(match_id=mid, frame=t0, kind=g.kind.values, dt=dt_label, ent0=g.ent_full.values, ent1=g.ent_full_1.values, tp=g.tp.values)
        for name, (sa, sd, sc) in SCEN.items():
            rows = [(int(a1 if sa else a0), int(a1 if sd else a0), t) for a0, a1, t in zip(t0, t1, tm)]
            Sy, f = build_synth(M, rows, tm)
            e = engine(Sy, f, cs, tm, sg, tob1 if sc else tob0, L, W, mod)
            res[name] = e["ent_full"]
            if name in ("E00", "E11"):
                for p in ("carry", "pas", "shot", "p_keep", "p_pass", "d1", "pmax"):
                    res[f"{name}_{p}"] = e[p]
        out.append(pd.DataFrame(res))
        print(dt_label, mid, len(g), file=sys.stderr, flush=True)
R = pd.concat(out, ignore_index=True)
R["drop"] = R.E11 - R.E00
R["clock"] = R.E00c - R.E00
R["def_part"] = 0.5 * ((R.E11 - R.Ea) + (R.Ed - R.E00c))
R["att_part"] = 0.5 * ((R.E11 - R.Ed) + (R.Ea - R.E00c))
R["inter"] = R.E11 - R.Ea - R.Ed + R.E00c
R.to_parquet(OUT / "nte_defused_attrib.parquet")
print("saved attrib", len(R), file=sys.stderr)
