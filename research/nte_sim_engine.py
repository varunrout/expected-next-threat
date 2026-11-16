"""Scenario Simulator: ENT_full scorer for arbitrary (synthetic) frames.

Same engine as nte_defused_events.engine (steps 5, 11, 12 of the NTE run order), with each match
scored by the fold models that never saw it (nte_defused_models.pkl). Adds the per-candidate pass
terms so a single teammate's contribution can be removed (drag value excludes the runner).
The engine only reads the current frame f, f - 0.5 s and f - 1 s, so a synthetic track needs those
three frames per evaluation (we fill the full 11-frame block by linear interpolation).
"""
import pickle
import numpy as np, pandas as pd
from nte_common import load_events, stitch_possessions, xt_at, OUT, FPS
from nte_features import cand_features
from nte_step1_live import FEATS_LIVE
from nte_step1_receiver import gsoftmax
from nte_action_build import fit_xg
from nte_defused_models import FA, FC, softmax

H = FPS


class Ctx:
    def __init__(self):
        self.d, self.matches, self.players = load_events()
        self.pp, self.tp = stitch_possessions(self.d)
        self.xt = np.load(OUT / "nte_xt_grid.npy")
        self.xg = fit_xg(self.pp, self.matches)
        self.MOD = pickle.load(open(OUT / "nte_defused_models.pkl", "rb"))
        self.fold_of = {m: k for k, v in self.MOD.items() for m in v["matches"]}


class Synth:
    pass


def synth_from(M, blocks):
    """blocks: list of dicts with arrays X[11, K], Y[11, K], DET[11, K], BX[11], BY[11]. Returns track and current frames."""
    n = len(blocks); K = len(M.pids); nf = n * (H + 1)
    S = Synth(); S.pids = M.pids; S.team = M.team; S.gk = M.gk; S.nf = nf; S.slot = M.slot
    S.X = np.concatenate([b["X"] for b in blocks]).astype(np.float32)
    S.Y = np.concatenate([b["Y"] for b in blocks]).astype(np.float32)
    S.DET = np.concatenate([b["DET"] for b in blocks])
    S.BX = np.concatenate([b["BX"] for b in blocks]).astype(np.float32)
    S.BY = np.concatenate([b["BY"] for b in blocks]).astype(np.float32)
    S.BDET = np.ones(nf, bool)
    return S, np.arange(n) * (H + 1) + H


def real_block(M, f):
    """Real 11-frame history ending at frame f."""
    fs = np.arange(f - H, f + 1)
    return dict(X=M.X[fs].copy(), Y=M.Y[fs].copy(), DET=M.DET[fs].copy(), BX=M.BX[fs].copy(), BY=M.BY[fs].copy())


def engine(cx_, M, f, cs, tm, sg, tob, L, W, mod, drop_slot=None):
    """Returns dict of arrays (ENT_full and parts). drop_slot: per-row slot whose pass term is removed (or -1)."""
    xt, xg = cx_.xt, cx_.xg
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
    drop_term = np.zeros(n)
    if drop_slot is not None:
        hit = slot == np.asarray(drop_slot)[g]
        np.add.at(drop_term, g[hit], (Pf * xtt)[hit])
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
                p_keep=PA[:, 0], p_pass=PA[:, 1], ent_pass_only=F.ent.values, runner_term=PA[:, 1] * drop_term,
                ent_x=ent_full - PA[:, 1] * drop_term, xt_ball=F.xt_here.values,
                cand=pd.DataFrame(dict(row=g, slot=slot, P=Pf, xt_tgt=xtt, x=X, y=Y)))
