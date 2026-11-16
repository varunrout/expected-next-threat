"""Step 2: expected next threat (ENT) and unguarded danger (UD) every 0.2 s through team possessions.

For each match, the LIVE receiver model (trained on every carrier frame, nte_step1_live.py)
from the match fold that excludes it scores every outfield teammate of the current carrier at every
second frame (0.2 s) of every team possession. Frames with no carrier (ball in flight
between player possessions) are skipped: the engine answers "if he passes now, where does
the threat go?".

ENT  = sum_j P(receiver = j) * xT(target_j)
UD   = sum_j P_j * xT_j * unguarded_j   (absolute)   and   UD_share = UD / ENT

Arrival-time model for "unguarded" (simple, Spearman-style, stated assumptions):
  target_j  = receiver position + his current velocity * t_ball (capped 2 s), clipped to pitch
  t_ball    = |ball -> target_j| / v_ball                       default v_ball = 15 m/s
  t_def(k)  = tau + max(0, |target_j - (p_k + v_k * tau)| - r) / v_def
              default tau = 0.7 s reaction, v_def = 7 m/s, r = 1.0 m control radius
  unguarded_j = min_k t_def(k) > t_ball, over all opponents incl. goalkeeper.
Velocities are 1 s displacements. Several (v_ball, v_def, tau) settings are stored for step 3.

Distance-only ENT (receiver probabilities from the step-1 distance logit) and two naive
summaries (max and mean teammate xT) are stored as stronger controls.
"""
import json, sys
import numpy as np, pandas as pd
import lightgbm as lgb
from nte_common import load_events, stitch_possessions, fit_xt, xt_at, MatchTrack, OUT, FPS
from nte_features import cand_features, FEATS_ALL
from nte_step1_receiver import PARAMS, fit_clogit, dist_X, gsoftmax
from nte_step1_live import fit_live, FEATS_LIVE

CONFIGS = {  # name: (v_ball, v_def, tau)
    "base": (15, 7, 0.7), "vb12": (12, 7, 0.7), "vb18": (18, 7, 0.7), "vd6": (15, 6, 0.7), "vd8": (15, 8, 0.7),
    "tau03": (15, 7, 0.3), "tau10": (15, 7, 1.0), "def_fav": (12, 8, 0.3), "att_fav": (18, 6, 1.0)}
R_CTRL = 1.0
STEP = 2  # frames (0.2 s)


def main():
    d, matches, players = load_events()
    pp, tp = stitch_possessions(d)
    xt = fit_xt(pp, matches)
    np.save(OUT / "nte_xt_grid.npy", xt)
    # LIVE receiver model (nte_step1_live.py): one model per match fold, each match scored by the
    # model that never saw it. Distance-only logit trained on the same live frames.
    C = pd.read_parquet(OUT / "nte_livecands.parquet")
    folds = json.loads((OUT / "nte_live_folds.json").read_text())["folds"]
    fold_of = {m_: i for i, fm in enumerate(folds) for m_ in fm}
    fold_models = {}
    frames_out, cands_out = [], []
    for mid in sorted(tp.match_id.unique()):
        k = fold_of[mid]
        if k not in fold_models:
            tr = C[~C.match_id.isin(folds[k])]
            mdl, T = fit_live(tr, np.setdiff1d(np.sort(C.match_id.unique()), folds[k]))
            bd = fit_clogit(dist_X(tr), pd.factorize(tr.frame_uid)[0], tr.y.values)
            fold_models[k] = (mdl, T, bd)
        m, T, bd = fold_models[k]
        M = MatchTrack(mid, players)
        L, W = matches.at[mid, "pitch_length"], matches.at[mid, "pitch_width"]
        ppm = pp[pp.match_id == mid]
        # carrier per frame: player possession covering frame (within its team possession)
        fr_l, pl_l, tp_l, tm_l, sd_l, tb_l = [], [], [], [], [], []
        for r in ppm.itertuples():
            if r.player_id not in M.slot:
                continue
            fs = np.arange(int(r.frame_start), int(r.frame_end) + 1)
            fs = fs[(fs % STEP == 0) & (fs >= FPS) & (fs < M.nf)]
            fr_l.append(fs); pl_l.append(np.full(len(fs), M.slot[r.player_id])); tp_l.append(np.full(len(fs), r.tp))
            tb_l.append((fs - int(r.frame_start)) / FPS)
            tm_l.append(np.full(len(fs), r.team_id)); sd_l.append(np.full(len(fs), 1.0 if r.attacking_side == "left_to_right" else -1.0))
        f = np.concatenate(fr_l); p = np.concatenate(pl_l); tpi = np.concatenate(tp_l); tm = np.concatenate(tm_l); sg = np.concatenate(sd_l); tob = np.concatenate(tb_l)
        f, u = np.unique(f, return_index=True)  # one carrier per frame
        p, tpi, tm, sg, tob = p[u], tpi[u], tm[u], sg[u], tob[u]
        Cf = cand_features(M, f, p, tm, sg, L, W)
        g = Cf.row.values
        Cf["t_on_ball"] = tob[g]
        Pf = gsoftmax(T * m.predict(Cf[FEATS_LIVE], raw_score=True), g)
        Pd = gsoftmax(dist_X(Cf) @ bd, g)
        fj = f[g]; sj = sg[g]; slot = Cf.slot.values
        # receiver target point: constant velocity over ball travel time
        X = M.X[fj, slot] * sj; Y = M.Y[fj, slot] * sj
        VX = (X - M.X[np.maximum(fj - FPS, 0), slot] * sj); VY = (Y - M.Y[np.maximum(fj - FPS, 0), slot] * sj)
        VX = np.nan_to_num(VX); VY = np.nan_to_num(VY)
        BX = M.BX[fj] * sj; BY = M.BY[fj] * sj
        BX = np.where(np.isnan(BX), M.X[fj, p[g]] * sj, BX); BY = np.where(np.isnan(BY), M.Y[fj, p[g]] * sj, BY)
        # defenders (all opponents incl GK) at frame: arrays (n_cand_rows, K)
        Kmask = (M.team[None, :] != tm[g][:, None])
        DXp = M.X[fj] * sj[:, None]; DYp = M.Y[fj] * sj[:, None]
        DVX = np.nan_to_num(DXp - M.X[np.maximum(fj - FPS, 0)] * sj[:, None]); DVY = np.nan_to_num(DYp - M.Y[np.maximum(fj - FPS, 0)] * sj[:, None])
        Kmask &= ~np.isnan(DXp)
        cols = {}
        xt_now = xt_at(xt, X, Y, L, W)
        for name, (vb, vd, tau) in CONFIGS.items():
            tb0 = np.hypot(X - BX, Y - BY) / vb
            tb = tb0.copy()
            for _ in range(2):  # fixed point: ball time to the projected target
                tx = np.clip(X + VX * np.minimum(tb, 2), -L / 2, L / 2); ty = np.clip(Y + VY * np.minimum(tb, 2), -W / 2, W / 2)
                tb = np.hypot(tx - BX, ty - BY) / vb
            ex = DXp + DVX * tau; ey = DYp + DVY * tau
            td = tau + np.maximum(0, np.hypot(tx[:, None] - ex, ty[:, None] - ey) - R_CTRL) / vd
            td = np.where(Kmask, td, np.inf).min(1)
            cols["ung_" + name] = td > tb
            if name == "base":
                cols["xt_tgt"] = xt_at(xt, tx, ty, L, W)
                cols["tb"] = tb; cols["td_min"] = td
        xtt = cols["xt_tgt"]
        cand = pd.DataFrame(dict(match_id=mid, frame=fj.astype(np.int32), tp=tpi[g], slot=slot.astype(np.int16), P=Pf.astype(np.float32),
                                 Pd=Pd.astype(np.float32), xt_now=xt_now.astype(np.float32), xt_tgt=xtt.astype(np.float32),
                                 det=Cf.det_j.values, ung=cols["ung_base"], tb=cols["tb"].astype(np.float32),
                                 td=np.minimum(cols["td_min"], 9).astype(np.float32), x=X.astype(np.float32), y=Y.astype(np.float32)))
        cands_out.append(cand)
        agg = pd.DataFrame(dict(row=g, ent=Pf * xtt, ent_dist=Pd * xtt, xt_tgt=xtt, det=Cf.det_j.values * Pf, ent_now=Pf * xt_now,
                                **{"ud_" + k: Pf * xtt * cols["ung_" + k] for k in CONFIGS},
                                n_ung=cols["ung_base"].astype(int), pmax=Pf))
        F = agg.groupby("row").agg(ent=("ent", "sum"), ent_dist=("ent_dist", "sum"), ent_now=("ent_now", "sum"),
                                   max_mate_xt=("xt_tgt", "max"), mean_mate_xt=("xt_tgt", "mean"), det_w=("det", "sum"),
                                   n_ung=("n_ung", "sum"), pmax=("pmax", "max"),
                                   **{"ud_" + k: ("ud_" + k, "sum") for k in CONFIGS})
        F["frame"] = f[F.index]; F["tp"] = tpi[F.index]; F["carrier_slot"] = p[F.index]; F["sign"] = sg[F.index]
        F["match_id"] = mid
        bx = M.BX[F.frame.values] * F.sign.values; by = M.BY[F.frame.values] * F.sign.values
        cx = M.X[F.frame.values, F.carrier_slot.values] * F.sign.values; cy = M.Y[F.frame.values, F.carrier_slot.values] * F.sign.values
        F["bx"] = np.where(np.isnan(bx), cx, bx); F["by"] = np.where(np.isnan(by), cy, by)
        F["ball_det"] = M.BDET[F.frame.values]
        # detection within 15 m of ball (all 22)
        Xa = M.X[F.frame.values] * F.sign.values[:, None]; Ya = M.Y[F.frame.values] * F.sign.values[:, None]
        near = np.hypot(Xa - F.bx.values[:, None], Ya - F.by.values[:, None]) < 15
        F["det_near"] = (M.DET[F.frame.values] & near).sum(1) / np.maximum(near.sum(1), 1)
        F["xt_ball"] = xt_at(xt, F.bx.values, F.by.values, L, W)
        F["L"], F["W"] = L, W
        frames_out.append(F.reset_index(drop=True))
        print(mid, len(F), len(cand), file=sys.stderr)
    F = pd.concat(frames_out, ignore_index=True)
    for k in CONFIGS:
        F["uds_" + k] = F["ud_" + k] / F.ent.clip(lower=1e-6)
    F.to_parquet(OUT / "nte_live_frames.parquet")
    pd.concat(cands_out, ignore_index=True).to_parquet(OUT / "nte_live_cands.parquet")
    print("frames", len(F), "possessions", F.tp.nunique())
    print(F[["ent", "ent_dist", "ud_base", "uds_base", "xt_ball", "max_mate_xt", "det_w", "det_near"]].describe().round(4).T)


if __name__ == "__main__":
    main()
