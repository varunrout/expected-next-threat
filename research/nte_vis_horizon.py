"""Novel element C kill test: Danger visibility horizon.

Question: used as a live alert, how early before a shot or box entry does the engine flag the danger,
at a fixed false-alarm rate, compared with ball location and naive tracking?

Units: open-play team possessions (no set-piece start) with at least 3 s of carrier frames (15 frames at
0.2 s) before the danger moment (danger possessions) or in total (non-danger possessions).
Danger moment T: the first of (ball enters the opponent box, from the 10 fps ball track) or (a shot).
Alert: a carrier frame before T (all frames for non-danger possessions) where the score >= theta.
theta is set per score so that a fixed share of non-danger possessions alert (false-alarm rate, FA).
Horizon = T minus the first alert time; a miss (no alert before T) counts 0 in the mean warning.
Scores (all out-of-match, 5 folds grouped by match; logistic on frame-level danger within 5 s):
  BALL  ball xT (xt_here, carrier position)
  N     logistic(ball xT, max teammate xT, mean teammate xT)                (naive tracking)
  E     logistic(ball xT, max teammate xT, mean teammate xT, ENT_full)      (engine)
  ENT   ENT_full raw
Pre-registered kill rules (any one kills):
  K1 fewer than 300 danger possessions
  K2 at FA 10%, mean warning E - N <= +0.3 s, or the 95% match-bootstrap CI includes 0
  K3 the K2 sign or CI fails at FA 5% or FA 20%
  K4 at FA 10%, E warns >= 2 s ahead in fewer than 25% of danger possessions
All results are associations. Writes nte_out/nte_vis_horizon.json and nte_out/nte_vis_poss.parquet.
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from nte_common import load_events, stitch_possessions, OUT, FPS, D

rng = np.random.default_rng(21)
MINF = 15
FAS = (0.05, 0.10, 0.20)


def danger_times(pp, tp, matches):
    shots = pp[pp.end_type == "shot"].groupby("tp").frame_end.min()
    T = {}
    for mid, g in tp.groupby("match_id"):
        fr = pd.read_parquet(D / "frames" / f"match_id={mid}", columns=["frame", "ball_x", "ball_y"]).set_index("frame")
        nf = int(fr.index.max()) + 1
        bx = np.full(nf, np.nan); by = np.full(nf, np.nan)
        bx[fr.index.values] = fr.ball_x.values; by[fr.index.values] = fr.ball_y.values
        L = matches.at[mid, "pitch_length"]
        for tpi, r in g.iterrows():
            s = 1 if r.side == "left_to_right" else -1
            f = np.arange(int(r.f0), min(int(r.f1), nf - 1) + 1)
            x, y = bx[f] * s, by[f] * s
            inb = (x > L / 2 - 16.5) & (np.abs(y) < 20.16)
            tb = f[inb].min() if inb.any() else np.inf
            ts = shots.get(tpi, np.inf)
            T[tpi] = min(tb, ts)
    return pd.Series(T)


def oof_logit(S, cols, y):
    p = np.zeros(len(S)); ms = np.sort(S.match_id.unique())
    for fm in np.array_split(np.random.default_rng(0).permutation(ms), 5):
        te = S.match_id.isin(fm).values
        X = S[cols].values; mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-12
        m = LogisticRegression(max_iter=3000).fit((X[~te] - mu) / sd, y[~te])
        p[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
    return p


if __name__ == "__main__":
    d, matches, players = load_events()
    pp, tp = stitch_possessions(d)
    tp = tp[~tp.setpiece]
    T = danger_times(pp, tp, matches)
    S = pd.read_parquet(OUT / "nte_action_scored.parquet", columns=["match_id", "frame", "tp", "ent_full", "xt_here", "max_mate_xt", "mean_mate_xt"])
    S = S[S.tp.isin(tp.index)].copy()
    S["T"] = S.tp.map(T)
    S = S[S.frame < S["T"]]  # only what is visible before the danger moment
    S["y5"] = ((S["T"] - S.frame) <= 5 * FPS).astype(int)
    S["BALL"] = S.xt_here; S["ENT"] = S.ent_full
    S["N"] = oof_logit(S, ["xt_here", "max_mate_xt", "mean_mate_xt"], S.y5.values)
    S["E"] = oof_logit(S, ["xt_here", "max_mate_xt", "mean_mate_xt", "ent_full"], S.y5.values)
    n = S.groupby("tp").size()
    keep = n[n >= MINF].index
    S = S[S.tp.isin(keep)].sort_values(["tp", "frame"])
    P = S.groupby("tp").agg(match_id=("match_id", "first"), T=("T", "first"), n=("frame", "size"), f_first=("frame", "min"))
    P["danger"] = np.isfinite(P["T"])
    P = P.join(tp[["phase"]])
    SC = ["BALL", "N", "E", "ENT"]
    # threshold grid per score; horizon matrix [poss, grid]
    grids = {s: np.unique(np.quantile(S[s].values, np.linspace(0.5, 0.9995, 400))) for s in SC}
    H = {}; MX = {}
    idx = {t: i for i, t in enumerate(P.index)}
    for s in SC:
        G = grids[s]; h = np.zeros((len(P), len(G))); mx = np.zeros(len(P))
        for tpi, g in S.groupby("tp", sort=False):
            i = idx[tpi]; v = np.maximum.accumulate(g[s].values); fr = g.frame.values
            mx[i] = v[-1]
            k = np.searchsorted(v, G, side="left")  # first frame index with running max >= theta
            ok = k < len(v)
            if np.isfinite(P["T"].iat[i]):
                h[i, ok] = (P["T"].iat[i] - fr[k[ok]]) / FPS
        H[s] = h; MX[s] = mx
    dang = P.danger.values; mid = P.match_id.values
    mids = np.unique(mid); gi = {m: np.where(mid == m)[0] for m in mids}

    def metrics(ix, s, fa):
        nd = ix[~dang[ix]]; dd = ix[dang[ix]]
        th = np.quantile(MX[s][nd], 1 - fa)
        j = min(np.searchsorted(grids[s], th), len(grids[s]) - 1)
        h = H[s][dd, j]
        return dict(hit=float((h > 0).mean()), warn=float(h.mean()), med_hit=float(np.median(h[h > 0])) if (h > 0).any() else 0.0,
                    ge2=float((h >= 2).mean()), fa_real=float((MX[s][nd] >= grids[s][j]).mean()))

    allix = np.arange(len(P))
    B = [np.concatenate([gi[m] for m in rng.choice(mids, len(mids))]) for _ in range(1000)]
    rep = dict(n_danger=int(dang.sum()), n_nondanger=int((~dang).sum()), n_frames=int(len(S)),
               base_frame_rate_y5=round(float(S.y5.mean()), 3))
    for fa in FAS:
        o = {}
        for s in SC:
            m = metrics(allix, s, fa); o[s] = {k: round(v, 3) for k, v in m.items()}
        for a, b in (("E", "N"), ("E", "BALL"), ("N", "BALL"), ("ENT", "BALL")):
            diffs = np.array([metrics(ix, a, fa)["warn"] - metrics(ix, b, fa)["warn"] for ix in B])
            hits = np.array([metrics(ix, a, fa)["hit"] - metrics(ix, b, fa)["hit"] for ix in B])
            o[f"warn_{a}_minus_{b}"] = [round(o[a]["warn"] - o[b]["warn"], 3), round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)]
            o[f"hit_{a}_minus_{b}"] = [round(o[a]["hit"] - o[b]["hit"], 3), round(float(np.percentile(hits, 2.5)), 3), round(float(np.percentile(hits, 97.5)), 3)]
        rep[f"FA_{int(fa * 100)}"] = o
        print(fa, json.dumps(o), file=sys.stderr, flush=True)
    # by phase and observation length (descriptive, E at FA 10%)
    th = np.quantile(MX["E"][~dang], 0.9); j = min(np.searchsorted(grids["E"], th), len(grids["E"]) - 1)
    P["h_E"] = np.where(dang, H["E"][:, j], np.nan)
    thn = np.quantile(MX["N"][~dang], 0.9); jn = min(np.searchsorted(grids["N"], thn), len(grids["N"]) - 1)
    P["h_N"] = np.where(dang, H["N"][:, jn], np.nan)
    D_ = P[P.danger]
    rep["by_phase_FA10"] = D_.groupby("phase").agg(n=("h_E", "size"), warn_E=("h_E", "mean"), warn_N=("h_N", "mean")).round(2).to_dict("index")
    obs = pd.cut(D_.n / 5, [3, 5, 10, 20, 1e9])
    rep["by_observed_seconds_FA10"] = {str(k): dict(n=int(len(g)), warn_E=round(float(g.h_E.mean()), 2), warn_N=round(float(g.h_N.mean()), 2))
                                       for k, g in D_.groupby(obs)}
    w = rep["FA_10"]["warn_E_minus_N"]
    rep["kill"] = dict(K1=bool(rep["n_danger"] < 300), K2=bool(w[0] <= 0.3 or w[1] <= 0),
                       K3=bool(any(rep[f"FA_{k}"]["warn_E_minus_N"][1] <= 0 for k in (5, 20))),
                       K4=bool(rep["FA_10"]["E"]["ge2"] < 0.25))
    rep["kill"]["any"] = any(rep["kill"].values())
    P.to_parquet(OUT / "nte_vis_poss.parquet")
    (OUT / "nte_vis_horizon.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
