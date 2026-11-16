"""Scenario Simulator S1, step 4: danger fidelity.

From real carrier frames t (same carrier on the ball until t + 1 s), the frame at t + 1 s is rebuilt with
the REAL attackers and ball, and defenders from:
  REAL    the real defenders
  SIM     the defender response model (leave-one-match-out predictions, step 3) at t + 0.5 s and t + 1 s,
          linear in between; goalkeeper and any defender without a prediction move at constant velocity
  CV      constant velocity from the last 1 s (all defenders)
  FROZEN  defenders stay where they were at t
ENT_full is scored on each (engine fold models that never saw the match). Reported: correlation and
mean bias (variant minus REAL) of ENT_full at t + 1 s, relative bias, bias by REAL-ENT decile, and the
correlation of the CHANGE in ENT from t (the harder test, since levels are autocorrelated).
Match-bootstrap 95% CIs (1000). Pre-registered kill: SIM inflates danger if its relative mean bias is
> +5% with the CI excluding 0, or > +10% in the top REAL-ENT decile.
Writes nte_out/nte_sim_fidelity.json and nte_out/nte_sim_fidelity_frames.parquet.
Then run with SIM_MODE=defcomp to add the defender-component check (variant minus FROZEN v REAL minus FROZEN).
"""
import json, os, sys
import numpy as np, pandas as pd
from nte_common import MatchTrack, OUT, FPS
from nte_sim_engine import Ctx, engine, synth_from, real_block

H = FPS
rng = np.random.default_rng(7)
PER_MATCH = 1000


def def_blocks(M, f, tm, preds, mode):
    """Defender positions for t = f - H .. f (11 frames) under a mode. preds: dict slot -> (dx5, dy5, dx, dy) raw coords."""
    b = real_block(M, f)
    t = f - H
    opp = np.where(M.team != tm)[0]
    tau = np.arange(H + 1) / H  # seconds since t
    for k in opp:
        x0, y0 = M.X[t, k], M.Y[t, k]
        if np.isnan(x0):
            continue
        vx = x0 - M.X[t - H, k]; vy = y0 - M.Y[t - H, k]
        if np.isnan(vx):
            vx = vy = 0.0
        if mode == "FROZEN":
            px, py = np.full(H + 1, x0), np.full(H + 1, y0)
        elif mode == "CV" or (mode == "SIM" and k not in preds):
            px, py = x0 + vx * tau, y0 + vy * tau
        elif mode == "SIM":
            d5x, d5y, d1x, d1y = preds[k]
            px = np.interp(tau, [0, .5, 1], [x0, x0 + d5x, x0 + d1x]); py = np.interp(tau, [0, .5, 1], [y0, y0 + d5y, y0 + d1y])
        b["X"][:, k] = px; b["Y"][:, k] = py
    return b


if __name__ == "__main__" and os.environ.get("SIM_MODE") != "defcomp":
    cx_ = Ctx()
    DP = pd.read_parquet(OUT / "nte_sim_defpred.parquet")
    # raw-coordinate predicted displacements: normalised -> mirrored-out -> raw
    DP["r_dx5"] = DP.p_dx5 * DP.sign; DP["r_dy5"] = DP.p_dy5_out * DP.s_out * DP.sign
    DP["r_dx"] = DP.p_dx * DP.sign; DP["r_dy"] = DP.p_dy_out * DP.s_out * DP.sign
    pp = cx_.pp
    out = []
    for mid, g in DP.groupby("match_id"):
        M = MatchTrack(mid, cx_.players); L, W = cx_.matches.at[mid, "pitch_length"], cx_.matches.at[mid, "pitch_width"]
        mod = cx_.MOD[cx_.fold_of[mid]]
        grid = np.sort(g.frame.unique())
        rows = []
        for r in pp[pp.match_id == mid].itertuples():
            k = M.slot.get(r.player_id)
            if k is None:
                continue
            fs = grid[(grid >= r.frame_start) & (grid + H <= r.frame_end) & (grid >= H)]
            for t in fs:
                rows.append((t, k, 1 if r.attacking_side == "left_to_right" else -1, (t + H - r.frame_start) / FPS, (t - r.frame_start) / FPS, r.tp))
        R = pd.DataFrame(rows, columns=["t", "cs", "sign", "tob1", "tob0", "tp"]).drop_duplicates("t")
        R = R.sample(min(PER_MATCH, len(R)), random_state=int(mid) % 1000).sort_values("t")
        pg = {t: gg for t, gg in g.groupby("frame")}
        blocks = {m: [] for m in ("REAL", "SIM", "CV", "FROZEN", "T0")}
        for r in R.itertuples():
            tm = M.team[r.cs]
            gg = pg[r.t]
            preds = {int(s): (a, b, c, d) for s, a, b, c, d in zip(gg.slot, gg.r_dx5, gg.r_dy5, gg.r_dx, gg.r_dy)}
            f = int(r.t + H)
            blocks["REAL"].append(real_block(M, f)); blocks["T0"].append(real_block(M, int(r.t)))
            for mode in ("SIM", "CV", "FROZEN"):
                blocks[mode].append(def_blocks(M, f, tm, preds, mode))
        cs = R.cs.values.astype(int); tm = M.team[cs]; sg = R.sign.values.astype(float)
        res = dict(match_id=mid, t=R.t.values, tp=R.tp.values)
        for mode, bl in blocks.items():
            S, fc = synth_from(M, bl)
            e = engine(cx_, S, fc, cs, tm, sg, (R.tob0 if mode == "T0" else R.tob1).values.astype(float), L, W, mod)
            res[mode] = e["ent_full"]; res[mode + "_pass"] = e["ent_pass_only"]; res[mode + "_carry"] = e["carry"]
        out.append(pd.DataFrame(res))
        print(mid, len(R), file=sys.stderr, flush=True)
    E = pd.concat(out, ignore_index=True)
    E.to_parquet(OUT / "nte_sim_fidelity_frames.parquet")

    mids = E.match_id.unique(); gi = {m: np.where(E.match_id.values == m)[0] for m in mids}
    B = [np.concatenate([gi[m] for m in rng.choice(mids, len(mids))]) for _ in range(1000)]

    def stat(fn):
        v = fn(E); bs = [fn(E.iloc[ix]) for ix in B]
        return [round(float(v), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

    rep = dict(n_frames=int(len(E)), n_matches=int(len(mids)), mean_real_ent=round(float(E.REAL.mean()), 5))
    for m in ("SIM", "CV", "FROZEN"):
        rep[m] = dict(
            pearson=stat(lambda d: np.corrcoef(d[m], d.REAL)[0, 1]),
            spearman=round(float(E[[m, "REAL"]].corr("spearman").iloc[0, 1]), 4),
            pearson_change=stat(lambda d: np.corrcoef(d[m] - d.T0, d.REAL - d.T0)[0, 1]),
            mean_bias=stat(lambda d: (d[m] - d.REAL).mean()),
            rel_bias=stat(lambda d: (d[m] - d.REAL).mean() / d.REAL.mean()),
            median_abs_err=round(float((E[m] - E.REAL).abs().median()), 5),
            rel_bias_pass_part=round(float((E[m + "_pass"] - E.REAL_pass).mean() / E.REAL_pass.mean()), 4),
            rel_bias_carry_part=round(float((E[m + "_carry"] - E.REAL_carry).mean() / E.REAL_carry.mean()), 4),
        )
        dec = pd.qcut(E.REAL, 10, labels=False)
        rep[m]["rel_bias_by_real_decile"] = E.groupby(dec).apply(lambda d: round(float((d[m] - d.REAL).mean() / d.REAL.mean()), 3)).to_dict()
        top = E[dec == 9]
        rep[m]["rel_bias_top_decile"] = round(float((top[m] - top.REAL).mean() / top.REAL.mean()), 4)
    rb = rep["SIM"]["rel_bias"]
    rep["kill_inflation"] = bool((rb[0] > 0.05 and rb[1] > 0) or rep["SIM"]["rel_bias_top_decile"] > 0.10)
    (OUT / "nte_sim_fidelity.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


def defender_component(E):
    """Add-on (run after the main block, or standalone): how well does each variant reproduce the part of
    ENT change that is due to defenders moving? Reference = FROZEN (defenders still). Target = REAL - FROZEN."""
    y = E.REAL - E.FROZEN
    out = dict(sd_real_minus_frozen=round(float(y.std()), 6), sd_real_minus_t0=round(float((E.REAL - E.T0).std()), 6),
               share_of_change_variance_from_defenders=round(float(y.var() / (E.REAL - E.T0).var()), 3))
    for m in ("SIM", "CV"):
        x = E[m] - E.FROZEN
        out[m] = dict(pearson=round(float(np.corrcoef(x, y)[0, 1]), 3), slope=round(float(np.polyfit(y, x, 1)[0]), 3),
                      mean_ratio=round(float(x.mean() / y.mean()), 3))
    return out


if __name__ == "__main__" and os.environ.get("SIM_MODE") == "defcomp":
    E = pd.read_parquet(OUT / "nte_sim_fidelity_frames.parquet")
    rep = json.loads((OUT / "nte_sim_fidelity.json").read_text())
    rep["defender_component"] = defender_component(E)
    (OUT / "nte_sim_fidelity.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["defender_component"], indent=1))
