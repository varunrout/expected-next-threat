"""How ENT degrades as tracking gets worse.

    python scripts/robustness.py [--cache FILE] [--seeds 3] [--boot 200]

Everything is out of match. The five fold engines are fitted once by fit_engine(fold_value_maps=True) (about
25 minutes, cached in --cache), and each match is scored only by the fold engine that never saw it. The
models stay unchanged; only the tracking they are scored on is degraded:

  natural      frames bucketed by the share of the 22 players detected by the camera (no degradation)
  noise        Gaussian position noise, sigma 0.25, 0.5, 1.0, 2.0 m, on every player and the ball
  dropout      an extra 10, 25, 40% of the detected player-frames removed (positions missing)
  id_swaps     two team-mates within 3 m swap identities for 1 s windows, covering 1% and 5% of frames
  detected_only  every extrapolated (undetected) position removed, a broadcast tracker with no gap filling
  inferred     the carrier inferred from positions (carrier.py) instead of read from the possession events

Players are never degraded while they are the carrier (from 1 s before they take the ball until the possession
ends), so the carrier frames and their labels are the same in every setting. Evaluation is restricted to the
frames of the clean validation run; labels always come from the events and the clean ball track. Three seeds per
synthetic setting. Writes docs/validation/robustness.json and robustness.png.

Metrics: receiver top-1, action log-loss, p_danger5 AUC, and ENT's added AUC over ball position, ball xT and
team-mate xT (the small comparison models are refitted in-fold on each setting's own features).
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from expected_next_threat import validate as V
from expected_next_threat.carrier import attack_sign, infer_carriers, inferred_carrier_frames
from expected_next_threat.data import FPS, MATCH_IDS
from expected_next_threat.models import CLASSES
from expected_next_threat.training import receiver_rows

ROOT = Path(__file__).resolve().parents[1]
NAIVE = V.NAIVE
BUCKETS = [(0.0, 0.4, "under 40%"), (0.4, 0.6, "40 to 60%"), (0.6, 0.8, "60 to 80%"), (0.8, 1.01, "over 80%")]
NOISE = (0.25, 0.5, 1.0, 2.0)
DROPOUT = (0.10, 0.25, 0.40)
SWAPS = (0.01, 0.05)


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


# ------------------------------------------------------------------ the fitted world
def load_world(cache: Path):
    """Matches, possessions, carrier frames and the fold engines, from the cache shared with validate.py."""
    f = V.get_fit(cache)
    ms, pp, carriers = f.ms, f.pp, f.carriers
    keep = ["match_id", "frame", "tp", "act", "danger5", "ball_in_box", "p_danger5", "ent_full", "p_keep_c"]
    fit = dict(fold_engines=f.fold_engines, folds=f.folds, base=f.oof[keep].copy(), oof=f.oof,
               R=f.R[["match_id", "frame", "frame_uid", "pass_uid", "y", "w", "p_oof"]].copy())
    return ms, pp, carriers, fit


def protect_masks(ms, pp):
    """True where a player is the carrier (from 1 s before taking the ball until the possession ends)."""
    out = {}
    for m, M in ms.items():
        P = np.zeros(M.X.shape, bool)
        for r in pp[pp.match_id == m].itertuples():
            k = M.slot.get(int(r.player_id))
            if k is not None:
                P[max(int(r.frame_start) - FPS, 0):int(r.frame_end) + 1, k] = True
        out[m] = P
    return out


# ------------------------------------------------------------------ degradations (score time only)
def add_noise(M, sigma, rng, protect=None):
    X, Y, BX, BY = M.X.copy(), M.Y.copy(), M.BX.copy(), M.BY.copy()
    X += rng.normal(0, sigma, X.shape).astype(np.float32); Y += rng.normal(0, sigma, Y.shape).astype(np.float32)
    BX += rng.normal(0, sigma, BX.shape).astype(np.float32); BY += rng.normal(0, sigma, BY.shape).astype(np.float32)
    return replace(M, X=X, Y=Y, BX=BX, BY=BY)


def drop_players(M, frac, rng, protect):
    """Remove an extra `frac` of the detected player-frames (never the carrier): position missing, as the loader treats a gap."""
    X, Y, DET = M.X.copy(), M.Y.copy(), M.DET.copy()
    cand = DET & ~protect & ~np.isnan(X)
    drop = cand & (rng.random(X.shape) < frac)
    X[drop] = np.nan; Y[drop] = np.nan; DET[drop] = False
    return replace(M, X=X, Y=Y, DET=DET)


def detected_only(M, rng, protect):
    """Remove every extrapolated position (never the carrier's)."""
    X, Y = M.X.copy(), M.Y.copy()
    gone = ~M.DET & ~protect
    X[gone] = np.nan; Y[gone] = np.nan
    return replace(M, X=X, Y=Y)


def swap_ids(M, rate, rng, protect=None, win=FPS, radius=3.0):
    """Two outfield team-mates within `radius` m swap identities for `win` frames. Window starts are drawn at random
    (re-drawn when no two team-mates are that close) until the windows cover `rate` of the match's frames."""
    X, Y, DET = M.X.copy(), M.Y.copy(), M.DET.copy()
    teams = np.unique(M.team)
    target, done, tries = int(round(rate * M.nf / win)), 0, 0
    while done < target and tries < 400 * target:
        tries += 1
        a = int(rng.integers(FPS, M.nf - win))
        idx = np.nonzero((M.team == rng.choice(teams)) & ~M.gk & ~np.isnan(X[a]))[0]
        if len(idx) < 2:
            continue
        d = np.hypot(X[a, idx][:, None] - X[a, idx][None, :], Y[a, idx][:, None] - Y[a, idx][None, :])
        np.fill_diagonal(d, np.inf)
        pairs = np.argwhere(d <= radius)
        if not len(pairs):
            continue
        i, j = idx[pairs[rng.integers(len(pairs))]]
        s = slice(a, a + win)
        for A in (X, Y, DET):
            A[s, [i, j]] = A[s, [j, i]]
        done += 1
    return replace(M, X=X, Y=Y, DET=DET)


# ------------------------------------------------------------------ scoring
def run_engine(world, carriers_for, transform=None, seed=0, code=0):
    """Score every match with its fold engine. carriers_for(m, M) -> carrier frames. Returns one frame table."""
    ms, pp, carriers, fit, protect = world
    parts = []
    for k, fm in enumerate(fit["folds"]):
        ek = fit["fold_engines"][k]
        for m in fm:
            M = ms[m]
            if transform is not None:
                M = transform(M, np.random.default_rng([seed, m, code]), protect[m])
            C = carriers_for(m, M)
            out = ek.predict_frames(M, C.assign(match_id=m))
            out["p_danger_all"] = ek.danger.predict(out)     # before the ball-in-box mask, so the frame set cannot shift
            parts.append(out)
    return pd.concat(parts, ignore_index=True)


def receiver_top1(world, transform=None, seed=0, code=0, inferred=False):
    """Weighted top-1 over the baseline receiver frames (a frame whose true receiver is missing counts as a miss).
    With inferred=True the passer is the inferred carrier and only frames where one exists are scored.
    Returns (top1, per-frame ranks, set of frame_uids scored)."""
    ms, pp, carriers, fit, protect = world
    Rb = fit["R"]
    parts, kept = [], set()
    for k, fm in enumerate(fit["folds"]):
        rec = fit["fold_engines"][k].receiver
        for m in fm:
            M = ms[m]
            if transform is not None:
                M = transform(M, np.random.default_rng([seed, m, code]), protect[m])
            slots = infer_carriers(ms[m])[0] if inferred else None
            sg = attack_sign(ms[m], pp)

            def passer(fr, ps, tm, sgn, M=M, slots=slots, sg=sg, m=m):
                if slots is None:
                    return ps, tm, sgn
                inf = slots[fr]
                ps2 = np.where(inf >= 0, inf, ps)
                per = np.ones(len(fr), int)
                for p in ms[m].periods:
                    per[(fr >= p["start_frame"]) & (fr <= p["end_frame"])] = p["period"]
                tm2 = ms[m].team[ps2]
                return ps2, tm2, np.array([sg.get((t, p), 1.0) for t, p in zip(tm2, per)])
            R = receiver_rows(M, pp, passer=passer if inferred else None)
            R = R[R.frame_uid.isin(Rb.frame_uid)]
            if inferred:
                R = R[slots[R.frame.values] >= 0]
            kept.update(R.frame_uid.unique())
            p = rec.predict(R, pd.factorize(R.frame_uid)[0])
            R = R.assign(p=p)
            R["rank"] = R.groupby("frame_uid").p.rank(ascending=False, method="first")
            parts.append(R[R.y == 1][["frame_uid", "rank"]])
    hit = pd.concat(parts)
    B = Rb.drop_duplicates("frame_uid")[["frame_uid", "w"]]
    if inferred:
        B = B[B.frame_uid.isin(kept)]
    J = B.merge(hit, on="frame_uid", how="left")
    return float(np.sum(J.w * (J["rank"] == 1)) / J.w.sum()), J, kept


def frame_metrics(out, base, folds, boot, keys=None):
    """Action log-loss, danger AUC and ENT's added AUC on the baseline frames (optionally only on `keys`)."""
    J = base.merge(out, on=["match_id", "frame"], how="inner", suffixes=("_b", ""))
    if keys is not None:
        J = J.merge(keys, on=["match_id", "frame"])
    y = J.act.map({c: i for i, c in enumerate(CLASSES)}).values
    P = J[["p_keep", "p_pass", "p_shot", "p_other"]].values
    ll = float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())
    D = J[~J.ball_in_box_b].reset_index(drop=True)
    yd = D.danger5.values.astype(float); w = 1.0 / D.groupby("tp").tp.transform("size").values
    auc = float(roc_auc_score(yd, D.p_danger_all, sample_weight=w))
    p_naive = V.cv_lgb(D, NAIVE, "danger5", folds)
    p_ent = V.cv_lgb(D, NAIVE + ["ent_full"], "danger5", folds)
    g = V.boot_gain(D, p_naive, p_ent, "danger5")
    return dict(frames=int(len(J)), action_log_loss=round(ll, 4), danger_auc=round(auc, 4), added_auc=g["gain"],
                added_auc_ci95=g["ci95"], naive_auc=g["base"], ent_auc=g["plus"]), D, p_naive, p_ent


def summarise(runs):
    """Mean over seeds; the CI is the mean of the per-seed CI bounds."""
    keys = ["receiver_top1", "action_log_loss", "danger_auc", "added_auc"]
    mean = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in keys}
    mean["added_auc_ci95"] = [round(float(np.mean([r["added_auc_ci95"][i] for r in runs])), 4) for i in (0, 1)]
    mean["added_auc_by_seed"] = [r["added_auc"] for r in runs]
    return mean


def one_setting(world, base, folds, boot, transform, seed, code):
    ms, pp, carriers, fit, protect = world
    out = run_engine(world, lambda m, M: carriers[m], transform, seed, code)
    fm, *_ = frame_metrics(out, base, folds, boot)
    top1, _, _ = receiver_top1(world, transform, seed, code)
    return dict(receiver_top1=round(top1, 4), **fm)


# ------------------------------------------------------------------ figure
def figure(rep, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [("receiver_top1", "Receiver top-1"), ("action_log_loss", "Action log-loss (lower is better)"),
            ("danger_auc", "p_danger5 AUC"), ("added_auc", "ENT added AUC")]
    cols = [("natural_detection", "Natural: share of players detected", None), ("noise", "Position noise sigma (m)", "sigma"),
            ("dropout", "Extra players dropped", "frac"), ("id_swaps", "Frames with swapped IDs", "rate")]
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(13, 8.6))
    base = rep["baseline"]
    for i, (key, lab) in enumerate(rows):
        for j, (sect, title, xk) in enumerate(cols):
            a = ax[i, j]
            if sect == "natural_detection":
                xs = list(range(len(rep[sect]))); ys = [r[key] for r in rep[sect]]
                a.plot(xs, ys, "o-", color="#c2410c", lw=2, ms=4)
                a.set_xticks(xs); a.set_xticklabels([r["bucket"].replace(" ", "\n", 1) for r in rep[sect]], fontsize=7)
                if key == "added_auc":
                    a.vlines(xs, [r["added_auc_ci95"][0] for r in rep[sect]], [r["added_auc_ci95"][1] for r in rep[sect]], color="#c2410c", lw=1)
            else:
                xs = [0] + [r[xk] for r in rep[sect]]
                ys = [base[key]] + [r["mean"][key] for r in rep[sect]]
                a.plot(xs, ys, "o-", color="#c2410c", lw=2, ms=4)
                if key == "added_auc":
                    lo = [base["added_auc_ci95"][0]] + [r["mean"]["added_auc_ci95"][0] for r in rep[sect]]
                    hi = [base["added_auc_ci95"][1]] + [r["mean"]["added_auc_ci95"][1] for r in rep[sect]]
                    a.fill_between(xs, lo, hi, color="#c2410c", alpha=0.15, lw=0)
            a.axhline(base[key], color="#9aa3a0", lw=1, ls="--")
            if key == "added_auc":
                a.axhline(0, color="#444", lw=0.8)
            if i == 0:
                a.set_title(title, fontsize=9, loc="left")
            if j == 0:
                a.set_ylabel(lab, fontsize=8)
            a.tick_params(labelsize=8); a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT.parent / "cache" / "fit.pkl.gz"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "docs" / "validation"))
    ap.add_argument("--skip-sweeps", action="store_true")
    a = ap.parse_args()
    V.B = a.boot; V.rng = np.random.default_rng(11)
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    ms, pp, carriers, fit = load_world(Path(a.cache))
    world = (ms, pp, carriers, fit, protect_masks(ms, pp))
    folds, base = fit["folds"], fit["base"]
    rep = dict(note="Out of match. Models unchanged; only the scored tracking is degraded. See the module docstring of "
                    "scripts/robustness.py for the protocol.", boot=a.boot, seeds=a.seeds, folds=[list(map(int, f)) for f in folds])

    log("baseline (clean tracking)")
    out0 = run_engine(world, lambda m, M: carriers[m])
    chk = base.merge(out0, on=["match_id", "frame"], suffixes=("_v", ""))
    rep["baseline_matches_validation"] = dict(
        max_abs_diff_ent_full=float(np.nanmax(np.abs(chk.ent_full_v - chk.ent_full))),
        max_abs_diff_p_keep=float(np.nanmax(np.abs(chk.p_keep_c - chk.p_keep))),
        max_abs_diff_p_danger5=float(np.nanmax(np.abs(chk.p_danger5_v - chk.p_danger5))))
    fm0, D0, pn0, pe0 = frame_metrics(out0, base, folds, a.boot)
    top0, Jr0, _ = receiver_top1(world)
    rep["baseline"] = dict(receiver_top1=round(top0, 4), **fm0)
    log(f"baseline {rep['baseline']}  vs validation {rep['baseline_matches_validation']}")

    log("natural detection buckets")
    share = np.concatenate([np.minimum(ms[m].DET[g.frame.values].sum(1) / 22, 1.0) for m, g in
                            D0.groupby("match_id", sort=False)])
    Rb = fit["R"].copy()
    Rb["share"] = np.concatenate([np.minimum(ms[m].DET[g.frame.values].sum(1) / 22, 1.0) for m, g in Rb.groupby("match_id", sort=False)])
    Rfr = Rb.drop_duplicates("frame_uid")
    jr = Jr0.merge(Rfr[["frame_uid", "share"]], on="frame_uid")
    jj = out0.merge(base[["match_id", "frame", "act"]], on=["match_id", "frame"])
    jj["share"] = np.concatenate([np.minimum(ms[m].DET[g.frame.values].sum(1) / 22, 1.0) for m, g in jj.groupby("match_id", sort=False)])
    jj["y"] = jj.act.map({c: i for i, c in enumerate(CLASSES)})
    nat = []
    for lo, hi, name in BUCKETS:
        s = (share >= lo) & (share < hi); Db = D0[s].reset_index(drop=True)
        if Db.danger5.nunique() < 2:
            continue
        g = V.boot_gain(Db, pn0[s], pe0[s], "danger5")
        wb = 1.0 / Db.groupby("tp").tp.transform("size").values
        rr = jr[(jr.share >= lo) & (jr.share < hi)]
        ja = jj[(jj.share >= lo) & (jj.share < hi)]
        Pa = ja[["p_keep", "p_pass", "p_shot", "p_other"]].values
        nat.append(dict(bucket=name, danger_frames=int(s.sum()), action_frames=int(len(ja)), receiver_frames=int(len(rr)),
                        receiver_top1=round(float(np.sum(rr.w * (rr["rank"] == 1)) / rr.w.sum()), 4),
                        action_log_loss=round(float(-np.log(np.clip(Pa[np.arange(len(ja)), ja.y.values.astype(int)], 1e-12, 1)).mean()), 4),
                        danger_auc=round(float(roc_auc_score(Db.danger5, Db.p_danger_all, sample_weight=wb)), 4),
                        added_auc=g["gain"], added_auc_ci95=g["ci95"]))
        log(f"  {nat[-1]}")
    rep["natural_detection"] = nat

    log("detected only")
    do = one_setting(world, base, folds, a.boot, detected_only, 0, 9)
    rep["detected_only"] = do; log(f"  {do}")

    if not a.skip_sweeps:
        for sect, levels, fn, xk, code in (("noise", NOISE, add_noise, "sigma", 1), ("dropout", DROPOUT, drop_players, "frac", 2),
                                           ("id_swaps", SWAPS, swap_ids, "rate", 3)):
            rep[sect] = []
            for lv in levels:
                runs = [one_setting(world, base, folds, a.boot, lambda M, rng, pr, lv=lv, fn=fn: fn(M, lv, rng, pr), s, code * 100 + int(lv * 100))
                        for s in range(a.seeds)]
                rep[sect].append({xk: lv, "seeds": runs, "mean": summarise(runs)})
                log(f"  {sect} {lv}: {rep[sect][-1]['mean']}")
            (out_dir / "robustness.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")

    log("inferred carrier")
    agree = []
    for m in MATCH_IDS:
        slots = infer_carriers(ms[m])[0][carriers[m].frame.values]
        ann = carriers[m].carrier_slot.values
        same_team = (slots >= 0) & (ms[m].team[np.maximum(slots, 0)] == ms[m].team[ann])
        agree.append(dict(n=len(ann), same=float(np.mean(slots == ann)), none=float(np.mean(slots < 0)),
                          teammate=float(np.mean(same_team & (slots != ann))), opponent=float(np.mean((slots >= 0) & ~same_team))))
    tot = sum(r["n"] for r in agree)
    rep["inferred_carrier_agreement"] = {k: round(sum(r[k] * r["n"] for r in agree) / tot, 4)
                                         for k in ("same", "none", "teammate", "opponent")} | dict(frames=int(tot))
    out_inf = run_engine(world, lambda m, M: inferred_carrier_frames(M, pp, carriers[m])[0])
    keys = out_inf[["match_id", "frame"]]
    fi, *_ = frame_metrics(out_inf, base, folds, a.boot, keys=keys)
    fb, *_ = frame_metrics(out0, base, folds, a.boot, keys=keys)
    ti, Ji, kept = receiver_top1(world, inferred=True)
    _, Jb, _ = receiver_top1(world)
    Jb = Jb[Jb.frame_uid.isin(kept)]
    top_b = float(np.sum(Jb.w * (Jb["rank"] == 1)) / Jb.w.sum())
    rep["inferred_carrier"] = dict(inferred=dict(receiver_top1=round(ti, 4), **fi),
                                   annotated_same_frames=dict(receiver_top1=round(top_b, 4), **fb))
    log(f"  agreement {rep['inferred_carrier_agreement']}")
    log(f"  inferred {rep['inferred_carrier']['inferred']}")
    log(f"  annotated, same frames {rep['inferred_carrier']['annotated_same_frames']}")

    (out_dir / "robustness.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    if "noise" in rep:
        figure(rep, out_dir / "robustness.png")
    log("done")


if __name__ == "__main__":
    sys.exit(main())
