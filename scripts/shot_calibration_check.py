"""Does the isotonic recalibration of P(shot) earn its place in the package?

    python scripts/shot_calibration_check.py [--cache FILE]

The research record (research/nte_spec_shotcal.py on the research-archive branch) froze this rule before looking:

    keep the recalibration if shot ECE and the tail error (frames with P(shot) >= 0.5) both fall, shot
    log-loss does not rise, and ENT_full's AUC for danger and for a shot in 5 s does not fall by more than
    0.001 (match-bootstrap CI: the lower bound must stay above -0.001).

This script applies the same rule to the package's own out-of-fold scores (fold k is recalibrated by a map
fitted on the other four folds, the xT and xG maps are out of fold too). Writes
docs/validation/shot_calibration.json. Nothing here is tuned: both versions already exist in the oof table
(ent_full_raw without the map, ent_full with it).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robustness as R                                  # noqa: E402  (shares the cached fit)
from expected_next_threat import validate as V          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def tail(q, y, lo=0.5):
    m = q >= lo
    return dict(n=int(m.sum()), mean_p=round(float(q[m].mean()), 3) if m.any() else None,
                observed=round(float(y[m].mean()), 3) if m.any() else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT.parent / "cache" / "fit.pkl.gz"))
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    V.B = a.boot; V.rng = np.random.default_rng(7)
    _, _, _, fit = R.load_world(Path(a.cache))
    oof, folds = fit["oof"], fit["folds"]
    y = (oof.act == "shot").values.astype(float)
    p_raw, p_cal = oof.p_shot.values, oof.p_shot_c.values
    ll = lambda q: float(-(y * np.log(np.clip(q, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(q, 1e-6, 1 - 1e-6))).mean())
    rep = dict(frames=int(len(oof)), shots=int(y.sum()),
               without=dict(shot_ece=round(V.ece(p_raw, y, bins=20), 5), shot_log_loss=round(ll(p_raw), 5), tail_ge_05=tail(p_raw, y)),
               with_recalibration=dict(shot_ece=round(V.ece(p_cal, y, bins=20), 5), shot_log_loss=round(ll(p_cal), 5), tail_ge_05=tail(p_cal, y)))
    D = oof[~oof.ball_in_box].reset_index(drop=True)
    feats = V.NAIVE
    for t in ("danger5", "shot5"):
        p0 = V.cv_lgb(D, feats + ["ent_full_raw"], t, folds)
        p1 = V.cv_lgb(D, feats + ["ent_full"], t, folds)
        pn = V.cv_lgb(D, feats, t, folds)
        rep[f"{t}_recalibrated_minus_raw"] = V.boot_gain(D, p0, p1, t)
        rep[f"{t}_ent_over_naive"] = dict(without=V.boot_gain(D, pn, p0, t), with_recalibration=V.boot_gain(D, pn, p1, t))
    r = rep
    rules = dict(
        ece_down=r["with_recalibration"]["shot_ece"] < r["without"]["shot_ece"],
        tail_closer=abs(r["with_recalibration"]["tail_ge_05"]["mean_p"] - r["with_recalibration"]["tail_ge_05"]["observed"])
        < abs(r["without"]["tail_ge_05"]["mean_p"] - r["without"]["tail_ge_05"]["observed"]),
        log_loss_not_up=r["with_recalibration"]["shot_log_loss"] <= r["without"]["shot_log_loss"] + 1e-5,
        validity_ok=all(r[f"{t}_recalibrated_minus_raw"]["ci95"][0] > -0.001 for t in ("danger5", "shot5")))
    rep["rules"] = rules
    rep["verdict"] = "keep recalibration" if all(rules.values()) else "do not keep"
    out = ROOT / "docs" / "validation" / "shot_calibration.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
