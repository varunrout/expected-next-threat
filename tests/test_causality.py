"""Causality: the engine's output at frame t must not change when everything after t is removed.

For each chosen carrier frame t we blank every tracking array after t and null the carrier row's
`frame_end` and `end_type` (which are only known once the possession has ended), then compare the
engine's output at t with the output from the full match. A sensitivity check confirms the test can
fail: altering a frame the features do read (1 s before t) does change the output.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from expected_next_threat.data import FPS
from expected_next_threat.engine import PRETRAINED, NextThreatEngine

from conftest import make_match

pytestmark = pytest.mark.skipif(not (PRETRAINED / "danger.txt").exists(), reason="pretrained models not built")

OUT_COLS = ["p_keep", "p_pass", "p_shot", "p_other", "ent_pass", "v_carry", "ent_full", "xg_here", "xt_here",
            "carry_dx", "carry_dy_out", "carry_sd_dx", "carry_sd_dy", "pmax", "max_mate_xt", "mean_mate_xt",
            "bx", "by", "xt_ball", "ent_lag1", "ent_d1", "ent_max2", "ent_drop_from_max", "p_danger5"]
PAST = 100   # frames of earlier carrier rows kept in the truncated run (the trend features need 2.2 s)
FUTURE = 60  # frames of later carrier rows kept, with blanked tracking, so a leak would have something to read


def truncate(M, t):
    """Copy of the match with every tracking value after frame t removed."""
    X, Y, BX, BY = M.X.copy(), M.Y.copy(), M.BX.copy(), M.BY.copy()
    DET, BDET = M.DET.copy(), M.BDET.copy()
    X[t + 1:] = np.nan; Y[t + 1:] = np.nan; BX[t + 1:] = np.nan; BY[t + 1:] = np.nan
    DET[t + 1:] = False; BDET[t + 1:] = False
    return replace(M, X=X, Y=Y, BX=BX, BY=BY, DET=DET, BDET=BDET)


def window(C, t):
    W = C[(C.frame >= t - PAST) & (C.frame <= t + FUTURE)].copy()
    W["frame_end"] = np.nan          # known only after the possession ends
    W["end_type"] = None
    return W.reset_index(drop=True)


def synthetic_carriers(frames):
    frames = np.asarray(frames)
    tp = frames // 60 + 1
    start = (frames // 60) * 60
    return pd.DataFrame(dict(frame=frames, carrier_slot=np.where(tp % 2 == 1, 5, 7), tp=tp, team_id=1, sign=1.0,
                             t_on_ball=(frames - np.maximum(start, frames[0])) / FPS, frame_start=start,
                             frame_end=start + 60, end_type="pass", match_id=1))


def pick(C, n):
    idx = np.unique(np.linspace(30, len(C) - 31, n).astype(int))
    return C.frame.values[idx]


def check(M, C, engine, n=24):
    full = engine.predict_frames(M, C).set_index("frame")
    ts = pick(C, n)
    assert len(ts) >= 20 and C.set_index("frame").loc[ts, "tp"].nunique() >= 3
    for t in ts:
        part = engine.predict_frames(truncate(M, int(t)), window(C, int(t))).set_index("frame")
        a, b = full.loc[t, OUT_COLS].astype(float), part.loc[t, OUT_COLS].astype(float)
        np.testing.assert_allclose(a.values, b.values, atol=1e-9, equal_nan=True, err_msg=f"frame {t}: {list(OUT_COLS)}")
    # receiver probabilities
    _, cand_full = engine.pass_layer(M, C, return_candidates=True)
    cand_full = cand_full.set_index(["frame", "slot"]).p_receiver
    for t in ts[:8]:
        _, cand = engine.pass_layer(truncate(M, int(t)), window(C, int(t)), return_candidates=True)
        cand = cand[cand.frame == t].set_index(["frame", "slot"]).p_receiver
        np.testing.assert_allclose(cand.sort_index().values, cand_full.loc[cand.index].sort_index().values, atol=1e-9)
    return full, ts


def test_synthetic_match_is_causal():
    M = make_match(seed=2, nf=400)
    C = synthetic_carriers(np.arange(20, 380, 2))
    check(M, C, NextThreatEngine.pretrained())


def test_test_has_power():
    """Changing a frame the features read (1 s before t) must change the output at t."""
    M = make_match(seed=2, nf=400)
    C = synthetic_carriers(np.arange(20, 380, 2))
    eng = NextThreatEngine.pretrained()
    t = 200
    base = eng.predict_frames(M, window(C, t)).set_index("frame").loc[t, "ent_full"]
    M2 = replace(M, X=M.X.copy())
    M2.X[t - FPS, :] += 5.0
    moved = eng.predict_frames(M2, window(C, t)).set_index("frame").loc[t, "ent_full"]
    assert abs(base - moved) > 1e-6


@pytest.mark.network
def test_real_match_is_causal():
    from expected_next_threat.data import load_match
    from expected_next_threat.possessions import carrier_frames, stitch_possessions
    M = load_match(1996435)
    pp, _ = stitch_possessions(M.events)
    C = carrier_frames(M, pp).assign(match_id=M.match_id)
    # carrier rows from several possessions, away from the match start
    C = C[C.frame > 600].reset_index(drop=True)
    check(M, C, NextThreatEngine.pretrained())
