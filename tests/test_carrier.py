from dataclasses import replace

import numpy as np

from expected_next_threat.carrier import apply_hysteresis, infer_carriers, nearest_to_ball

from conftest import make_match


def test_hysteresis_needs_two_frames_to_switch():
    cand = np.array([-1, 3, 3, 3, 5, 3, 3, 5, 5, 5, -1, -1])
    carrier, since = apply_hysteresis(cand, confirm=2)
    assert carrier.tolist() == [-1, -1, 3, 3, 3, 3, 3, 3, 5, 5, 5, -1]
    assert since[2] == 1 and since[8] == 7 and since[11] == 10   # since = first frame of the confirming run


def test_a_one_frame_blip_never_changes_the_carrier():
    cand = np.array([4] * 5 + [9] + [4] * 5)
    carrier, _ = apply_hysteresis(cand)
    assert (carrier[1:] == 4).all()


def test_nearest_player_within_radius():
    M = make_match(seed=1, nf=50)
    M.BX = M.X[:, 7] + 0.5; M.BY = M.Y[:, 7].copy()
    assert (nearest_to_ball(M, 1.5) == 7).all()
    M.BX = M.X[:, 7] + 4.0
    assert (nearest_to_ball(M, 1.5) == -1).all()


def test_missing_ball_means_nobody():
    M = make_match(seed=1, nf=20)
    M.BX = np.full(20, np.nan, np.float32); M.BY = M.BX.copy()
    assert (nearest_to_ball(M) == -1).all()


def test_carrier_is_causal():
    """Blanking everything after frame t cannot change the carrier at or before t."""
    M = make_match(seed=4, nf=120)
    M.BX = M.X[:, 3] + 0.3; M.BY = M.Y[:, 3].copy()
    M.BX[60:] = M.X[60:, 8] + 0.3; M.BY[60:] = M.Y[60:, 8]
    full, since_full = infer_carriers(M)
    for t in (30, 59, 60, 61, 90):
        X, Y, BX, BY = M.X.copy(), M.Y.copy(), M.BX.copy(), M.BY.copy()
        X[t + 1:] = np.nan; Y[t + 1:] = np.nan; BX[t + 1:] = np.nan; BY[t + 1:] = np.nan
        part, since = infer_carriers(replace(M, X=X, Y=Y, BX=BX, BY=BY))
        assert (part[:t + 1] == full[:t + 1]).all() and (since[:t + 1] == since_full[:t + 1]).all()
    assert full[59] == 3 and full[60] == 3 and full[61] == 8   # the switch at frame 60 is confirmed one frame later
