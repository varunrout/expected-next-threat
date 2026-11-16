"""Properties of the engine's outputs, on a synthetic match and on one real match."""
import numpy as np
import pytest

from expected_next_threat.engine import PRETRAINED, NextThreatEngine

from conftest import carriers, make_match

pytestmark = pytest.mark.skipif(not (PRETRAINED / "danger.txt").exists(), reason="pretrained models not built")

PROBS = ["p_keep", "p_pass", "p_shot", "p_other"]


def test_direction_flip_is_invariant_on_engine_outputs():
    """Mirror the pitch and the attack sign: every engine output stays the same."""
    eng = NextThreatEngine.pretrained()
    a = make_match(seed=5, nf=300)
    b = make_match(seed=5, nf=300)
    b.X = -b.X; b.Y = -b.Y; b.BX = -b.BX; b.BY = -b.BY
    frames = np.arange(30, 270, 2)
    oa = eng.predict_frames(a, carriers(frames, sign=1.0).assign(match_id=1))
    ob = eng.predict_frames(b, carriers(frames, sign=-1.0).assign(match_id=1))
    cols = PROBS + ["ent_pass", "v_carry", "ent_full", "carry_dx", "carry_dy_out", "p_danger5", "xg_here", "xt_here"]
    np.testing.assert_allclose(oa[cols].values.astype(float), ob[cols].values.astype(float), rtol=1e-6, atol=1e-6, equal_nan=True)


def test_receiver_probabilities_sum_to_one_per_frame():
    eng = NextThreatEngine.pretrained()
    M = make_match(seed=6, nf=200)
    _, cand = eng.pass_layer(M, carriers(np.arange(20, 180, 2)), return_candidates=True)
    np.testing.assert_allclose(cand.groupby("frame").p_receiver.sum().values, 1, atol=1e-9)


@pytest.mark.network
def test_decomposition_and_probabilities_on_a_real_match():
    from expected_next_threat.data import load_match
    from expected_next_threat.possessions import carrier_frames, stitch_possessions
    M = load_match(1996435)
    pp, _ = stitch_possessions(M.events)
    C = carrier_frames(M, pp).assign(match_id=M.match_id)
    C = C.iloc[::25].reset_index(drop=True)
    eng = NextThreatEngine.pretrained()
    out = eng.predict_frames(M, C)
    np.testing.assert_allclose(out[PROBS].sum(1), 1, atol=1e-9)
    assert (out[PROBS] >= 0).all().all() and (out.ent_full >= 0).all()
    np.testing.assert_allclose(out.ent_full, out.ent_carry_part + out.ent_pass_part + out.ent_shot_part)
    np.testing.assert_allclose(out.ent_carry_part, out.p_keep * out.v_carry)
    np.testing.assert_allclose(out.ent_pass_part, out.p_pass * out.ent_pass)
    np.testing.assert_allclose(out.ent_shot_part, out.p_shot * out.xg_here)
    _, cand = eng.pass_layer(M, C, return_candidates=True)
    np.testing.assert_allclose(cand.groupby("frame").p_receiver.sum().values, 1, atol=1e-9)
    p = out.p_danger5.dropna()
    assert ((p >= 0) & (p <= 1)).all() and out.loc[out.ball_in_box, "p_danger5"].isna().all()


@pytest.mark.slow
@pytest.mark.network
def test_training_is_deterministic_on_a_small_subset():
    """Four matches, one per fold: two fits give the same scores. Three would leave two training matches, and the
    inner three-way split of a model fit would then have an empty group."""
    from expected_next_threat.training import fit_engine
    ids = (1996435, 2006229, 2011166, 2007448)
    folds = tuple((i,) for i in ids)
    runs = [fit_engine(match_ids=ids, folds=folds, log=lambda s: None).oof.sort_values(["match_id", "frame"]) for _ in range(2)]
    cols = ["p_keep", "p_pass", "p_shot", "p_other", "ent_full", "p_danger5"]
    np.testing.assert_allclose(runs[0][cols].values.astype(float), runs[1][cols].values.astype(float), atol=1e-9, equal_nan=True)
