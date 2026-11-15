import json

import numpy as np
import pytest

from expected_next_threat.engine import PRETRAINED
from expected_next_threat.values import NX, NY, XG, _dist_angle

pytestmark = pytest.mark.skipif(not (PRETRAINED / "meta.json").exists(), reason="pretrained models not built")


@pytest.fixture(scope="module")
def meta():
    return json.loads((PRETRAINED / "meta.json").read_text(encoding="utf-8"))


def test_xt_grid_is_finite_and_non_negative(meta):
    xt = np.asarray(meta["xt"])
    assert xt.shape == (NX * NY,)
    assert np.isfinite(xt).all() and (xt >= 0).all()


def test_xt_is_higher_near_the_opponent_goal(meta):
    g = np.asarray(meta["xt"]).reshape(NX, NY)          # [x cell, y cell], the team attacks +x
    assert g[-2:].mean() > 3 * g[NX // 2 - 1:NX // 2 + 1].mean()
    assert g[-1].mean() > g[0].mean()


def test_xg_is_a_probability_and_falls_with_distance_at_fixed_angle(meta):
    xg = XG(**meta["xg"])
    assert xg.coef[0] < 0                                # distance coefficient: further out, fewer goals
    d = np.linspace(6, 40, 30)
    for a in (0.2, 0.5, 1.0):                            # fixed angle: z is linear in distance
        p = 1 / (1 + np.exp(-(xg.intercept + xg.coef[0] * d + xg.coef[1] * a)))
        assert (np.diff(p) < 0).all() and ((p > 0) & (p < 1)).all()


def test_xg_rises_as_a_shot_gets_closer_along_the_centre_line(meta):
    xg = XG(**meta["xg"])
    x = np.linspace(20, 46, 14)
    p = xg(x, np.zeros_like(x), 105.0)
    assert (np.diff(p) > 0).all()
    d, _ = _dist_angle(x, np.zeros_like(x), 105.0)
    assert (np.diff(d) < 0).all()
