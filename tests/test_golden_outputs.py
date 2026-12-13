"""Golden outputs: the engine's predictions are pinned so that refactors cannot change them silently.

`tests/golden/engine_outputs.json` was written by `python tests/test_golden_outputs.py` at commit 609b683.
Rewrite it only when a change to the outputs is intended, and say so in the commit message.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from expected_next_threat.engine import PRETRAINED, NextThreatEngine

from conftest import carriers, make_match

GOLDEN = Path(__file__).parent / "golden" / "engine_outputs.json"
COLS = ["p_keep", "p_pass", "p_shot", "p_other", "ent_pass", "v_carry", "ent_full", "carry_dx", "carry_dy_out",
        "p_danger5", "xg_here", "xt_here"]

pytestmark = pytest.mark.skipif(not (PRETRAINED / "danger.txt").exists(), reason="pretrained models not built")


def synthetic_outputs() -> dict:
    """Engine outputs on two fixed synthetic matches, as plain lists (NaN as None)."""
    eng = NextThreatEngine.pretrained()
    out = {}
    for seed in (7, 8):
        m = make_match(seed=seed, nf=300)
        o = eng.predict_frames(m, carriers(np.arange(30, 270, 2)).assign(match_id=1))
        out[f"seed{seed}"] = {c: [None if np.isnan(v) else float(v) for v in o[c].astype(float)] for c in COLS}
    return out


def test_engine_outputs_match_golden_file():
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    got = synthetic_outputs()
    for key, cols in want.items():
        for c, vals in cols.items():
            a = np.array([np.nan if v is None else v for v in vals])
            b = np.array([np.nan if v is None else v for v in got[key][c]])
            np.testing.assert_allclose(b, a, rtol=1e-7, atol=1e-9, equal_nan=True, err_msg=f"{key}.{c}")


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(synthetic_outputs(), indent=0), encoding="utf-8")
    print("wrote", GOLDEN)
