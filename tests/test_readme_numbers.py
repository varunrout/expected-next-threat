"""The README's section 3 figures are pinned to what the README says, and
docs/validation/validation.json, which `python -m expected_next_threat.validate` writes, agrees with them to
the displayed precision, give or take one unit in the last digit (the README says the last digit can move with
library versions). The test does not pin run-specific figures: if a rerun moves a number by more than one last
digit, either the README or the claim has to change.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?%?")


# (README text, JSON path, scale, decimals); every text must appear in section 3 of the README
CLAIMS = [
    ("48.6%", "receiver.top1", 100, 1),
    ("11.0%", "receiver.chance_top1", 100, 1),
    ("81.7%", "receiver.top3", 100, 1),
    ("0.748", "action.log_loss", 1, 3),
    ("0.889", "action.log_loss_location_only", 1, 3),
    ("0.91", "carry.r2_forward", 1, 2),
    ("0.90", "carry.r2_outward", 1, 2),
    ("0.69", "carry.r2_forward_constant_velocity", 1, 2),
    ("0.63", "carry.r2_outward_constant_velocity", 1, 2),
    ("0.930", "danger.auc", 1, 3),
    ("0.002", "danger.ece", 1, 3),
    ("0.010", "danger.engine_over_naive_tracking.gain", 1, 3),
    ("0.008 to 0.012", "danger.engine_over_naive_tracking.ci95", 1, 3),
    ("0.008 AUC (95% CI", "danger.skillcorner.both.engine_beyond_skillcorner.gain", 1, 3),
    ("0.006 to 0.011", "danger.skillcorner.both.engine_beyond_skillcorner.ci95", 1, 3),
]
TREND = "0.002 to 0.003"      # "Its recent trend adds a further 0.002 to 0.003."
ALLOWED = {"2", "3", "0.2", "1", "5", "20", "95", "12", "8"}


def get(rep, path):
    for k in path.split("."):
        rep = rep[k]
    return rep


def section(text):
    return text[text.index("## 3."):text.index("## 4.")]


def close(readme_value, json_value, scale, dec):
    return abs(float(readme_value) - json_value * scale) <= 1.0001 * 10 ** -dec


def load():
    rep = json.loads((ROOT / "docs" / "validation" / "validation.json").read_text(encoding="utf-8"))
    return rep, section((ROOT / "README.md").read_text(encoding="utf-8"))


def test_readme_numbers_agree_with_validation_json():
    rep, sec = load()
    for text, path, scale, dec in CLAIMS:
        assert text in sec, f"{text!r} is no longer in section 3 of the README"
        node = get(rep, path)
        vals = re.findall(r"\d+\.\d+", text)
        want = list(node) if isinstance(node, list) else [node]
        assert len(vals) == len(want), (text, vals, want)
        for v, w in zip(vals, want):
            assert close(v, w, scale, dec), f"README says {text!r}, validation.json has {w * scale:.{dec}f} at {path}"


def test_readme_trend_range_brackets_the_json_gain():
    rep, sec = load()
    assert TREND in sec
    assert 0.002 - 0.001 <= rep["danger"]["trend_over_engine"]["gain"] <= 0.003 + 0.001


def test_every_number_in_section_3_is_pinned():
    _, sec = load()
    sec = re.sub(r"!\[.*?\]\(.*?\)", "", sec)
    pinned = {t for text, *_ in CLAIMS for t in NUM.findall(text)} | set(NUM.findall(TREND)) | ALLOWED
    have = {t.lstrip("+").rstrip("%") for t in NUM.findall(sec)}
    stray = have - {t.rstrip("%") for t in pinned}
    assert not stray, f"unpinned numbers {sorted(stray)} in section 3"
