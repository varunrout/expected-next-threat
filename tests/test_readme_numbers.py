"""The README's "Does it work?" figures are pinned to what the README says (the text of commit d4d8cde), and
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
ALLOWED = {"0.2", "1", "5", "16", "20"}     # "every 0.2 s", "more than 1 s", "five folds", "the other 16 matches", "20 matches"


def get(rep, path):
    if path == "action.max_ece_by_class":
        return max(rep["action"]["ece_by_class"].values())
    for k in path.split("."):
        rep = rep[k]
    return rep


# (bullet, README text, JSON path, scale, decimals); a path ending in "ci95" is checked on both bounds
CLAIMS = [
    ("Next receiver", "48.6%", "receiver.top1", 100, 1),
    ("Next receiver", "11.0%", "receiver.chance_top1", 100, 1),
    ("Next receiver", "81.7%", "receiver.top3", 100, 1),
    ("Next receiver", "0.004", "receiver.ece_candidate", 1, 3),
    ("Next receiver", "about 9", "receiver.mean_candidates", 1, 0),
    ("Next action", "0.748", "action.log_loss", 1, 3),
    ("Next action", "0.889", "action.log_loss_location_only", 1, 3),
    ("Next action", "0.0165", "action.max_ece_by_class", 1, 4),
    ("Carry", "0.91", "carry.r2_forward", 1, 2),
    ("Carry", "0.90", "carry.r2_outward", 1, 2),
    ("Carry", "0.69", "carry.r2_forward_constant_velocity", 1, 2),
    ("Carry", "0.63", "carry.r2_outward_constant_velocity", 1, 2),
    ("Danger in the next 5 s", "0.930", "danger.auc", 1, 3),
    ("Danger in the next 5 s", "0.002", "danger.ece", 1, 3),
    ("Danger in the next 5 s", "+0.010", "danger.engine_over_naive_tracking.gain", 1, 3),
    ("Danger in the next 5 s", "[0.008, 0.012]", "danger.engine_over_naive_tracking.ci95", 1, 3),
    ("Against SkillCorner", "+0.008 [0.004, 0.013]", "danger.skillcorner.possession_values.head_to_head_engine_minus_skillcorner", 1, 3),
    ("Against SkillCorner", "+0.008 [0.005, 0.011]", "danger.skillcorner.causal_option_menu.head_to_head_engine_minus_skillcorner", 1, 3),
    ("Against SkillCorner", "adds +0.008 beyond both", "danger.skillcorner.both.engine_beyond_skillcorner", 1, 3),
]


def bullets(text, start, end):
    sec = text[text.index(start):text.index(end)]
    out = {}
    for line in sec.splitlines():
        m = re.match(r"- \*\*(.+?):?\*\*:?\s*(.*)", line)
        if m:
            out[m.group(1).rstrip(":")] = m.group(2)
    return out


def bullet(b, name):
    return next(v for k, v in b.items() if k.startswith(name))


TREND = "+0.002 to +0.003"      # "its trend adds a further +0.002 to +0.003"


def close(readme_value, json_value, scale, dec):
    return abs(float(readme_value) - json_value * scale) <= 1.0001 * 10 ** -dec


def test_readme_says_what_d4d8cde_said_and_the_json_agrees():
    rep = json.loads((ROOT / "docs" / "validation" / "validation.json").read_text(encoding="utf-8"))
    b = bullets((ROOT / "README.md").read_text(encoding="utf-8"), "## Does it work?", "## Limits")
    for name, text, path, scale, dec in CLAIMS:
        assert text in bullet(b, name), f"{text!r} is no longer in the README bullet {name!r}"
        node = get(rep, path)
        if isinstance(node, dict):               # {gain, ci95}: "+g [lo, hi]" or "adds +g", or "[lo, hi]" alone
            vals = re.findall(r"[+-]?\d+\.\d+", text)
            want = ([node["gain"]] if text.startswith(("+", "adds")) else []) + (list(node["ci95"]) if "[" in text else [])
        elif isinstance(node, list):
            vals, want = re.findall(r"[+-]?\d+\.\d+", text), list(node)
        else:
            vals, want = [re.search(r"\d+(?:\.\d+)?", text).group()], [node]
        assert len(vals) == len(want), (text, vals, want)
        for v, w in zip(vals, want):
            assert close(v, w, scale, dec), f"README says {text!r}, validation.json has {w * scale:.{dec}f} at {path}"


def test_readme_trend_range_brackets_the_json_gain():
    rep = json.loads((ROOT / "docs" / "validation" / "validation.json").read_text(encoding="utf-8"))
    b = bullets((ROOT / "README.md").read_text(encoding="utf-8"), "## Does it work?", "## Limits")
    assert TREND in bullet(b, "Danger in the next 5 s")
    assert 0.002 - 0.001 <= rep["danger"]["trend_over_engine"]["gain"] <= 0.003 + 0.001


def test_every_number_in_the_bullets_is_one_of_the_pinned_claims():
    b = bullets((ROOT / "README.md").read_text(encoding="utf-8"), "## Does it work?", "## Limits")
    pinned = {t.lstrip("+").rstrip("%") for _, text, *_ in CLAIMS for t in NUM.findall(text)} | ALLOWED | {t.lstrip("+") for t in NUM.findall(TREND)}
    for name, text in b.items():
        have = {t.lstrip("+").rstrip("%") for t in NUM.findall(text)}
        stray = have - pinned
        assert not stray, f"unpinned numbers {sorted(stray)} in bullet {name!r}: {text[:100]}"
