"""Every number the docs quote equals the JSON that code in this repo wrote, at the displayed precision.

README "Does it work?" bullets  <->  docs/validation/validation.json   (python -m expected_next_threat.validate)
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?%?")
ALLOWED = {"0.2", "1", "5", "16", "20"}     # "every 0.2 s", "more than 1 s", "five folds", "the other 16 matches", "20 matches"


def norm(tok):
    return tok.lstrip("+").rstrip("%")


def bullets(text, start, end):
    sec = text[text.index(start):text.index(end)]
    out = {}
    for line in sec.splitlines():
        m = re.match(r"- \*\*(.+?):?\*\*:?\s*(.*)", line)
        if m:
            out[m.group(1).rstrip(":")] = m.group(2)
    return out


def check(text, expected):
    """Every expected string appears in the text, and every number in the text is expected."""
    for e in expected:
        assert e in text, f"{e!r} not found in: {text[:120]}"
    have = {norm(t) for t in NUM.findall(text)}
    want = {norm(t) for e in expected for t in NUM.findall(e)} | ALLOWED
    stray = have - want
    assert not stray, f"numbers not backed by the JSON: {sorted(stray)} in: {text[:120]}"


def test_readme_matches_validation_json():
    rep = json.loads((ROOT / "docs" / "validation" / "validation.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    b = bullets(readme, "## Does it work?", "## Limits")
    r, a, c, d = rep["receiver"], rep["action"], rep["carry"], rep["danger"]
    sk = d["skillcorner"]
    ci = lambda g: f"[{g['ci95'][0]:.3f}, {g['ci95'][1]:.3f}]"
    check(b["Next receiver"], [f"{r['top1'] * 100:.1f}%", f"{r['chance_top1'] * 100:.1f}%", f"{r['mean_candidates']:.0f}",
                               f"{r['top3'] * 100:.1f}%", f"{r['ece_candidate']:.3f}"])
    check(b["Next action"], [f"{a['log_loss']:.3f}", f"{a['log_loss_location_only']:.3f}", f"{max(a['ece_by_class'].values()):.4f}"])
    check(b["Carry"], [f"{c['r2_forward']:.2f}", f"{c['r2_outward']:.2f}", f"{c['r2_forward_constant_velocity']:.2f}",
                       f"{c['r2_outward_constant_velocity']:.2f}"])
    e, t = d["engine_over_naive_tracking"], d["trend_over_engine"]
    check(b["Danger in the next 5 s"], [f"{d['auc']:.3f}", f"{d['ece']:.3f}", f"{e['gain']:+.3f}", ci(e), f"{t['gain']:+.3f}"])
    pv, po, both = (sk["possession_values"]["head_to_head_engine_minus_skillcorner"],
                    sk["causal_option_menu"]["head_to_head_engine_minus_skillcorner"], sk["both"]["engine_beyond_skillcorner"])
    key = next(k for k in b if k.startswith("Against SkillCorner"))
    # the prose around these numbers names three SkillCorner fields in backticks, which contain no digits
    check(b[key], [f"{pv['gain']:+.3f}", ci(pv), f"{po['gain']:+.3f}", ci(po), f"{both['gain']:+.3f}"])


def test_readme_limits_quote_the_top_danger_bin():
    rep = json.loads((ROOT / "docs" / "validation" / "validation.json").read_text(encoding="utf-8"))
    top = rep["danger"]["reliability"][-1]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"mean p {top['mean_p']:.3f}, n = {top['n']}) observes {top['observed']:.3f}" in readme
    gain = rep["danger"]["engine_over_naive_tracking"]["gain"]
    assert f"about +{gain:.2f} AUC" in readme
