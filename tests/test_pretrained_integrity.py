"""The shipped model files are byte-for-byte what was trained. A CRLF conversion (for example a Windows
checkout without the .gitattributes rule) corrupts LightGBM text models, and this catches it."""
import hashlib
import json

import pytest

from expected_next_threat.engine import PRETRAINED, NextThreatEngine

MANIFEST = PRETRAINED / "hashes.json"


def _digest(path):
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def test_manifest_covers_every_pretrained_file():
    files = {p.name for p in PRETRAINED.iterdir() if p.is_file() and p.name != "hashes.json"}
    assert set(json.loads(MANIFEST.read_text(encoding="utf-8"))) == files


@pytest.mark.parametrize("name", sorted(json.loads(MANIFEST.read_text(encoding="utf-8"))) if MANIFEST.exists() else [])
def test_pretrained_file_matches_its_hash(name):
    want = json.loads(MANIFEST.read_text(encoding="utf-8"))[name]
    assert _digest(PRETRAINED / name) == want, f"{name} changed (line endings?)"


def test_models_have_no_carriage_returns():
    for p in PRETRAINED.glob("*.txt"):
        assert b"\r" not in p.read_bytes(), p.name


def test_pretrained_engine_loads():
    eng = NextThreatEngine.pretrained()
    assert eng.danger is not None and eng.shot_calibrator.x is not None
