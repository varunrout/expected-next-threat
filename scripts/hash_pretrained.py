"""Write src/expected_next_threat/pretrained/hashes.json (SHA-256 of every pretrained file).

    python scripts/hash_pretrained.py

Run after scripts/train.py. The model .txt files are hashed byte for byte (a CRLF conversion corrupts them);
.json files are hashed with line endings normalised, because a Windows checkout may convert them.
tests/test_pretrained_integrity.py checks the files against this manifest.
"""
import hashlib
import json
from pathlib import Path

PRETRAINED = Path(__file__).resolve().parents[1] / "src" / "expected_next_threat" / "pretrained"


def digest(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    hashes = {p.name: digest(p) for p in sorted(PRETRAINED.iterdir()) if p.is_file() and p.name != "hashes.json"}
    (PRETRAINED / "hashes.json").write_text(json.dumps(hashes, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(hashes, indent=1))
