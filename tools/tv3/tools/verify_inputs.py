"""Verify SHA-256 for known local inputs without machine-specific file paths."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ap=argparse.ArgumentParser()
ap.add_argument("--expected",type=Path,default=Path(__file__).resolve().parents[1]/"INPUT_SHA256.json")
opts=ap.parse_args()
expected=json.loads(opts.expected.read_text(encoding="utf-8-sig"))
roots={label:Path(os.environ[var]) for label,var in
       {"processed":"TV3_PROCESSED","quote":"TV3_QUOTE_DIR"}.items()}
for record in expected["files"]:
    path=roots[record["root"]]/record["relative"]
    if path.stat().st_size!=record["bytes"]:
        raise ValueError(f"input byte count differs: {record['relative']}")
    with path.open("rb") as f:
        actual=hashlib.file_digest(f,"sha256").hexdigest()
    if actual!=record["sha256"]:
        raise ValueError(f"input SHA-256 differs: {record['relative']}")
print(f"{len(expected['files'])} verified local files; upstream revision is unverified.")
