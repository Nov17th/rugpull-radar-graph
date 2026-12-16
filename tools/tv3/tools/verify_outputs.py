"""Check physical copies of the published artifacts before content comparison."""
import hashlib,json,os
from pathlib import Path
m=json.loads((Path(__file__).resolve().parents[1]/"OUTPUT_SHA256.json").read_text())
for threads,records in m["cases"].items():
    root=Path(os.environ[f"TV3_CASE_{threads}"])
    for r in records:
        p=root/r["relative"]
        with p.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
        if (p.stat().st_size,sha)!=(r["bytes"],r["sha256"]):
            raise ValueError(f"{threads} threads: published copy differs: {r['relative']}")
    print(f"{threads} threads: verified {len(records)} published files")
