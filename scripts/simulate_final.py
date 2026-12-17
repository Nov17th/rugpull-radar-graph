"""Rehearse the 22 Dec final-test procedure on the development test set, and check it gives the same numbers.

1. Copy the development test days of data/processed/<src>/ to data/processed/<src>_simfinal/ and separate the
   labels with scripts/split_final_labels.py, exactly as for the final test set.
2. Score that table with the models saved by the development run (src.models.gbt --load, src.models.rule
   --final), so nothing is retrained.
3. Evaluate it with --split final (labels joined from labels_final.parquet) and compare every metric with the
   normal evaluation of the development test set. They must be identical.

Run the development models first, e.g.
    PROC_OUT=dev python -m src.models.rule --tag dev
    PROC_OUT=dev python -m src.models.gbt --tag dev
then
    python scripts/simulate_final.py --src dev --tag dev
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import CHECKPOINTS, EXPERIMENTS, PROC, SPLITS  # noqa: E402
from src.data.hf_files import parse_day  # noqa: E402


def run(env_out: str, *args: str) -> None:
    cmd = [sys.executable, "-u", *args]
    print("$ PROC_OUT=" + env_out, " ".join(args), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, "PROC_OUT": env_out})


def build(src: Path, dst: Path, lo: float, hi: float) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    tok = pq.read_table(src / "tokens.parquet")
    keep = pc.and_(pc.greater_equal(tok["created_ts"], lo), pc.less(tok["created_ts"], hi))
    tok = tok.filter(keep)
    pq.write_table(tok, dst / "tokens.parquet")
    mints = tok["mint"]
    for f in sorted(src.glob("*.parquet")):
        if f.name in ("tokens.parquet", "labels_final.parquet"):
            continue
        t = pq.read_table(f)
        pq.write_table(t.filter(pc.is_in(t["mint"], value_set=mints)), dst / f.name)
    subprocess.run([sys.executable, "scripts/split_final_labels.py", dst.name], cwd=ROOT, check=True)


def flat(d: dict, prefix="") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}/"))
        elif isinstance(v, (int, float)):
            out[f"{prefix}{k}"] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="development table folder under data/processed/")
    ap.add_argument("--tag", required=True, help="tag of the development predictions")
    ap.add_argument("--models", nargs="+", default=["rule_floor", "gbt_baseline"])
    ap.add_argument("--checkpoints", nargs="+", default=[str(t) for t in CHECKPOINTS])
    a = ap.parse_args()
    test = SPLITS["test"]
    sim = f"{a.src}_simfinal"
    build(PROC / a.src, PROC / sim, parse_day(test[0]).timestamp(), parse_day(test[1]).timestamp())
    ck = ["--checkpoints", *a.checkpoints]
    for m in a.models:
        if m == "rule_floor":
            run(sim, "-m", "src.models.rule", "--tag", f"{a.tag}_sim", "--final", "--score", *test,
                "--val-from", f"rule_floor_{a.tag}", *ck)
        elif m == "gbt_baseline":
            run(sim, "-m", "src.models.gbt", "--load", f"gbt_baseline_{a.tag}", "--tag", f"{a.tag}_sim",
                "--score", *test, *ck)
        else:
            sys.exit(f"{m}: add its scoring command here")
    common = ["-m", "src.evaluate", "--models", *a.models, *ck]
    run(a.src, *common, "--tag", a.tag, "--split", "test", "--suffix", "_simref")
    run(sim, *common, "--tag", f"{a.tag}_sim", "--split", "final",
        "--labels", str(PROC / sim / "labels_final.parquet"), "--suffix", "_simfinal")
    ref = flat(json.loads((EXPERIMENTS / f"eval_{a.tag}_simref.json").read_text())["models"])
    got = flat(json.loads((EXPERIMENTS / f"eval_{a.tag}_sim_simfinal.json").read_text())["models"])
    same = lambda x, y: (math.isnan(x) and math.isnan(y)) or abs(x - y) <= 1e-12
    bad = sorted(k for k in ref.keys() | got.keys() if k not in ref or k not in got or not same(ref[k], got[k]))
    if bad:
        print(f"MISMATCH in {len(bad)} values, e.g.:")
        for k in bad[:20]:
            print(f"  {k}: test {ref.get(k)} vs final mode {got.get(k)}")
        sys.exit(1)
    print(f"OK: the final-mode evaluation reproduces all {len(ref)} values of the development test evaluation.")


if __name__ == "__main__":
    main()
