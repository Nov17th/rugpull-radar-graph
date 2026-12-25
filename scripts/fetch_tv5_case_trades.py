"""Project the pinned public Pump.fun trade files to TV4 early graph edges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import duckdb

from scripts import run_tv5_official as tv5
from scripts.build_tv5_kibana_data import REVISION

REPO = "Slinky21/Pumpfun_v2_dataset"
CASE_START = 1787686023
CASE_END = 1787851168


def fetch(path, out, tokens, lo, hi, httpfs):
    target = out / Path(path).name
    if target.exists():
        return target.name
    with TemporaryDirectory(prefix="case-source-", dir=out) as folder:
        raw = Path(folder) / "source.parquet"
        edges = Path(folder) / "edges.parquet"
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"
        src = url if httpfs else str(raw)
        if not httpfs:
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                            "--retry", "3", "--connect-timeout", "20", "--max-time", "900",
                            "--output", str(raw), url], check=True)
        with duckdb.connect(config={"threads": 2, "memory_limit": "500MB"}) as db:
            db.execute("SET TimeZone='UTC'")
            if httpfs:
                extension = str(httpfs.resolve()).replace("'", "''")
                db.execute(f"LOAD '{extension}'; SET http_timeout=60; SET enable_http_metadata_cache=true;")
            src_sql = src.replace("'", "''")
            tokens_sql = str(tokens).replace("'", "''")
            edges_sql = str(edges).replace("'", "''")
            db.execute(f"""
                COPY (
                  SELECT p.mint, p.trade_user AS wallet, min(epoch(p.block_time)::BIGINT) AS ts,
                         min(epoch(p.block_time)::BIGINT - c.created_ts)::INT AS offset_s
                  FROM read_parquet('{src_sql}') p JOIN read_parquet('{tokens_sql}') c USING (mint)
                  WHERE c.created_ts BETWEEN ? - 300 AND ?
                    AND p.block_time >= to_timestamp(?) AND p.block_time < to_timestamp(?)
                    AND epoch(p.block_time)::BIGINT - c.created_ts BETWEEN 0 AND 300
                    AND p.trade_user IS NOT NULL
                  GROUP BY 1, 2
                ) TO '{edges_sql}' (FORMAT parquet, COMPRESSION zstd)
            """, [lo, hi, lo, hi])
        edges.rename(target)
    print(f"{target.name}: {target.stat().st_size / 1e6:.1f} MB projected", flush=True)
    return target.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--httpfs", type=Path, help="Optional matching DuckDB HTTPFS extension for ranged reads")
    args = parser.parse_args()
    tv5.upstream_code()
    from src.data.graph_trades import files_covering

    if args.catalog:
        catalog = json.loads(args.catalog.read_text())
    else:
        with urlopen(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}", timeout=30) as r:
            catalog = json.load(r)
    if catalog["sha"] != REVISION:
        raise ValueError("The trade catalog does not match the pinned revision")
    lo = CASE_START - CASE_START % 3600 - 7 * 86400 - 300
    hi = CASE_END + 301
    paths = files_covering([row["rfilename"] for row in catalog["siblings"]], lo, hi)
    if not paths:
        raise ValueError("Pinned dataset has no trade files for the case window")
    args.out.mkdir(parents=True, exist_ok=True)
    tokens = tv5.PROC / "dev/tokens.parquet"
    print(f"Projecting {len(paths)} source files", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        names = list(pool.map(lambda path: fetch(path, args.out, tokens, lo, hi, args.httpfs), paths))
    tv5.write_json(args.out / "download.json", {"repo": REPO, "revision": REVISION, "lo": lo, "hi": hi,
                                               "source_files": paths, "edge_files": names})


if __name__ == "__main__":
    main()
