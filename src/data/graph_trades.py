"""Fetch only pilot wallet-token edges, not the complete trade/label dataset.

The resulting Parquet files contain mint, wallet, ts, offset_s, restricted to
the first 300 seconds. Keep them separate from the full 24-hour trades/ table.
Downloads are pinned to one dataset revision and resume file by file.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

import duckdb
from huggingface_hub import HfApi

from src.config import HF_REPO, duck
from src.graph.propagate import EARLY_S, parse_day

STAMP = re.compile(r"_(\d{8}T\d{6})\.parquet$")


def files_covering(paths: list[str], start: int, end: int) -> list[str]:
    """Source filenames mark interval ends, rather than interval starts."""
    dated = []
    for path in paths:
        match = STAMP.search(path)
        if "/trade/" in path and match:
            ts = int(datetime.strptime(match[1], "%Y%m%dT%H%M%S").replace(
                tzinfo=timezone.utc).timestamp())
            dated.append((ts, path))
    chosen, previous = [], None
    for ts, path in sorted(dated):
        if ts > start and (previous is None or previous < end):
            chosen.append(path)
        previous = ts
    return chosen


def run(tokens: Path, out_dir: Path, start: str, end: str) -> None:
    s, e = parse_day(start), parse_day(end)
    if s >= e or not tokens.is_file():
        raise ValueError("Require start < end and an existing --tokens Parquet table.")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "download.json"
    edge_end = e + EARLY_S
    settings = {"tokens": str(tokens.resolve()), "start": start, "end_exclusive": end,
                "edge_end_exclusive": edge_end,
                "early_seconds": EARLY_S, "repo": HF_REPO}
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        if any(meta.get(k) != v for k, v in settings.items()):
            raise ValueError(f"Download settings differ from {manifest}; use another --out-dir.")
    else:
        if any(out_dir.glob("*.parquet")):
            raise ValueError("Use an empty --out-dir; existing trades have no download manifest.")
        api = HfApi()
        revision = api.dataset_info(HF_REPO).sha
        paths = [f.path for f in api.list_repo_tree(HF_REPO, repo_type="dataset",
                                                  revision=revision, recursive=True)]
        selected = files_covering(paths, s, edge_end)
        if not selected:
            raise ValueError("No source trade files cover the requested dates.")
        meta = {**settings, "revision": revision, "source_files": selected}
        manifest.write_text(json.dumps(meta, indent=2) + "\n")
    with duck(duckdb.connect()) as con:
        con.execute("INSTALL httpfs; LOAD httpfs;")
        con.execute("SET http_timeout=120000; SET http_retries=3;")
        con.execute("CREATE TEMP TABLE tokens AS SELECT mint, created_ts FROM read_parquet(?)",
                    [str(tokens)])
        for i, path in enumerate(meta["source_files"], 1):
            out = out_dir / Path(path).name
            if out.exists():
                print(f"[{i}/{len(meta['source_files'])}] cached {out.name}", flush=True)
                continue
            url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{meta['revision']}/{path}"
            started = time.monotonic()
            print(f"[{i}/{len(meta['source_files'])}] fetching {out.name}", flush=True)
            with TemporaryDirectory(prefix="download-", dir=out_dir) as work:
                tmp = Path(work) / "part.parquet"
                dest = str(tmp).replace("'", "''")
                con.execute(f"""
                    COPY (
                        SELECT t.mint, t.trade_user AS wallet,
                               epoch(t.block_time)::BIGINT AS ts,
                               (epoch(t.block_time)::BIGINT - c.created_ts)::INT AS offset_s
                        FROM read_parquet(?) t JOIN tokens c USING (mint)
                        WHERE epoch(t.block_time)::BIGINT >= ? AND epoch(t.block_time)::BIGINT < ?
                          AND epoch(t.block_time)::BIGINT - c.created_ts BETWEEN 0 AND ?
                    ) TO '{dest}' (FORMAT parquet, COMPRESSION zstd)
                """, [url, s, edge_end, EARLY_S])
                rows = con.execute("SELECT count(*) FROM read_parquet(?)", [str(tmp)]).fetchall()[0][0]
                tmp.rename(out)
            print(f"  {rows:,} early trades, {out.stat().st_size / 1e6:.1f} MB, "
                  f"{time.monotonic() - started:.0f}s", flush=True)
    print(f"Ready: {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--start", required=True, help="First edge day, including graph lookback")
    ap.add_argument("--end", required=True, help="Exclusive final token day; fetches a 300s trade tail")
    a = ap.parse_args()
    run(a.tokens, a.out_dir, a.start, a.end)


if __name__ == "__main__":
    main()
