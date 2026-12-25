"""Resume the Web Mining content crawl for the shared dev and final release.

Run from the repository root with `python -m scripts.crawl_official_metadata run`.
Use `export` to snapshot the current cache and write the feature and coverage tables.
"""

import argparse
import fcntl
import hashlib
import json
import shutil
import sqlite3
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from src.config import CHECKPOINTS, FINAL, PROC, ROOT, SPLITS, duck
from src.data.crawl_metadata import HOST_GROUPS, SIGNALS, crawl_uri, flags_for, host_group, load_sample
from src.data.hf_files import parse_day
from src.data.metadata_http import (
    PILOT_IPFS_GATEWAYS, PublicJsonClient, inline_json, normalized_ipfs_path, routes,
)

SETS = {"dev": {"train": SPLITS["train"], "validation": SPLITS["val"]}, "final": {"final": FINAL["test"]}}
GRAPH_SUFFIX = "_mature_l2_exclude"
STATE = PROC / "tv5_official_metadata"
PILOT = PROC / "pilot_l2_s01"
FLAGS = [f"content_has_{signal}" for signal in SIGNALS]
FOUREVERLAND = "ipfs.4everland.io"


def state_db() -> sqlite3.Connection:
    db = sqlite3.connect(STATE / "progress.sqlite3", timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""
        CREATE TABLE IF NOT EXISTS results (
            cid_path TEXT PRIMARY KEY, status TEXT NOT NULL, flags TEXT,
            observed_ts REAL, attempts TEXT NOT NULL
        )
    """)
    return db


def graph_name(checkpoint: int) -> str:
    return f"graph_feats_{checkpoint}s_k1{GRAPH_SUFFIX}.parquet"


def verify_graphs(graph_root: Path) -> None:
    manifest = json.loads((graph_root / "MANIFEST.json").read_text())
    if manifest["data_release"] != "shared_dev_final_20261223":
        raise ValueError("Unexpected TV4 graph release")
    expected = {f"{bundle}/{graph_name(t)}" for bundle in SETS for t in CHECKPOINTS}
    if {row["file"] for row in manifest["files"]} != expected:
        raise ValueError("Unexpected TV4 graph file list")
    for row in manifest["files"]:
        path = graph_root / row["file"]
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        footer = pq.read_metadata(path)
        if (digest, footer.num_rows, footer.num_columns) != (row["sha256"], row["rows"], row["columns"]):
            raise ValueError(f"TV4 manifest mismatch: {path}")
    for file in expected:
        source = (graph_root / file).resolve(strict=True)
        destination = PROC / file
        if not destination.exists():
            destination.symlink_to(source)
        elif not destination.samefile(source):
            with destination.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != next(row["sha256"] for row in manifest["files"] if row["file"] == file):
                raise ValueError(f"An existing graph feature file differs from the shared release: {destination}")


def pilot_records() -> list[tuple]:
    bundles = [PILOT, *(PILOT / name / "crawl" for name in (
        "validation_metadata_tv5", "train_validation_metadata_tv5",
    ))]
    with duck(duckdb.connect()) as con:
        records = {}
        for bundle in bundles:
            audit = bundle / "metadata_crawl/sample.parquet"
            if not audit.is_file():
                continue
            rows = con.execute(f"""
                SELECT t.uri, a.observed_ts, {', '.join('f.' + col for col in FLAGS)}
                FROM read_parquet(?) a
                JOIN read_parquet(?) f USING (mint)
                JOIN read_parquet(?) t USING (mint)
                WHERE a.basis = 'ipfs_cid' AND a.eligible_0s AND f.content_metadata_available = 1
            """, [str(audit), str(bundle / "content_feats_0s.parquet"), str(PILOT / "tokens.parquet")])
            for uri, observed, *values in rows.fetchall():
                key = normalized_ipfs_path(routes(uri.strip())[1])
                if not key or any(value not in (0, 1) for value in values):
                    raise ValueError("Invalid pilot cache row")
                payload = json.dumps(dict(zip(SIGNALS, map(int, values))))
                if key in records and records[key][2] != payload:
                    raise ValueError(f"Conflicting pilot cache metadata for {key}")
                records[key] = (key, "reused", payload, observed, "{}")
    return list(records.values())


def uri_fields(uri: str) -> tuple:
    origin, path, _ = routes(uri)
    group = host_group(origin, path)
    inline = flags_for(inline_json(uri)) if group == "inline" else None
    return uri, normalized_ipfs_path(path), path, group, json.dumps(inline) if inline is not None else None


def eligible_table(con: duckdb.DuckDBPyConnection, bundle: str, graph_root: Path) -> pd.DataFrame:
    fields = []
    params = []
    for split, (lo, hi) in SETS[bundle].items():
        fields.append("WHEN f.created_ts >= ? AND f.created_ts < ? THEN ?")
        params.extend([int(parse_day(lo).timestamp()), int(parse_day(hi).timestamp()), split])
    chunks = []
    for t in CHECKPOINTS:
        paths = [str(PROC / bundle / f"features_{t}s.parquet"), str(graph_root / bundle / graph_name(t))]
        chunk = con.execute(f"""
            SELECT f.mint, {t} AS checkpoint_s, f.created_ts, CASE {' '.join(fields)} END AS split
            FROM read_parquet(?) f JOIN read_parquet(?) g USING (mint)
            WHERE f.open_t = 1 AND NOT f.exclude AND split IS NOT NULL
        """, params + paths).df()
        if not chunk.mint.is_unique:
            raise ValueError(f"Duplicate mint in the {bundle} model cohort at {t}s")
        if set(chunk.split) != set(SETS[bundle]):
            raise ValueError(f"Missing {bundle} model cohort at {t}s")
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


def prepare(graph_root: Path) -> None:
    if (STATE / "queue.parquet").is_file():
        if any(not (PROC / bundle / graph_name(t)).is_file() for bundle in SETS for t in CHECKPOINTS):
            verify_graphs(graph_root)
        return
    verify_graphs(graph_root)
    STATE.mkdir(parents=True, exist_ok=True)
    with closing(state_db()) as db, db:
        old = pilot_records()
        db.executemany("INSERT OR IGNORE INTO results VALUES (?, ?, ?, ?, ?)", old)
    print(f"Loaded {len(old):,} distinct pilot CID/path entries", flush=True)
    with duck(duckdb.connect()) as con, TemporaryDirectory(dir=STATE) as temp:
        stage = Path(temp)
        for bundle in SETS:
            path = PROC / bundle / "tokens.parquet"
            start, stop = con.execute("SELECT min(created_ts), max(created_ts) FROM read_parquet(?)", [str(path)]).fetchone()
            tokens = load_sample(path, start, stop + 1, None, 0)
            if not tokens.mint.is_unique or len(tokens) != pq.read_metadata(path).num_rows:
                raise ValueError(f"Invalid official {bundle} tokens")
            uri_map = pd.DataFrame.from_records(
                map(uri_fields, tokens.uri.unique()), columns=["uri", "cid_path", "route", "host_group", "inline_flags"],
            )
            tokens = tokens.merge(uri_map, on="uri", validate="many_to_one").drop(columns="uri")
            cohort = eligible_table(con, bundle, graph_root).merge(
                tokens[["mint", "created_ts"]], on=["mint", "created_ts"], how="left", indicator=True, validate="many_to_one",
            )
            if not cohort._merge.eq("both").all():
                raise ValueError(f"Graph-linked {bundle} features and official tokens disagree")
            tokens.to_parquet(stage / f"{bundle}_tokens.parquet", index=False)
            cohort.drop(columns=["created_ts", "_merge"]).to_parquet(stage / f"{bundle}_cohorts.parquet", index=False)
            print(f"Prepared {bundle}: {len(tokens):,} tokens", flush=True)

        # Start with keys that cover the most mints in each cohort, interleaving cohorts by rank.
        # Also queue the rest of dev/final (including history) after the three scoring cohorts.
        con.execute("""
            COPY (
                WITH tokens AS (SELECT * FROM read_parquet($tokens)),
                cohorts AS (SELECT DISTINCT mint, split FROM read_parquet($cohorts)),
                rank_by_split AS (
                    SELECT cid_path, row_number() OVER (PARTITION BY split ORDER BY count(*) DESC, md5(cid_path)) AS priority
                    FROM tokens JOIN cohorts USING (mint) WHERE cid_path <> '' GROUP BY split, cid_path
                ), priority AS (SELECT cid_path, min(priority) AS priority FROM rank_by_split GROUP BY cid_path)
                SELECT cid_path, min(route) AS route, priority, count(*) AS tokens
                FROM tokens LEFT JOIN priority USING (cid_path) WHERE cid_path <> ''
                GROUP BY cid_path, priority ORDER BY priority NULLS LAST, tokens DESC, md5(cid_path)
            ) TO $queue (FORMAT PARQUET)
        """, {"tokens": sorted(map(str, stage.glob("*_tokens.parquet"))),
                "cohorts": sorted(map(str, stage.glob("*_cohorts.parquet"))), "queue": str(stage / "queue.parquet")})
        for path in sorted(stage.iterdir()):
            path.replace(STATE / path.name)
    print(f"Queued {pq.read_metadata(STATE / 'queue.parquet').num_rows:,} unique CID/path pairs before cache reuse", flush=True)


def export() -> None:
    with closing(state_db()) as db:
        result = pd.read_sql_query("SELECT cid_path, status, flags FROM results", db)
    totals = []
    with TemporaryDirectory(dir=STATE) as temp:
        stage = Path(temp)
        metadata = result.loc[result["flags"].notna(), ["cid_path", "status", "flags"]]
        for bundle in SETS:
            tokens = pd.read_parquet(STATE / f"{bundle}_tokens.parquet").merge(
                metadata, on="cid_path", how="left", validate="many_to_one",
            )
            provenance = tokens.status.mask(tokens.inline_flags.notna(), "inline")
            payloads = tokens.inline_flags.combine_first(tokens["flags"])
            features = tokens[["mint", "content_name_template_matches_24h"]].copy()
            features["content_metadata_available"] = payloads.notna().astype("int8")
            decoded = {payload: json.loads(payload) for payload in payloads.dropna().unique()}
            for signal in SIGNALS:
                features["content_has_" + signal] = payloads.map({s: p[signal] for s, p in decoded.items()}).astype(float)
            for family in HOST_GROUPS:
                features["content_host_" + family] = tokens.host_group.eq(family).astype("int8")
            if not features.mint.is_unique or len(features.columns) != 15:
                raise ValueError(f"Unexpected {bundle} content feature schema")
            cohort = pd.read_parquet(STATE / f"{bundle}_cohorts.parquet").merge(
                tokens[["mint", "cid_path"]].assign(source=provenance, available=features.content_metadata_available),
                validate="many_to_one", on="mint",
            )
            cohort["cid_status"] = cohort.cid_path.map(result.set_index("cid_path").status)
            for (split, t), group in cohort.groupby(["split", "checkpoint_s"], sort=False):
                available = int(group.available.sum())
                counts = group.source.value_counts()
                totals.append(dict(split=split, checkpoint_s=t, eligible_tokens=len(group), metadata_tokens=available,
                                   coverage_pct=100 * available / len(group), reused=int(counts.get("reused", 0)),
                                   fetched=int(counts.get("fetched", 0)), inline=int(counts.get("inline", 0)),
                                   ipfs_failed=int(group.cid_status.eq("failed").sum()),
                                   ipfs_pending=int((group.cid_path.ne("") & group.cid_status.isna()).sum())))
            # CID-locked and inline payloads are visible at creation, so all four snapshots have the same content rows.
            path = stage / f"{bundle}.parquet"
            features.to_parquet(path, index=False)
            for t in CHECKPOINTS:
                output = PROC / bundle / f"content_feats_{t}s.parquet"
                pending = output.with_suffix(".parquet.tmp")
                shutil.copyfile(path, pending)
                pending.replace(output)
        coverage = pd.DataFrame(totals)
        coverage["split"] = pd.Categorical(coverage.split, ["train", "validation", "final"], ordered=True)
        coverage = coverage.sort_values(["split", "checkpoint_s"])
        coverage.to_csv(stage / "coverage.csv", index=False, float_format="%.6f")
        (stage / "coverage.csv").replace(STATE / "coverage.csv")
        queue = pd.read_parquet(STATE / "queue.parquet", columns=["cid_path", "priority"])
        queue["status"] = queue.cid_path.map(result.set_index("cid_path").status).fillna("pending")
        progress = {"exported_at": datetime.now(timezone.utc).isoformat(),
                    "all_keys": dict(Counter(queue.status)),
                    "scoring_cohort_keys": dict(Counter(queue.loc[queue.priority.notna(), "status"]))}
        (stage / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
        (stage / "progress.json").replace(STATE / "progress.json")
    print(coverage.to_string(index=False), flush=True)
    print(json.dumps(progress), flush=True)


def crawl(workers: int, limit: int | None, snapshot_seconds: int, gateways: tuple[str, ...], scoring_only: bool,
          fast_4everland: bool, excluded_shard: Path | None = None) -> None:
    # The published 4EVERLAND public cap is 300 requests/minute. Keep a margin for a shared service.
    client = PublicJsonClient(timeout=6, interval=0.55, host_intervals={FOUREVERLAND: 0.25} if fast_4everland else None)
    with closing(state_db()) as db:
        done = {row[0] for row in db.execute("SELECT cid_path FROM results")}
        filters = [("priority", ">", 0)] if scoring_only else None
        queue = pd.read_parquet(STATE / "queue.parquet", columns=["cid_path", "route"], filters=filters)
        queue = queue.loc[~queue.cid_path.isin(done)]
        if excluded_shard is not None:
            assigned = pd.read_parquet(excluded_shard, columns=["cid_path"])
            queue = queue.loc[~queue.cid_path.isin(assigned.cid_path)]
        if limit is not None:
            queue = queue.head(limit)
        scope = "train, validation and final" if scoring_only else "all official tokens"
        print(f"Crawling {len(queue):,} uncached CID/path pairs for {scope}, {workers} workers, "
              f"gateways: {', '.join(gateways)}", flush=True)

        def fetch(index, key, path):
            with client.lock:
                available = tuple(host for host in gateways if host not in client.rate_limited)
            if not available:
                return None
            slots = available + ((FOUREVERLAND,) if fast_4everland and FOUREVERLAND in available else ())
            primary = slots[index % len(slots)]
            ordered = (primary, *(host for host in available if host != primary))
            result = crawl_uri(f"ipfs://{path}", client, ipfs_gateways=ordered)
            attempted = Counter(f"{item['endpoint']}:{item['status']}:{item['http_status']}" for item in result.attempts)
            payload = json.dumps(result.flags) if result.basis == "ipfs_cid" else None
            # A blocked gateway hasn't checked a key. Keep it eligible for a later run.
            if not payload and (len(available) < len(gateways) or not result.attempts or any(
                item["http_status"] == 429 or item["status"] == "rate_limit_skipped" for item in result.attempts
            )):
                return None
            return key, "fetched" if payload else "failed", payload, result.observed_ts, json.dumps(attempted)

        last_export = start = time.monotonic()
        completed = recovered = handled = since_commit = 0
        rows = []
        work = enumerate(queue.itertuples(index=False))

        def submit(pool, count):
            return {pool.submit(fetch, index, row.cid_path, row.route) for index, row in islice(work, count)}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = submit(pool, workers * 2)
            try:
                while futures:
                    ready, futures = wait(futures, return_when=FIRST_COMPLETED)
                    for future in ready:
                        if (row := future.result()) is not None:
                            rows.append(row)
                    since_commit += len(ready)
                    futures.update(submit(pool, len(ready)))
                    if since_commit < 150 and futures:
                        continue
                    with db:
                        db.executemany("INSERT OR IGNORE INTO results VALUES (?, ?, ?, ?, ?)", rows)
                    completed += len(rows)
                    recovered += sum(row[1] == "fetched" for row in rows)
                    handled += since_commit
                    gateway_unavailable = len(rows) < since_commit / 2 or (len(rows) >= 100 and not recovered)
                    rows.clear()
                    since_commit = 0
                    print(f"[{(time.monotonic() - start):.0f}s] {completed:,} processed, {recovered:,} recovered; "
                          f"{handled:,} handled", flush=True)
                    if time.monotonic() - last_export >= snapshot_seconds:
                        export()
                        last_export = time.monotonic()
                    if gateway_unavailable:
                        print(f"Paused for gateway availability. Rate-limited gateways: {sorted(client.rate_limited)}", flush=True)
                        break
            finally:
                for future in futures:
                    future.cancel()
                with db:
                    db.executemany("INSERT OR IGNORE INTO results VALUES (?, ?, ?, ?, ?)", rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("prepare", "run", "export"))
    ap.add_argument("--graph-root", type=Path, default=ROOT.parent / "TV4_graph_feats_SHARED_DEV_FINAL_l2_k1")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--snapshot-seconds", type=int, default=600)
    ap.add_argument("--scoring-only", action="store_true", help="crawl token cohorts used in the coverage report first")
    ap.add_argument("--gateways", type=str, nargs="+", choices=PILOT_IPFS_GATEWAYS, default=PILOT_IPFS_GATEWAYS)
    ap.add_argument("--fast-4everland", action="store_true", help="send more requests to 4EVERLAND, capped at 240/minute")
    ap.add_argument("--windows-shard", type=Path, help="read the CID/path keys currently assigned to Windows")
    ap.add_argument("--windows-completion", type=Path, help="marker written after Windows reports the full shard")
    args = ap.parse_args()
    if not 1 <= args.workers <= 48 or args.snapshot_seconds < 1 or (args.limit is not None and args.limit < 1):
        ap.error("use 1–48 workers, a positive snapshot interval and a positive limit if supplied")
    if len(set(args.gateways)) != len(args.gateways):
        ap.error("select each gateway once")
    if args.fast_4everland and FOUREVERLAND not in args.gateways:
        ap.error("--fast-4everland requires the 4EVERLAND gateway")
    if (args.windows_shard is None) != (args.windows_completion is None):
        ap.error("pass both --windows-shard and --windows-completion")
    if args.windows_shard is not None and (args.command != "run" or args.limit is not None):
        ap.error("the Windows shard requires an unbounded run")
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error(f"the shared crawl is already using {STATE}")
        prepare(args.graph_root)
        if args.command == "run":
            try:
                crawl(args.workers, args.limit, args.snapshot_seconds, tuple(args.gateways), args.scoring_only,
                      args.fast_4everland, args.windows_shard)
                if args.windows_completion is not None:
                    print("Waiting for Windows cache before retrying misses", flush=True)
                    while not args.windows_completion.is_file():
                        export()
                        time.sleep(args.snapshot_seconds)
                    crawl(args.workers, None, args.snapshot_seconds, tuple(args.gateways), args.scoring_only,
                          args.fast_4everland)
            except KeyboardInterrupt:
                print("Crawler stopped for restart after saving completed work.", flush=True)
            finally:
                export()
        elif args.command == "export":
            export()


if __name__ == "__main__":
    main()
