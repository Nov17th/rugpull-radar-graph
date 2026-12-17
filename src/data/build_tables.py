"""Read the raw data from Hugging Face, filter it and save small tables in data/processed/.

- creates.parquet          : every created token (whole period, about 2.2 million rows)
- graduates.parquet        : every graduation
- trades/<file>.parquet    : trades in each token's first 24 h, needed columns only

The trade table (36 GB) is not downloaded: DuckDB reads it from Hugging Face (or HF_BASE) and pulls only the
needed columns. Safe to rerun: trade files already processed are skipped.

Example:
    python -m src.data.build_tables --start 2026-08-10 --end 2026-08-28
(--start/--end are token creation days; trades are read up to end + 24 h.)
"""
import argparse
import os
import time
from datetime import timedelta
from pathlib import Path

import duckdb

from src.config import duck, HF_BASE, LABEL_HORIZON_S, PROC, TRADES_DIR
from src.data.hf_files import files_covering, list_files, parse_day

PAUSE_S = float(os.environ.get("HF_PAUSE_S", "2"))   # pause between files to stay under the HF rate limit
MAX_TRIES = 8


def _hf_token() -> str | None:
    """Hugging Face token if the machine is logged in (hf auth login) or HF_TOKEN is set; optional."""
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from huggingface_hub import get_token
            tok = get_token()
        except Exception:
            tok = None
    return tok


def connect() -> duckdb.DuckDBPyConnection:
    con = duck(duckdb.connect())
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET http_retries=8; SET http_timeout=120000;")
    if tok := _hf_token():
        # A token raises the HF rate limit; it is only sent to huggingface.co
        con.execute(f"""CREATE SECRET hf_auth (TYPE http, SCOPE 'https://huggingface.co',
                        EXTRA_HTTP_HEADERS MAP {{'Authorization': 'Bearer {tok}'}})""")
        print("using a Hugging Face token")
    return con


def _is_rate_limit(err: Exception) -> bool:
    m = str(err).lower()
    return "429" in m or "rate limit" in m or "too many requests" in m


def _is_transient(err: Exception) -> bool:
    """Temporary network/HTTP error. Depending on the DuckDB version a 429 can be an HTTPException, an
    IOException or a SerializationException wrapping {"exception_type":"HTTP",...}, so check the message."""
    if isinstance(err, (duckdb.HTTPException, duckdb.IOException)):
        return True
    m = str(err).lower()
    return _is_rate_limit(err) or "http" in m or "timeout" in m or "connection" in m


def with_retry(fn, what: str):
    """Run fn; on an HF rate limit (429) or a temporary network error, wait and try again."""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            return fn()
        except duckdb.Error as err:
            if attempt == MAX_TRIES or not _is_transient(err):
                raise
            wait = min(60 * 2 ** (attempt - 1), 900) if _is_rate_limit(err) else 15 * attempt
            kind = "HF rate limit" if _is_rate_limit(err) else "network error"
            print(f"  {what}: {kind} (try {attempt}/{MAX_TRIES}), waiting {wait}s", flush=True)
            time.sleep(wait)


def _url_list(paths: list[str]) -> str:
    return "[" + ",".join(f"'{HF_BASE}{p}'" for p in paths) + "]"


def build_creates(con, refresh: bool = False) -> Path:
    out = PROC / "creates.parquet"
    if out.exists() and not refresh:
        escaped_path = out.as_posix().replace("'", "''")
        if not con.execute(
            f"SELECT 1 FROM parquet_schema('{escaped_path}') WHERE name = 'virtual_sol_reserves'"
        ).fetchone():
            raise ValueError("creates cache lacks virtual_sol_reserves; provide a compatible cache or refresh explicitly")
        return out
    urls = _url_list([p for _, p in list_files("create")])
    t0 = time.time()
    with_retry(lambda: con.execute(f"""
        COPY (
            SELECT mint, creator, tx_signer, token_name, symbol, uri, is_mayhem_mode,
                   epoch(block_time)::BIGINT AS created_ts, slot, tx_index, virtual_sol_reserves
            FROM read_parquet({urls})
            QUALIFY row_number() OVER (PARTITION BY mint ORDER BY slot, tx_index) = 1
        ) TO '{out.as_posix()}' (FORMAT parquet)
    """), "creates")
    n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
    print(f"creates: {n:,} tokens, {time.time() - t0:.0f}s")
    return out


def build_graduates(con, refresh: bool = False) -> Path:
    out = PROC / "graduates.parquet"
    if out.exists() and not refresh:
        return out
    urls = _url_list([p for _, p in list_files("graduate")])
    with_retry(lambda: con.execute(f"""
        COPY (
            SELECT mint, epoch(block_time)::BIGINT AS graduated_ts, triggered_by
            FROM read_parquet({urls})
            QUALIFY row_number() OVER (PARTITION BY mint ORDER BY slot, tx_index) = 1
        ) TO '{out.as_posix()}' (FORMAT parquet)
    """), "graduates")
    if os.environ.get("PIPELINE_PRESET") == "final":
        print("Graduation input written.")
    else:
        n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
        print(f"graduates: {n:,}")
    return out


def build_trades(con, start: str, end: str) -> None:
    TRADES_DIR.mkdir(parents=True, exist_ok=True)
    creates = (PROC / "creates.parquet").as_posix()
    s = parse_day(start)
    e = parse_day(end) + timedelta(seconds=LABEL_HORIZON_S)
    paths = files_covering("trade", s, e)
    print(f"trade: {len(paths)} files for {start} -> {end} (+24 h)")
    for i, p in enumerate(paths, 1):
        out = TRADES_DIR / (Path(p).stem + ".parquet")
        if out.exists():
            escaped_path = out.as_posix().replace("'", "''")
            types = con.execute(
                f"SELECT type FROM parquet_schema('{escaped_path}') WHERE name = 'hf_row'"
            ).fetchall()
            if types != [("INT64",)]:
                raise ValueError(f"{out.name}: missing or invalid INT64 hf_row in trade cache")
            continue
        tmp = out.with_suffix(".tmp")
        t0 = time.time()
        # A null is_buy is a sell (every such row has ix_name = 'sell').
        with_retry(lambda: con.execute(f"""
            COPY (
                SELECT t.mint, t.trade_user AS wallet,
                       epoch(t.block_time)::BIGINT AS ts, t.slot, t.tx_index,
                       epoch(t.block_time)::BIGINT - c.created_ts AS offset_s,
                       coalesce(t.is_buy, false) AS is_buy,
                       t.sol_amount / 1e9 AS sol,
                       t.real_sol_reserves / 1e9 AS real_sol,
                       t.file_row_number AS hf_row   -- row in the HF file: last key of the trade order
                FROM read_parquet('{HF_BASE}{p}', file_row_number=true) t
                JOIN read_parquet('{creates}') c USING (mint)
                WHERE epoch(t.block_time)::BIGINT - c.created_ts BETWEEN 0 AND {LABEL_HORIZON_S}
            ) TO '{tmp.as_posix()}' (FORMAT parquet)
        """), out.name)
        tmp.replace(out)
        n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
        print(f"  [{i}/{len(paths)}] {out.name}: {n:,} trades, {time.time() - t0:.0f}s", flush=True)
        time.sleep(PAUSE_S)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="first token creation day, YYYY-MM-DD (UTC)")
    ap.add_argument("--end", required=True, help="last token creation day (exclusive), YYYY-MM-DD")
    ap.add_argument("--refresh", action="store_true", help="rebuild creates/graduates")
    a = ap.parse_args()
    PROC.mkdir(parents=True, exist_ok=True)
    con = connect()
    build_creates(con, a.refresh)
    build_graduates(con, a.refresh)
    build_trades(con, a.start, a.end)


if __name__ == "__main__":
    main()
