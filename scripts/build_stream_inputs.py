"""Prepare one past day for scripts/replay_stream.py -> <OUT>/stream_<day>/.

events.parquet       creations, trades and graduations of the day, in stream order; trades run 300 s past midnight
                     so that the last tokens reach their last checkpoint
history.parquet      tokens whose creation or outcome can count in the 5-day history of the day's tokens
wallets.parquet, wallet_counts.npy, wallet_hours.json
                     wallet statistics at each hour of the day, with the settings of the main model

Needs tokens.parquet of the preset and the trades of the 7 days before. The final test period is refused.

Example:
    PROC_OUT=dev python -m scripts.build_stream_inputs --day 2026-08-22
"""
import argparse
import json
import time

import duckdb
import numpy as np

from src.config import CHECKPOINTS, FINAL, LOOKBACK_S, OUT, TRADES_DIR, duck, trades_src
from src.graph.propagate import DAY_S, EARLY_S, history_graph, load, parse_day, seed_snapshot
from src.stream import HOUR_S, WALLET_COLS

WINDOW_S, HUB_MAX, SMOOTHING = 7 * DAY_S, 2_000, 2


def write_events(con, tokens: str, start: int, path) -> None:
    """Order within a second: creations, trades in chain order, graduations."""
    end = start + DAY_S
    trades = trades_src(f"ts >= {start} AND ts <= {end + max(CHECKPOINTS)}")
    con.execute(f"""
        COPY (
            SELECT * EXCLUDE (step, src_file, src_row) FROM (
                SELECT 'create' AS type, mint, created_ts AS ts, slot, tx_index, creator, tx_signer AS signer,
                       token_name, symbol, uri, coalesce(is_mayhem_mode, false) AS mayhem,
                       NULL AS wallet, NULL AS is_buy, NULL AS sol, NULL AS real_sol,
                       0 AS step, NULL AS src_file, NULL AS src_row
                FROM '{tokens}' WHERE created_ts >= {start} AND created_ts < {end}
                UNION ALL BY NAME
                SELECT 'trade' AS type, mint, ts, slot, tx_index, wallet, is_buy, sol, real_sol,
                       1 AS step, src_file, src_row FROM {trades}
                UNION ALL BY NAME
                SELECT 'graduate' AS type, mint, graduated_ts AS ts, 2 AS step
                FROM '{tokens}' WHERE graduated_ts >= {start} AND graduated_ts <= {end + max(CHECKPOINTS)}
            ) ORDER BY ts, step, slot, coalesce(tx_index, 2147483647), src_file, src_row
        ) TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)


def write_history(con, tokens: str, start: int, path) -> None:
    first, end = start - LOOKBACK_S, start + DAY_S
    con.execute(f"""
        COPY (
            SELECT mint, creator, token_name, symbol, created_ts, slot, tx_index, label, exclude, grad_5s,
                   graduated_ts, drain_ts, outcome_ts
            FROM '{tokens}'
            WHERE created_ts < {end} AND greatest(created_ts, graduated_ts, drain_ts, outcome_ts) >= {first}
        ) TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)


def write_wallets(con, tokens: str, start: int, folder) -> None:
    """The snapshots of src.graph.propagate at k = 1, kept per wallet instead of per token."""
    end, first = start + DAY_S, start - WINDOW_S
    tok, edges, n_wallets = load(first, end, OUT / "tokens.parquet", TRADES_DIR)
    # load() numbers the wallets in alphabetical order but does not return their addresses
    files = (TRADES_DIR / "*.parquet").as_posix()
    con.execute(f"""
        COPY (
            WITH tk AS (SELECT mint, creator FROM '{tokens}' WHERE created_ts < {end})
            SELECT t.wallet FROM '{files}' t SEMI JOIN tk USING (mint)
            WHERE t.offset_s BETWEEN 0 AND {EARLY_S} AND t.ts >= {first - EARLY_S} AND t.ts < {end + EARLY_S}
              AND t.wallet IS NOT NULL
            UNION SELECT creator FROM tk ORDER BY wallet
        ) TO '{(folder / 'wallets.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    named = con.execute(f"SELECT count(*) FROM '{(folder / 'wallets.parquet').as_posix()}'").fetchone()[0]
    if named != n_wallets:
        raise ValueError(f"{named:,} wallet addresses for {n_wallets:,} wallet numbers")
    counts = np.zeros((DAY_S // HOUR_S, n_wallets, len(WALLET_COLS)), dtype=np.int16)   # at most HUB_MAX
    priors, seconds = [], []
    for i, hour in enumerate(range(start, end, HOUR_S)):
        began = time.monotonic()
        graph, degree, seen, _ = history_graph(edges, hour, WINDOW_S, HUB_MAX, n_wallets, len(tok))
        known, outcomes, prior, recent, _ = seed_snapshot(tok, hour, seen)
        counts[i] = np.column_stack((degree, graph @ known.astype(float), graph @ outcomes, graph @ recent))
        priors.append(prior.tolist())
        seconds.append(time.monotonic() - began)
    np.save(folder / "wallet_counts.npy", counts)
    (folder / "wallet_hours.json").write_text(json.dumps({
        "start": start, "smoothing": SMOOTHING, "window_s": WINDOW_S, "hub_max": HUB_MAX, "columns": WALLET_COLS,
        "prior": priors, "seconds_per_hour_table": seconds}, indent=2))
    print(f"{n_wallets:,} wallets, {np.median(seconds):.2f} s per hourly table (median)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--day", default="2026-08-22", help="UTC day to replay")
    day = ap.parse_args().day
    start = parse_day(day)
    if start >= parse_day(FINAL["test"][0]):
        ap.exit(1, "Only development days can be replayed.\n")
    folder, tokens = OUT / f"stream_{day}", (OUT / "tokens.parquet").as_posix()
    folder.mkdir(exist_ok=True)
    con = duck(duckdb.connect())
    write_events(con, tokens, start, folder / "events.parquet")
    write_history(con, tokens, start, folder / "history.parquet")
    write_wallets(con, tokens, start, folder)
    print(f"-> {folder}")


if __name__ == "__main__":
    main()
