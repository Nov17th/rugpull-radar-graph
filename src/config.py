"""Shared configuration: paths, data source, checkpoints, label definition and data splits.

Every module reads its constants from here. Change a value only after the team agrees,
and update docs/CONVENTIONS.md in the same pull request.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROC = DATA / "processed"
TRADES_DIR = PROC / "trades"
# Shared inputs (creates, graduates, trades/, data_gaps.csv) live in data/processed/.
# Per-preset outputs (tokens, features, graph features...) go to data/processed/<PROC_OUT>/;
# src/run_all.py sets PROC_OUT to the preset name. Without PROC_OUT they go to data/processed/.
OUT = PROC / os.environ["PROC_OUT"] if os.environ.get("PROC_OUT") else PROC
GAPS_CSV = PROC / "data_gaps.csv"
EXPERIMENTS = ROOT / "experiments"

HF_REPO = "Slinky21/Pumpfun_v2_dataset"  # CC-BY-4.0
# Point HF_BASE to a local copy (same folder layout) to avoid reading from Hugging Face.
HF_BASE = os.environ.get("HF_BASE", f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/")

# Scoring checkpoints, in seconds after token creation.
# Checkpoint 0 means "<= 1 second": every trade in the creation second.
CHECKPOINTS = [0, 30, 60, 300]

# Label: a token survives (label = 1) if it graduates within 24 h, OR
#   it is not drained in hour 1 AND hours 1-24 contain >= 5 trades from >= 3 wallets other than the creator
#   AND the curve reached at least SURV_MIN_SOL within 24 h.
# Drained in hour 1: among trades with 0 <= offset_s <= 3600, in trade order (see trade_ord), the last trade
#   leaves the curve at <= DRAIN_FRAC of the hour-1 peak (peak > 0; creator trades count).
#   A token with no trade in hour 1 is not drained.
LABEL_HORIZON_S = 86_400
DRAIN_WINDOW_S = 3_600
DRAIN_FRAC = 0.01
LATE_MIN_TRADES = 5
LATE_MIN_WALLETS = 3
# Survival floor: below this, the late trades move almost no real money ("dust" tokens get label 0, they are
# not excluded). Set SURV_MIN_SOL=0 or 0.5 to report sensitivity.
SURV_MIN_SOL = float(os.environ.get("SURV_MIN_SOL", 0.1))
SELF_GRAD_S = 5           # tokens that graduate within 5 s are excluded
# Virtual SOL reserve at creation (lamports) of every SOL-quoted token. Tokens quoted in another currency (USDC...)
# have another value and zero SOL amounts in every trade, so the SOL rules cannot label them: they are excluded.
SOL_VIRTUAL_RESERVE_0 = 30_000_000_000
# Feature drained_now only: a sell that leaves the curve below this many SOL.
DRAIN_SOL = 0.01

# Data gaps (scripts/check_data_gaps.py writes data/processed/data_gaps.csv, see docs/DATA_GAPS.md).
GAP_TRADE_MIN_S = 300     # a trade gap counts from 5 minutes
GAP_CREATE_MIN_S = 600    # a create gap counts from 10 minutes
# Exclude tokens with any trade gap in hour 1, or with >= GAPLATE_MAX_MIN minutes of trade gaps in hours 1-24.
# Set GAPLATE_MAX_MIN=30 or 120 to report sensitivity.
GAPLATE_MAX_MIN = int(os.environ.get("GAPLATE_MAX_MIN", 60))

# Evaluation set: at checkpoint t, a token is open (open_t = 1) when
#   (graduated_ts is null OR graduated_ts > created_ts + t) AND
#   (real_sol_max = 0 OR real_sol_now > OPEN_MIN_FRAC * real_sol_max).
# Training, MCC threshold selection and evaluation use open tokens only.
OPEN_MIN_FRAC = 0.01

# Creator / token-name history looks back a fixed 5 days.
# New creator = the creating wallet made no token in the previous 5 days.
LOOKBACK_S = 5 * 86_400

# Development split, by token creation time, [start, end) in UTC.
# 10-14 Aug: history only. 21 Aug is dropped (purging): its labels settle during validation.
# The development test set has been looked at many times; main conclusions come from the final test set.
DATA_START = "2026-08-10"
SPLITS = {
    "train": ("2026-08-15", "2026-08-21"),
    "val": ("2026-08-22", "2026-08-24"),
    "test": ("2026-08-24", "2026-08-28"),
}
# Final test set: scored exactly once, on TEST_UNLOCK, with models trained on the development train set.
# 14-20 Sep is history only (creator history and graph seeds).
FINAL = {
    "data_start": "2026-09-14",
    "score_start": "2026-09-21",
    "test": ("2026-09-21", "2026-10-07"),
}
TEST_UNLOCK = "2026-12-22"

# DuckDB limits for low-memory machines, e.g. DUCKDB_MEMORY_LIMIT=4GB DUCKDB_THREADS=4.
DUCKDB_MEMORY_LIMIT = os.environ.get("DUCKDB_MEMORY_LIMIT")


def duck(con):
    """Apply shared settings to a DuckDB connection."""
    con.execute("SET TimeZone='UTC'")
    if threads := os.environ.get("DUCKDB_THREADS"):
        con.execute(f"SET threads={int(threads)}")
    if DUCKDB_MEMORY_LIMIT:
        con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}'")
        (DATA / "duckdb_tmp").mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory='{(DATA / 'duckdb_tmp').as_posix()}'")
        con.execute("SET preserve_insertion_order=false")
    return con


def trades_src(where: str = "") -> str:
    """De-duplicated trades. The 12-hour source files overlap, so a trade can appear twice.

    `where` filters before de-duplication (e.g. a ts range) to save memory. Within a group of duplicates the
    first copy by (file name, row number) is kept, so the result does not depend on DuckDB's thread count.
    src_file and src_row are kept as the last keys of trade_ord().

    The row number is hf_row, the row in the HF source file (each built file keeps its source's name). The row
    in the built file is not used: DuckDB does not keep row order when it writes in parallel. Files built before
    hf_row existed fall back to their own row number.
    """
    path = (TRADES_DIR / "*.parquet").as_posix()
    w = f" WHERE {where}" if where else ""
    return (f"(SELECT mint, wallet, arg_min(ts, k) AS ts, slot, tx_index, arg_min(offset_s, k) AS offset_s, "
            f"is_buy, sol, arg_min(real_sol, k) AS real_sol, min(k).f AS src_file, min(k).r AS src_row "
            f"FROM (SELECT *, {{'f': parse_filename(filename, true), 'r': coalesce(hf_row, file_row_number)}} AS k "
            f"FROM read_parquet('{path}', filename=true, file_row_number=true, union_by_name=true){w}) "
            f"GROUP BY mint, wallet, slot, tx_index, is_buy, sol)")


def trade_ord(a: str = "t") -> str:
    """Deterministic trade order: (slot, tx_index with NULL last, source file, row in file).

    Several trades can share (slot, tx_index) (several instructions in one transaction) and the trade table has
    no instruction index. The last two keys are a convention: they make runs reproducible but may not match
    the original instruction order.
    """
    return f"({a}.slot, coalesce({a}.tx_index, 2147483647), {a}.src_file, {a}.src_row)"

# SOL sums are taken in lamports (sum(round(sol * 1e9)::HUGEINT) / 1e9), so they do not depend on the order
# of floating-point additions, i.e. on the number of DuckDB threads.
