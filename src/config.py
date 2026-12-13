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
EXPERIMENTS = ROOT / "experiments"

HF_REPO = "Slinky21/Pumpfun_v2_dataset"  # CC-BY-4.0
# Point HF_BASE to a local copy (same folder layout) to avoid reading from Hugging Face.
HF_BASE = os.environ.get("HF_BASE", f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/")

# Scoring checkpoints, in seconds after token creation.
# Checkpoint 0 means "<= 1 second": every trade in the creation second.
CHECKPOINTS = [0, 30, 60, 300]

# Label: a token survives if it graduates within 24 h, OR it is not drained in hour 1
# AND hours 1-24 contain >= 5 trades from >= 3 wallets other than the creator.
LABEL_HORIZON_S = 86_400
DRAIN_WINDOW_S = 3_600
DRAIN_FRAC = 0.01         # drained: at the last trade of hour 1, the curve holds <= 1% of that hour's peak
LATE_MIN_TRADES = 5
LATE_MIN_WALLETS = 3
SELF_GRAD_S = 5           # tokens that graduate within 5 s are excluded

# Evaluation set: at checkpoint t, a token is open (open_t = 1) when
#   (graduated_ts is null OR graduated_ts > created_ts + t) AND
#   (real_sol_max = 0 OR real_sol_now > OPEN_MIN_FRAC * real_sol_max).
# Training, MCC threshold selection and evaluation use open tokens only.
OPEN_MIN_FRAC = 0.01

# Creator / token-name history looks back a fixed 5 days.
# New creator = the creating wallet made no token in the previous 5 days.
LOOKBACK_S = 5 * 86_400

# Standard split by token creation time, [start, end) in UTC.
DATA_START = "2026-08-08"  # 8-14 Aug: history only, never scored
SPLITS = {
    "train": ("2026-08-15", "2026-09-01"),
    "val": ("2026-09-01", "2026-09-11"),
    "test": ("2026-09-14", "2026-10-08"),
}
VAL_EXCLUDE = [("2026-09-04", "2026-09-06")]  # days dropped from validation

# Small preset for quick runs.
PILOT = {
    "data_start": "2026-08-10",
    "splits": {
        "train": ("2026-08-15", "2026-08-22"),
        "val": ("2026-08-22", "2026-08-24"),
        "test": ("2026-08-24", "2026-08-28"),
    },
}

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


def trades_src() -> str:
    """De-duplicated trades. The 12-hour source files overlap, so a trade can appear twice."""
    path = (TRADES_DIR / "*.parquet").as_posix()
    return (f"(SELECT DISTINCT ON (mint, wallet, slot, tx_index, is_buy, sol) * "
            f"FROM read_parquet('{path}'))")
