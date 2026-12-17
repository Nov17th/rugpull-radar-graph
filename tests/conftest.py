"""Tiny synthetic dataset for the label and feature tests (no download, runs in seconds)."""
from datetime import datetime, timezone

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import src.config as config
import src.data.labels as labels
import src.features.baseline_features as bf

T0 = int(datetime(2026, 8, 15, tzinfo=timezone.utc).timestamp())
START, END = "2026-08-14", "2026-08-17"

# token -> creator. Creators cA, cG and cE make several tokens, for the history features:
#   A0 (cA) graduates the day before A is created          -> A sees 1 graduation
#   G (cG) is drained, certain at G + 3600 (drain_ts)        -> H (before) and K (same second) see 0, I (after) 1
#   E (cE) survives but is excluded (gap in hour 1)          -> J (created after E's outcome) sees 0 survivals
TOKENS = {"A": "cA", "B": "cB", "C": "cC", "D": "cD", "E": "cE", "F": "cF", "Z": "cZ",
          "A0": "cA", "G": "cG", "H": "cG", "K": "cG", "I": "cG", "J": "cE"}
CREATED = {m: T0 for m in TOKENS} | {"E": T0 + 10_000, "Z": T0 + 20_000, "A0": T0 - 86_400,
                                     "H": T0 + 1_800, "K": T0 + 3_600, "I": T0 + 7_200, "J": T0 + 10_000 + 86_500}


def late(mint: str, real: float, slot0: int) -> list[tuple]:
    """5 trades from 3 non-creator wallets in hours 1-24."""
    c = CREATED[mint]
    return [(mint, f"w{i % 3}", c + 4000 + i, slot0 + i, 0, 4000 + i, True, 0.1, real) for i in range(5)]


# (mint, wallet, ts, slot, tx_index, offset_s, is_buy, sol, real_sol)
TRADES = (
    [("A", "cA", T0, 1, 0, 0, True, 1.0, 1.0), ("A", "x1", T0 + 50, 2, 0, 50, True, 80.0, 85.0)]
    # B: drained in hour 1 (last trade leaves 0.02 <= 1% of 5), even though it trades later
    + [("B", "cB", T0, 1, 1, 0, True, 1.0, 5.0), ("B", "cB", T0 + 20, 3, 0, 20, False, 4.98, 0.02)]
    + late("B", 0.5, 100)
    # C: survives by activity
    + [("C", "cC", T0, 1, 2, 0, True, 1.0, 2.0)] + late("C", 3.0, 200)
    # D: same activity, but the curve never reaches 0.1 SOL -> dust, label 0
    + [("D", "cD", T0, 1, 3, 0, True, 0.01, 0.05)] + late("D", 0.06, 300)
    # E: like C, but excluded by a trade gap in hour 1
    + [("E", "cE", T0 + 10_000, 1, 4, 0, True, 1.0, 2.0)] + late("E", 3.0, 400)
    # F: two trades share (slot, tx_index); file order decides the last one (real_sol 0.01 -> drained)
    + [("F", "cF", T0, 5, 7, 0, True, 1.0, 4.0), ("F", "y1", T0 + 10, 6, 1, 10, True, 0.5, 4.5),
       ("F", "y2", T0 + 10, 6, 1, 10, False, 4.49, 0.01)] + late("F", 3.0, 500)
    # G: drained in hour 1
    + [("G", "cG", T0, 1, 9, 0, True, 1.0, 5.0), ("G", "cG", T0 + 20, 3, 9, 20, False, 4.99, 0.01)]
    # A0: graduates at A0 + 100
    + [("A0", "cA", T0 - 86_400, 1, 0, 0, True, 80.0, 85.0)]
    # Z: sets the end of the trade data at T0 + 20000 + 86400
    + [("Z", "cZ", T0 + 20_000 + 86400, 900, 0, 86400, True, 0.1, 0.1)]
)
GAPS = [("trade", T0 + 10_100, T0 + 10_500, 400)]   # hour 1 of E only; under 60 min in hours 1-24 of the others
GRADS = [("A", T0 + 100, "x1"), ("A0", T0 - 86_400 + 100, "cA"),
         ("C", T0 + 200_000, "w0")]   # C graduates after the end of the trade data: must be ignored


def _write(path, cols, rows):
    pq.write_table(pa.Table.from_pylist([dict(zip(cols, r)) for r in rows]), path)


def write_trades(path, rows, hf_rows=None):
    """hf_row = row number in the source HF file (default: position in `rows`)."""
    hf_rows = range(len(rows)) if hf_rows is None else hf_rows
    _write(path, ["mint", "wallet", "ts", "slot", "tx_index", "offset_s", "is_buy", "sol", "real_sol", "hf_row"],
           [(*r, h) for r, h in zip(rows, hf_rows)])


@pytest.fixture
def data(tmp_path, monkeypatch):
    proc, out = tmp_path / "processed", tmp_path / "processed" / "t"
    (proc / "trades").mkdir(parents=True)
    _write(proc / "creates.parquet",
           ["mint", "creator", "tx_signer", "token_name", "symbol", "uri", "is_mayhem_mode", "created_ts", "slot",
            "tx_index", "virtual_sol_reserves"],
           [(m, c, c, f"name{m}", m, "ipfs://x", False, CREATED[m], 1, i, 30_000_000_000)
            for i, (m, c) in enumerate(TOKENS.items())])
    _write(proc / "graduates.parquet", ["mint", "graduated_ts", "triggered_by"], GRADS)
    write_trades(proc / "trades" / "trade_a.parquet", TRADES)
    duckdb.connect().execute(
        f"COPY (SELECT * FROM (VALUES {','.join(str(g) for g in GAPS)}) v(kind, gap_start, gap_end, dur_s)) "
        f"TO '{(proc / 'data_gaps.csv').as_posix()}' (HEADER)")
    monkeypatch.setattr(config, "TRADES_DIR", proc / "trades")
    for mod in (labels, bf):
        monkeypatch.setattr(mod, "PROC", proc)
        monkeypatch.setattr(mod, "OUT", out)
    monkeypatch.setattr(labels, "GAPS_CSV", proc / "data_gaps.csv")
    return proc, out
