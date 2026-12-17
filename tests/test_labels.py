import duckdb
import pandas as pd

import src.data.labels as labels
from tests.conftest import CREATED, END, START, T0


def _tokens(out) -> pd.DataFrame:
    return duckdb.connect().execute(f"SELECT * FROM '{(out / 'tokens.parquet').as_posix()}'").df().set_index("mint")


def test_labels(data):
    _, out = data
    labels.build_tokens(START, END)
    t = _tokens(out)
    assert t.loc["A", "label"] == 1 and t.loc["A", "grad_24h"]            # graduated within 24 h
    assert t.loc["B", "drained_1h"] and t.loc["B", "label"] == 0          # drained in hour 1, late trades ignored
    assert t.loc["C", "label"] == 1 and not t.loc["C", "drained_1h"]      # survives by activity
    assert t.loc["D", "label"] == 0                                       # dust: below the 0.1 SOL floor
    assert t.loc["F", "drained_1h"] and t.loc["F", "label"] == 0          # tie broken by file row order


def test_times(data):
    _, out = data
    labels.build_tokens(START, END)
    t = _tokens(out)
    assert t.loc["A", "outcome_ts"] == T0 + 100
    assert t.loc["B", "drain_ts"] == T0 + 3600 and t.loc["B", "outcome_ts"] == T0 + 3600
    assert t.loc["C", "outcome_ts"] == T0 + 86400 and pd.isna(t.loc["C", "drain_ts"])


def test_exclude_gaps(data):
    _, out = data
    labels.build_tokens(START, END)
    t = _tokens(out)
    assert t.loc["E", "gap1h_min"] > 0 and t.loc["E", "exclude"]          # gap in hour 1
    assert 0 < t.loc["C", "gaplate_min"] < 60 and not t.loc["C", "exclude"]
    assert not t.loc[["A", "B", "C", "D", "F", "Z"], "exclude"].any()


def test_floor_off(data, monkeypatch):
    _, out = data
    monkeypatch.setattr(labels, "SURV_MIN_SOL", 0.0)
    labels.build_tokens(START, END)
    assert _tokens(out).loc["D", "label"] == 1


def test_reproducible_with_duplicates(data):
    """A duplicate trade in a second, overlapping file must not change anything."""
    from tests.conftest import TRADES, write_trades

    proc, out = data
    labels.build_tokens(START, END)
    first = _tokens(out)
    write_trades(proc / "trades" / "trade_b.parquet", [r for r in TRADES if r[0] in ("F", "C")])
    labels.build_tokens(START, END)
    pd.testing.assert_frame_equal(first, _tokens(out))
    assert CREATED["A"] == T0


def test_row_order_of_built_file_does_not_matter(data):
    """Ties in (slot, tx_index) are broken by the row in the HF source file, not the row in the built file,
    whose order DuckDB does not preserve."""
    from tests.conftest import TRADES, write_trades

    proc, out = data
    labels.build_tokens(START, END)
    first = _tokens(out)
    n = len(TRADES)
    write_trades(proc / "trades" / "trade_a.parquet", TRADES[::-1], hf_rows=range(n - 1, -1, -1))
    labels.build_tokens(START, END)
    pd.testing.assert_frame_equal(first, _tokens(out))


def test_graduation_after_data_end_ignored(data):
    _, out = data
    labels.build_tokens(START, END)
    t = _tokens(out)
    assert pd.isna(t.loc["C", "graduated_ts"]) and t.loc["A", "graduated_ts"] == T0 + 100
