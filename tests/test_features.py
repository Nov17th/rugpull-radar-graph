import duckdb
import pandas as pd

import src.data.labels as labels
import src.features.baseline_features as bf
from tests.conftest import END, START, T0, write_trades


def _feat(out, t: int) -> pd.DataFrame:
    return duckdb.connect().execute(
        f"SELECT * FROM '{(out / f'features_{t}s.parquet').as_posix()}'").df().set_index("mint").sort_index()


def test_no_trade_after_checkpoint(data):
    """Adding trades after the checkpoint must not change any feature at that checkpoint."""
    proc, out = data
    labels.build_tokens(START, END)
    bf.build_features([30], bundle=True)
    before = _feat(out, 30)
    write_trades(proc / "trades" / "trade_late.parquet",
                 [("C", "zz", T0 + 31, 50, 0, 31, True, 9.0, 11.0),
                  ("C", "cC", T0 + 40, 51, 0, 40, False, 2.0, 0.0)])
    bf.build_features([30], bundle=True)
    pd.testing.assert_frame_equal(before, _feat(out, 30))


def test_open_t(data):
    _, out = data
    labels.build_tokens(START, END)
    bf.build_features([30, 300])
    f30, f300 = _feat(out, 30), _feat(out, 300)
    assert f30.loc["A", "open_t"] == 1 and f300.loc["A", "open_t"] == 0   # graduated at +100 s
    assert f30.loc["B", "open_t"] == 0                                    # curve at 0.02 of a 5 SOL peak
    assert f30.loc["C", "open_t"] == 1


def test_history_uses_only_past_outcomes(data):
    """Creator history counts an outcome only once it is known, and only from non-excluded tokens."""
    _, out = data
    labels.build_tokens(START, END)
    bf.build_features([0])
    f = _feat(out, 0).fillna(0)
    assert f.loc["A", "cr_prev_5d"] == 1 and f.loc["A", "cr_prev_grad"] == 1   # A0 graduated the day before
    assert f.loc["H", "cr_prev_5d"] == 1 and f.loc["H", "cr_prev_drain"] == 0  # G created, drain not yet certain
    assert f.loc["K", "cr_prev_drain"] == 0      # created in the same second as G's drain_ts: not yet known
    assert f.loc["I", "cr_prev_drain"] == 1                                    # G's drain_ts is before I
    assert f.loc["J", "cr_prev_5d"] == 1 and f.loc["J", "cr_prev_surv"] == 0   # E survived but is excluded
    assert f.loc[["B", "C", "D", "F"], ["cr_prev_grad", "cr_prev_drain", "cr_prev_surv"]].eq(0).all().all()
