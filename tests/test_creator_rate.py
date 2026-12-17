"""Creator drain rate: only the creator's earlier tokens whose outcome is certainly known count.

A drain is known 1 h after creation but survival only after 24 h, so a rate over every recent token would count
recent drains and miss recent survivals. The rate therefore uses the creator's non-excluded tokens created in
the 5 days before, but more than 24 h before the token: all of them have an outcome by then.
"""
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import src.features.baseline_features as bf
from src.config import LABEL_HORIZON_S, LOOKBACK_S

T = 1_787_000_000   # creation of the query token Q
DAY = 86_400

# mint: (created offset from T, drained, survived (label 1), graduated, excluded, counted in the rate)
PAST = {
    "P1": (-2 * DAY, True, False, False, False, True),                   # drained, resolved
    "P2": (-3 * DAY, False, True, False, False, True),                   # survived, resolved
    "P3": (-2 * 3600, True, False, False, False, False),                 # drain already known, but < 24 h old
    "P4": (-LABEL_HORIZON_S, False, True, False, False, False),          # survival known at T itself: not before
    "P5": (-LABEL_HORIZON_S - 1, False, True, False, False, True),       # survival known 1 s before T
    "P6": (-LOOKBACK_S - 1, True, False, False, False, False),           # outside the 5 days
    "P7": (-2 * DAY, True, False, False, True, False),                   # excluded
    "P8": (-4 * DAY, True, True, True, False, True),                     # drained then graduated: drain counts
    "P9": (-LOOKBACK_S, False, False, False, False, True),               # first second of the window, died
}


def _token(mint, creator, created, drained=False, survived=False, graduated=False, excluded=False):
    grad_ts = created + 7200 if graduated else None
    drain_ts = created + 3600 if drained else None
    outcome = grad_ts if graduated else drain_ts if drained else created + LABEL_HORIZON_S
    return dict(mint=mint, creator=creator, token_name=f"n{mint}", symbol=mint, created_ts=created, slot=1,
                tx_index=0, graduated_ts=grad_ts, grad_5s=False, exclude=excluded, drain_ts=drain_ts,
                outcome_ts=outcome, label=int(survived))


@pytest.fixture
def rate(tmp_path, monkeypatch):
    rows = [_token(m, "c", T + off, d, s, g, x) for m, (off, d, s, g, x, _) in PAST.items()]
    rows += [_token("Q", "c", T), _token("N", "new", T)]
    out = tmp_path / "out"
    out.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), out / "tokens.parquet")
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "creates.parquet")
    monkeypatch.setattr(bf, "PROC", tmp_path)
    monkeypatch.setattr(bf, "OUT", out)
    con = duckdb.connect()
    bf._history_tables(con)
    return {r[0]: r[1:] for r in con.execute(
        "SELECT mint, cr_prev_resolved, cr_prev_drain_rate FROM cr_rate").fetchall()}


def test_rate_counts_only_resolved_tokens(rate):
    counted = [m for m, v in PAST.items() if v[5]]
    drained = [m for m in counted if PAST[m][1]]
    assert rate["Q"] == (len(counted), pytest.approx(len(drained) / len(counted)))
    assert (len(counted), len(drained)) == (5, 2)


def test_rate_is_null_without_resolved_tokens(rate):
    assert rate["N"] == (0, None)
