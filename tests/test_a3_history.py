"""Synthetic A3 coverage for the history of late graduations."""
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data import labels
from src.features import baseline_features as features
from tests.conftest import START, T0, TRADES, write_trades


@pytest.mark.parametrize("case", ["observed", "excluded", "lookback", "unobserved"])
def test_a3_late_graduation_history(data, case):
    proc, out = data
    path = proc / "creates.parquet"
    rows = pq.read_table(path).to_pylist()
    source = next(row for row in rows if row["mint"] == "G")
    event = source["created_ts"] + 25 * 3600
    for row in rows:
        row["virtual_sol_reserves"] = 30_000_000_000
    if case == "excluded":
        source["virtual_sol_reserves"] = 1

    if case == "lookback":
        targets = [event + 5 * 86400 - 1, event + 5 * 86400, event + 5 * 86400 + 1]
        expected = [1, 1, 0]
    else:
        targets = [event - 1, event, event + 1]
        expected = [0, 0, 1] if case == "observed" else [0, 0, 0]

    for i, at in enumerate(targets):
        rows.append(dict(source, mint=f"target{i}", created_ts=at, virtual_sol_reserves=30_000_000_000))
    cover = event - 1 if case == "unobserved" else max(targets) + 86400
    rows.append(dict(source, mint="coverage", creator="coverage", token_name="coverage",
                     created_ts=cover-86400, virtual_sol_reserves=30_000_000_000))
    pq.write_table(pa.Table.from_pylist(rows), path)
    g = proc / "graduates.parquet"
    pq.write_table(pa.Table.from_pylist(pq.read_table(g).to_pylist() + [
        dict(mint="G", graduated_ts=event, triggered_by="x")]), g)
    trades = [r for r in TRADES if r[2] <= cover]
    trades.append(("coverage", "x", cover, 9999, 0, 86400, True, 1., 1.))
    write_trades(proc/"trades/trade_a.parquet", trades)

    labels.build_tokens(START, "2026-08-24")
    tokens = {r["mint"]: r for r in pq.read_table(out/"tokens.parquet").to_pylist()}
    assert tokens["G"]["label"] == 0 and not tokens["G"]["grad_24h"]
    assert tokens["G"]["drained_1h"]
    assert tokens["G"]["drain_ts"] == source["created_ts"] + 3600
    assert tokens["G"]["outcome_ts"] == tokens["G"]["drain_ts"]
    assert tokens["G"]["exclude"] == (case == "excluded")
    assert tokens["G"]["graduated_ts"] == (None if case == "unobserved" else event)
    features.build_features([0])
    result = {r["mint"]: r for r in pq.read_table(out/"features_0s.parquet").to_pylist()}
    for i, value in enumerate(expected):
        row = result[f"target{i}"]
        assert (row["cr_prev_grad"], row["nm_prev_grad"]) == (value, value)
        assert (row["cr_prev_surv"], row["nm_prev_surv"], row["label"]) == (0, 0, 0)
        if case != "lookback":
            assert row["cr_prev_drain"] == (case != "excluded")
