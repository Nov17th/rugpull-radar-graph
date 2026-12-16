import runpy

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src import config
from src.data import labels
from src.data.offline_creates import enrich_creates
from src.features import baseline_features as features
from tests.conftest import END, START, T0


@pytest.mark.parametrize("defect", ["missing_column", "null", "duplicate", "missing_mint", "duplicate_create", "valid"])
def test_offline_create_reserve_join(data, defect):
    proc, _ = data
    creates, quote, out = (proc / name for name in ("creates.parquet","quote.parquet","enriched.parquet"))
    rows = pq.read_table(creates).to_pylist()
    reserve = [{"mint": row["mint"], "c_vsol": 30_000_000_000} for row in rows]
    if defect == "missing_column":
        reserve = [{"mint": x["mint"]} for x in reserve]
    elif defect == "null":
        reserve[0]["c_vsol"] = None
    elif defect == "duplicate":
        reserve.append(reserve[0])
    elif defect == "missing_mint":
        del reserve[0]
    elif defect == "duplicate_create":
        pq.write_table(pa.Table.from_pylist(rows+[rows[0]]), creates)
    pq.write_table(pa.Table.from_pylist(reserve), quote)
    with duckdb.connect() as con:
        if defect == "valid":
            enrich_creates(con, creates, quote, out, T0-86400, T0+86400)
            assert pq.read_metadata(out).num_rows == len(rows)
            with pytest.raises(FileExistsError):
                enrich_creates(con, creates, quote, out, T0-86400, T0+86400)
        else:
            with pytest.raises(ValueError, match="mint|c_vsol|reserve"):
                enrich_creates(con, creates, quote, out, T0-86400, T0+86400)
            assert not out.exists()


@pytest.mark.parametrize("column_present", [False, True])
def test_strict_label_requires_reserve(data, monkeypatch, column_present):
    proc, out = data
    if column_present:
        path = proc / "creates.parquet"
        table = pq.read_table(path)
        pq.write_table(table.append_column("virtual_sol_reserves", pa.nulls(len(table), pa.int64())), path)
    monkeypatch.setenv("TV3_REQUIRE_RESERVE", "1")
    with pytest.raises(ValueError, match="virtual_sol_reserves"):
        labels.build_tokens(START, END)
    assert not (out / "tokens.parquet").exists()


def test_sealed_gap_and_label_sql_omit_outcome_statistics(data, monkeypatch, capsys):
    proc, _ = data
    monkeypatch.setattr(config, "PROC", proc)
    monkeypatch.setenv("PIPELINE_PRESET", "final")
    monkeypatch.setenv("DUCKDB_MEMORY_LIMIT", "4GB")
    monkeypatch.setattr(config, "DATA", proc)
    sql = []
    connect = duckdb.connect
    class Trace:
        def __init__(self):
            self.con = connect()
        def execute(self, expression):
            sql.append(expression.lower())
            return self.con.execute(expression)
        def close(self):
            self.con.close()
    monkeypatch.setattr(duckdb, "connect", Trace)
    with monkeypatch.context() as patch:
        import sys
        patch.setattr(sys, "path", sys.path.copy())
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(config.ROOT / "scripts/check_data_gaps.py"))
        assert exc.value.code == 0
    assert all(key not in "\n".join(sql) for key in ("quantile_cont", "graduated_ts", "avg("))
    sql.clear()
    labels.build_tokens(START, END)
    assert all(key not in "\n".join(sql) for key in ("avg(label)", "avg(grad_24h", "sum(exclude::int)"))
    log = capsys.readouterr().out.lower()
    assert all(key not in log for key in ("survive:", "graduate 24 h:", "graduation", "drained hour 1:", "no trade:"))


def test_own_future_label_does_not_enter_own_predictors(data, monkeypatch):
    _, out = data
    monkeypatch.setenv("PIPELINE_PRESET", "final")
    labels.build_tokens(START, END)
    path = out / "tokens.parquet"
    def own():
        features.build_features(config.CHECKPOINTS, bundle=True)
        return [{k: v for k, v in row.items() if k not in ("label", "outcome_ts")}
                for t in config.CHECKPOINTS for row in pq.read_table(out/f"features_{t}s.parquet").to_pylist()
                if row["mint"] == "I"]
    before = own()
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        if row["mint"] == "I":
            row["label"] = 1-row["label"]
            row["outcome_ts"] += 1800
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert own() == before


def test_observed_trade_coverage_is_checked(data):
    _, out = data
    with pytest.raises(ValueError, match="outside the input window"):
        labels.build_tokens(START, END, observed_trade_end=T0-10*86400)
    assert not (out/"tokens.parquet").exists()
    with pytest.raises(ValueError, match="precedes an included trade"):
        labels.build_tokens(START, END, observed_trade_end=T0)
    assert not (out/"tokens.parquet").exists()


def test_sealed_graduate_builder_skips_row_count(data, monkeypatch, capsys):
    from datetime import datetime, timezone
    from src.data import build_tables

    proc, _ = data
    raw = proc / "raw_grad.parquet"
    pq.write_table(pa.table({"mint": ["fake"], "block_time": [datetime.fromtimestamp(T0, timezone.utc)],
                             "triggered_by": ["fake"], "slot": [1], "tx_index": [0]}), raw)
    monkeypatch.setattr(build_tables, "PROC", proc)
    monkeypatch.setattr(build_tables, "HF_BASE", proc.as_posix()+"/")
    monkeypatch.setattr(build_tables, "list_files", lambda _: [(None, raw.name)])
    monkeypatch.setenv("PIPELINE_PRESET", "final")
    with duckdb.connect() as con:
        class Trace:
            def execute(self, query):
                assert "count(" not in query.lower()
                return con.execute(query)
        build_tables.build_graduates(Trace(), refresh=True)
    assert "Graduation input written." in capsys.readouterr().out
    assert pq.read_metadata(proc/"graduates.parquet").num_rows == 1


def test_floor_counterfactual_requires_late_noncreator_deduplicated_trades(data, monkeypatch):
    from tests.conftest import TRADES, write_trades

    proc, out = data
    late = [
        ("D", "w0", T0+3600, 800, 0, 3600, True, 0.1, 0.06),
        ("D", "w0", T0+86400, 801, 0, 86400, True, 0.1, 0.06),
        ("D", "cD", T0+4001, 802, 0, 4001, True, 0.1, 0.06),
    ]
    write_trades(proc/"trades/trade_b.parquet", [row for row in TRADES if row[0]=="D"]+late)
    def dust():
        labels.build_tokens(START, END)
        return next(row for row in pq.read_table(out/"tokens.parquet").to_pylist() if row["mint"]=="D")
    before = dust()
    assert (before["n_late_trades"], before["n_late_wallets"], before["label"]) == (6, 3, 0)
    assert not before["grad_24h"] and not before["drained_1h"] and before["max_real_sol_24h"] < 0.1
    monkeypatch.setattr(labels, "SURV_MIN_SOL", 0.0)
    after = dust()
    assert after["label"] == 1 and after["exclude"] == before["exclude"]
