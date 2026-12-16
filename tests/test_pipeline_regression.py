"""Offline integration tests. Run with --runxfail to enforce pending contracts."""
import csv
import importlib.util
import runpy
import sys
from datetime import datetime, timezone

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src import config, run_all
from src.data import build_tables, hf_files, labels
from src.features import baseline_features as features
from tests.conftest import END, START, T0, write_trades


def pending(reason):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


def test_future_graduation_cannot_rewrite_hour_two(data):
    proc, out = data

    def history():
        labels.build_tokens(START, END)
        features.build_features([0])
        rows = pq.read_table(out / "features_0s.parquet").to_pylist()
        return next(row for row in rows if row["mint"] == "I")

    before = history()
    assert before["cr_prev_drain"] == 1
    path = proc / "graduates.parquet"
    rows = pq.read_table(path).to_pylist()
    rows.append(dict(mint="G", graduated_ts=T0 + 5 * 3600, triggered_by="x"))
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert history() == before


@pytest.mark.parametrize("reserve", [
    30_000_000_000,
    pytest.param(4_292_000_000, marks=pending("A1: non-SOL graduation counted")),
    pytest.param(998_000_000_000, marks=pending("A1: unknown quote counted")),
])
def test_quote_from_creation(data, reserve):
    proc, out = data
    path = proc / "creates.parquet"
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        row["virtual_sol_reserves"] = reserve if row["mint"] == "A0" else 30_000_000_000
    pq.write_table(pa.Table.from_pylist(rows), path)
    labels.build_tokens(START, END)
    tokens = pq.read_table(out / "tokens.parquet").to_pylist()
    a0 = next(r for r in tokens if r["mint"] == "A0")
    features.build_features([0])
    f = pq.read_table(out / "features_0s.parquet").to_pylist()
    a = next(r for r in f if r["mint"] == "A")
    assert (a0["exclude"], a["cr_prev_grad"]) == (reserve != 30_000_000_000, int(reserve == 30_000_000_000))


def test_trade_source_rows_and_horizon(data, monkeypatch):
    proc, _ = data
    source = proc / "raw.parquet"
    rows = [dict(mint="A", trade_user="u", block_time=datetime.fromtimestamp(T0 + dt, timezone.utc),
                 slot=i, tx_index=0, is_buy=None if dt == 0 else True,
                 sol_amount=100_000_000, real_sol_reserves=500_000_000)
            for i, dt in enumerate([-1, 0, 86400, 86401])]
    pq.write_table(pa.Table.from_pylist(rows), source)
    for key, value in dict(PROC=proc, TRADES_DIR=proc / "trades", HF_BASE=proc.as_posix() + "/",
                           PAUSE_S=0, files_covering=lambda *_: [source.name]).items():
        monkeypatch.setattr(build_tables, key, value)
    with duckdb.connect() as con:
        build_tables.build_trades(con, START, END)
    result = pq.read_table(proc / "trades" / source.name).to_pylist()
    assert sorted((r["offset_s"], r["hf_row"], r["is_buy"]) for r in result) == [
        (0, 1, False), (86400, 2, True)]


@pending("HF files end inclusively, start can equal a file timestamp")
def test_file_ending_at_start(monkeypatch):
    start, end = map(hf_files.parse_day, (START, END))
    monkeypatch.setattr(hf_files, "list_files", lambda _: [(start, "a"), (end, "b")])
    assert hf_files.files_covering("trade", start, end) == ["a", "b"]


def test_gap_thresholds(data, monkeypatch):
    proc, _ = data
    monkeypatch.setattr(config, "PROC", proc)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    write_trades(proc / "trades" / "trade_a.parquet",
                 [("A", "x", T0 + dt, i, 0, dt, True, 1., 1.) for i, dt in enumerate([0, 299, 599])])
    creates = proc / "creates.parquet"
    rows = pq.read_table(creates).to_pylist()[:3]
    for row, dt in zip(rows, [0, 599, 1199]):
        row["created_ts"] = T0 + dt
    pq.write_table(pa.Table.from_pylist(rows), creates)
    result = runpy.run_path(str(config.ROOT / "scripts/check_data_gaps.py"))
    result["con"].close()
    with (proc / "data_gaps.csv").open() as f:
        assert sorted((r["kind"], int(r["dur_s"])) for r in csv.DictReader(f)
                      if r["kind"] != "graduate") == [("create", 600), ("trade", 300)]


def test_split_roundtrip_and_repeat(data, monkeypatch):
    _, out = data
    labels.build_tokens(START, END)
    features.build_features(config.CHECKPOINTS, bundle=True)
    original = pq.read_table(out / "tokens.parquet").to_pylist()
    script = str(config.ROOT / "scripts/split_final_labels.py")
    monkeypatch.setattr(sys, "argv", [script, str(out)])
    runpy.run_path(script, run_name="__main__")
    lab = out / "labels_final.parquet"
    saved = lab.read_bytes()
    by_id = {r["mint"]: r for r in pq.read_table(lab).to_pylist()}
    assert len(by_id) == len(original) == pq.read_metadata(lab).num_rows
    kept = pq.read_table(out / "tokens.parquet").to_pylist()
    assert [r | by_id[r["mint"]] for r in kept] == original
    for path in out.glob("*.parquet"):
        if path != lab:
            assert not (set(pq.read_schema(lab).names) - {"mint"}) & set(pq.read_schema(path).names)
    with pytest.raises(SystemExit, match="already split"):
        runpy.run_path(script, run_name="__main__")
    assert lab.read_bytes() == saved


@pending("B1: dev calls missing src.models.gbt")
def test_dev_modules_installed():
    for _, cmd in run_all.steps("dev", "dev", ["0"]):
        if "-m" in cmd:
            module = cmd[cmd.index("-m") + 1]
            assert importlib.util.find_spec(module) is not None, module


@pytest.fixture
def runner(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_all, "STATE", tmp_path / "state")
    monkeypatch.setattr(run_all.subprocess, "run", lambda cmd, **kw: calls.append((kw["env"]["PROC_OUT"], cmd)))

    def run(folder, *args):
        monkeypatch.setenv("PROC_OUT", folder)
        monkeypatch.setattr(sys, "argv", ["run_all", *args])
        run_all.main()
        return calls

    return run


def test_resume_same_output(runner):
    count = len(runner("dev_a"))
    assert count > 0 and len(runner("dev_a")) == count


@pending("B2: different outputs share markers")
def test_resume_new_output(runner):
    runner("dev_a")
    calls = runner("dev_b")
    assert [cmd for folder, cmd in calls if folder == "dev_b"] == [
        cmd for folder, cmd in calls if folder == "dev_a"]


@pending("B5: final automatically splits before graph features")
def test_final_tables_only(runner):
    calls = runner("final_synthetic", "--preset", "final")
    assert all("split_final_labels" not in str(cmd) and "src.models" not in str(cmd) for _, cmd in calls)


@pending("zero attempts marks skipped work as done")
def test_reject_zero_retries(runner):
    try:
        runner("dev_a", "--retries", "0")
    except SystemExit as exc:
        assert exc.code != 0
    else:
        raise AssertionError("accepted --retries 0")


@pending("final output reports outcome statistics")
def test_final_label_log(data, monkeypatch, capsys):
    proc, out = data
    start, end = config.FINAL["data_start"], config.FINAL["test"][1]
    delta = int(hf_files.parse_day(config.FINAL["score_start"]).timestamp() - hf_files.parse_day(START).timestamp())
    for name, col in [("creates", "created_ts"), ("graduates", "graduated_ts"), ("trades/trade_a", "ts")]:
        path = proc / f"{name}.parquet"
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            row[col] += delta
        pq.write_table(pa.Table.from_pylist(rows), path)
    monkeypatch.setenv("PROC_OUT", "final")
    monkeypatch.setattr(labels, "OUT", out.parent / "final")
    labels.build_tokens(start, end)
    log = capsys.readouterr().out.lower()
    assert not any(key in log for key in ("survive:", "graduate 24 h:", "drained hour 1:", "no trade:"))


@pending("split modifies files before rejecting a leaked graph column")
def test_split_preflight(data, monkeypatch):
    _, out = data
    labels.build_tokens(START, END)
    features.build_features(config.CHECKPOINTS)
    for t in config.CHECKPOINTS:
        pq.write_table(pq.read_table(out / f"features_{t}s.parquet", columns=["mint", "label"]),
                       out / f"graph_feats_{t}s.parquet")
    script = str(config.ROOT / "scripts/split_final_labels.py")
    monkeypatch.setattr(sys, "argv", [script, str(out)])
    before = {p: p.read_bytes() for p in out.glob("*.parquet")}
    try:
        runpy.run_path(script, run_name="__main__")
    except (SystemExit, AssertionError, ValueError):
        pass
    else:
        raise AssertionError("leak not rejected")
    assert set(out.glob("*.parquet")) == set(before)
    assert all(p.read_bytes() == content for p, content in before.items())


@pending("B4: resume silently accepts a legacy trade file")
def test_legacy_trade_cache(data, monkeypatch):
    proc, _ = data
    path = proc / "trades/trade_a.parquet"
    pq.write_table(pq.read_table(path).drop(["hf_row"]), path)
    pq.write_table(pa.table(dict(mint=["A"], trade_user=["u"], block_time=[datetime.fromtimestamp(T0, timezone.utc)],
                                 slot=[1], tx_index=[0], is_buy=[True], sol_amount=[1], real_sol_reserves=[1])),
                   proc / path.name)
    for key, value in dict(PROC=proc, TRADES_DIR=path.parent, HF_BASE=proc.as_posix() + "/",
                           files_covering=lambda *_: [path.name], MAX_TRIES=1, PAUSE_S=0).items():
        monkeypatch.setattr(build_tables, key, value)
    with duckdb.connect() as con:
        try:
            build_tables.build_trades(con, START, END)
        except (RuntimeError, ValueError, SystemExit) as exc:
            assert "hf_row" in str(exc)
        else:
            assert "hf_row" in pq.read_schema(path).names
