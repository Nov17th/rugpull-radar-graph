import runpy
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src import config, run_all
from src.data import labels
from src.features import baseline_features as features
from tests.conftest import END, START, T0


def test_drain_and_graduation_visibility_at_both_boundaries(data):
    proc, out = data
    creation_path = proc / "creates.parquet"
    rows = pq.read_table(creation_path).to_pylist()
    source = next(row for row in rows if row["mint"] == "G")
    drain, graduation = source["created_ts"] + 3600, T0 + 6000
    for index, at in enumerate((drain-1, drain, drain+1, graduation-1, graduation, graduation+1)):
        rows.append(dict(source, mint=f"target{index}", created_ts=at))
    pq.write_table(pa.Table.from_pylist(rows), creation_path)
    grad_path = proc / "graduates.parquet"
    grads = pq.read_table(grad_path).to_pylist()
    grads.append(dict(mint="G", graduated_ts=graduation, triggered_by="x"))
    pq.write_table(pa.Table.from_pylist(grads), grad_path)
    labels.build_tokens(START, END)
    features.build_features([0])
    result = {r["mint"]: r for r in pq.read_table(out / "features_0s.parquet").to_pylist()}
    # G is drained in hour 1 and graduates within 24 h: ambiguous once graduation + drain are both known.
    # Default columns then take back the drain (no good, no bad outcome); *_ambgood count it as a survivor.
    assert [(result[f"target{i}"][k]) for i in range(6)
            for k in ("cr_prev_drain", "cr_prev_grad", "cr_prev_surv")] == [
        0,0,0, 0,0,0, 1,0,0, 1,0,0, 1,0,0, 0,0,0
    ]
    assert [(result[f"target{i}"][k]) for i in range(6)
            for k in ("cr_prev_grad_ambgood", "cr_prev_surv_ambgood")] == [
        0,0, 0,0, 0,0, 0,0, 0,0, 1,1
    ]


def test_runner_resumes_from_failed_step(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "STATE", tmp_path)
    monkeypatch.setenv("PROC_OUT", "offline-trial")
    monkeypatch.setattr(sys, "argv", ["run_all", "--retries", "1"])
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(run_all.subprocess, "run", run)
    with pytest.raises(SystemExit, match="stopped"):
        run_all.main()
    assert {p.name for p in tmp_path.rglob("*.done")} == {"data.done"}
    run_all.main()
    assert calls[1] == calls[2] and calls.count(calls[0]) == 1
    assert len(list(tmp_path.rglob("*.done"))) == len(run_all.steps("dev", "dev", ["0", "1", "2"]))


def test_split_resumes_after_first_publication(data, monkeypatch):
    _, out = data
    labels.build_tokens(START, END)
    features.build_features([0])
    script = str(config.ROOT / "scripts/split_final_labels.py")
    monkeypatch.setattr(sys, "argv", [script, str(out)])
    original_replace = Path.replace
    def interrupted(path, target):
        if path.name == "tokens.parquet" and path.parent.name == ".split-staging":
            raise OSError("simulated interruption")
        return original_replace(path, target)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupted)
        with pytest.raises(OSError, match="simulated"):
            runpy.run_path(script, run_name="__main__")
    saved = (out / "labels_final.parquet").read_bytes()
    runpy.run_path(script, run_name="__main__")
    assert (out / "labels_final.parquet").read_bytes() == saved
    assert "label" not in pq.read_schema(out / "tokens.parquet").names
    assert "label" not in pq.read_schema(out / "features_0s.parquet").names


def test_legacy_create_cache_is_rejected_without_loading_source(data, monkeypatch):
    import duckdb
    from src.data import build_tables

    proc, _ = data
    monkeypatch.setattr(build_tables, "PROC", proc)
    def fail_if_source_listed(_):
        pytest.fail("local preflight attempted to list the source")
    monkeypatch.setattr(build_tables, "list_files", fail_if_source_listed)
    path = proc / "creates.parquet"
    pq.write_table(pq.read_table(path).drop(["virtual_sol_reserves"]), path)   # a cache built before the quote rule
    saved = path.read_bytes()
    with duckdb.connect() as con, pytest.raises(ValueError, match="virtual_sol_reserves"):
        build_tables.build_creates(con)
    assert path.read_bytes() == saved
