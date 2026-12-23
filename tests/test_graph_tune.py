import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import preds
from src.graph.tune import group_drop, join_graph, run
from src.models import gbt
from tests.test_gbt import features


def test_activity_controls_do_not_include_any_outcome_derived_auxiliary():
    cols = ["mint", "x", "g_cr_deg", "g_n_known", "g_buy_known_share", "g_snp_n",
            "g_cr_bad", "g_buy_good_mean", "g_cr_n_seed", "g_cr_drain_24h"]
    activity = set(cols) - set(group_drop(cols, "activity"))
    assert activity == {"mint", "x", "g_cr_deg", "g_n_known", "g_buy_known_share", "g_snp_n"}
    trust = set(cols) - set(group_drop(cols, "trust"))
    assert trust == {"mint", "x", "g_cr_bad", "g_buy_good_mean"}
    assert set(group_drop(cols, "both")) == {"g_cr_n_seed", "g_cr_drain_24h"}
    assert group_drop(cols, "all") == []


def test_single_outcome_channels_do_not_keep_the_opposite_or_recent_outcomes():
    cols = ["mint", "baseline", "g_n_known", "g_cr_good", "g_good_max", "g_cr_bad",
            "g_bad_max", "g_n_seed_mean", "g_drain_24h_mean", "g_snp_bad_max"]
    assert set(cols) - set(group_drop(cols, "good")) == {
        "mint", "baseline", "g_n_known", "g_cr_good", "g_good_max", "g_n_seed_mean"}
    assert set(cols) - set(group_drop(cols, "bad")) == {
        "mint", "baseline", "g_n_known", "g_cr_bad", "g_bad_max", "g_n_seed_mean"}


def test_missing_graph_rows_cannot_silently_change_the_validation_population():
    base = pd.DataFrame({"mint": ["a", "b"], "x": [1, 2]})
    with pytest.raises(ValueError, match="no graph features"):
        join_graph(base, pd.DataFrame({"mint": ["a"], "g_n_known": [1]}))
    with pytest.raises(ValueError, match="one non-null"):
        join_graph(base, pd.DataFrame({"mint": ["a", "a"], "g_n_known": [1, 2]}))
    with pytest.raises(ValueError, match="overlap"):
        join_graph(base, pd.DataFrame({"mint": ["a", "b"], "x": [1, 2]}))


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    folder = tmp_path / "features"
    folder.mkdir()
    df = features()
    df["cr_prev_resolved"] = 2
    for t in (0, 60):
        df.to_parquet(folder / f"features_{t}s.parquet", index=False)
    token_file = folder / "tokens.parquet"
    df[["mint", "created_ts"]].to_parquet(token_file, index=False)
    graph = pd.DataFrame({"mint": df.mint, "g_cr_bad": 0.2 + df.noise.gt(0) * 0.1,
                          "g_cr_good": 0.3 + df.x.gt(0) * 0.1, "g_cr_deg": 2,
                          "g_n_known": 1, "g_buy_known_share": 0.5,
                          "g_cr_n_seed": 1, "g_cr_drain_24h": df.noise.gt(0).astype(int)})
    graph.to_parquet(folder / "graph.parquet", index=False)
    spec = {"schema_version": "tv4_mature_v1", "data_tag": "fixture_v1",
            "tokens_sha256": hashlib.sha256(token_file.read_bytes()).hexdigest(),
            "alpha": 0.5, "window_days": 7, "step_hours": 1, "hub_max": 2000,
            "smoothing": 5, "overlap_policy": "exclude", "shuffle_seed": None,
            "outputs": [{"k": 1, "checkpoint_s": t, "file": "graph.parquet"} for t in (0, 60)]}
    report = folder / "propagation.json"
    report.write_text(json.dumps(spec))
    monkeypatch.setattr(preds, "PREDS_DIR", tmp_path / "preds")
    monkeypatch.setattr(gbt, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(gbt, "AMB", "drop")
    monkeypatch.setattr(gbt, "GRID", {"learning_rate": [0.1], "max_leaf_nodes": [15],
                                     "l2_regularization": [0.0]})
    return folder, report, tmp_path / "results"


def test_shared_gbt_validation_only_models_and_multiple_checkpoints(comparison):
    folder, report, out = comparison
    result = run(folder, [report], out, "fixture", "fixture_v1", checkpoints=[0, 60],
                 seeds=[0], groups=["baseline", "all"], confirmed=True)
    assert not result["provisional"] and result["selection_status"] == "validation_candidate_not_frozen"
    assert set(result["splits"]) == {"train", "val"}
    assert len(result["results"]) == 4
    for entry in result["results"]:
        assert entry["sizes"]["test"]["n"] == 0
        assert entry["sizes"]["train_stop"]["n"] > 0
        assert entry["es"] == "last_day_refit"
        assert np.isfinite(entry["summary"]["val"]["all"]["pr_auc"][0])
        frame = pd.read_parquet(entry["prediction_file"])
        assert set(frame.split) == {"val"}
        assert pd.to_datetime(frame.created_ts, unit="s").dt.day.between(22, 23).all()
        assert (gbt.MODELS_DIR / f"{entry['model']}_fixture" /
                f"{entry['checkpoint_s']}s_s0.joblib").is_file()
    with pytest.raises(FileExistsError, match="Preserving existing report"):
        run(folder, [report], out, "fixture", "fixture_v1", checkpoints=[60], seeds=[0])


def test_release_mismatch_is_rejected_before_training(comparison):
    folder, report, out = comparison
    with pytest.raises(ValueError, match="schema/data tag"):
        run(folder, [report], out, "bad", "another_release", checkpoints=[60])
    spec = json.loads(report.read_text())
    spec["tokens_sha256"] = "not-the-baseline-release"
    report.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="baseline token release"):
        run(folder, [report], out, "bad", "fixture_v1", checkpoints=[60])


def test_unupdated_creator_denominator_cannot_be_called_confirmed(comparison):
    folder, report, out = comparison
    f = pd.read_parquet(folder / "features_60s.parquet").drop(columns=["cr_prev_resolved"])
    f.to_parquet(folder / "features_60s.parquet", index=False)
    with pytest.raises(ValueError, match="cr_prev_resolved"):
        run(folder, [report], out, "bad", "fixture_v1", checkpoints=[60], confirmed=True)


def test_requested_depth_must_be_present_in_the_graph_report(comparison):
    folder, report, out = comparison
    with pytest.raises(ValueError, match="No graph candidate"):
        run(folder, [report], out, "missing", "fixture_v1", checkpoints=[60], ks=[2])


def test_provisional_input_status_does_not_prevent_saving_a_tagged_model(comparison):
    folder, report, out = comparison
    f = pd.read_parquet(folder / "features_60s.parquet").drop(columns=["cr_prev_resolved"])
    f.to_parquet(folder / "features_60s.parquet", index=False)
    result = run(folder, [report], out, "provisional", "fixture_v1", checkpoints=[60],
                 seeds=[0], groups=["all"])
    assert result["provisional"] and result["models_saved"]
    entry = result["results"][0]
    assert (gbt.MODELS_DIR / f"{entry['model']}_provisional" / "60s_s0.joblib").is_file()


def test_good_history_uses_shared_selection_and_persists_the_mode(comparison, monkeypatch):
    folder, report, out = comparison
    f = pd.read_parquet(folder / "features_60s.parquet")
    f["cr_prev_grad_rate"] = 0.0
    f["cr_prev_grad_rate_ambgood"] = 1.0
    f.to_parquet(folder / "features_60s.parquet", index=False)
    spec = json.loads(report.read_text())
    spec["overlap_policy"] = "good-only"
    report.write_text(json.dumps(spec))
    monkeypatch.setattr(gbt, "AMB", "good")
    result = run(folder, [report], out, "good_history", "fixture_v1", checkpoints=[60],
                 seeds=[0], groups=["baseline", "all"])
    assert gbt.load_table(60, out=folder).cr_prev_grad_rate.eq(1.0).all()
    assert result["amb"] == "good"
    for entry in result["results"]:
        assert entry["amb"] == "good" and entry["model"].endswith("_ambgood")
        saved = joblib.load(gbt.MODELS_DIR / f"{entry['model']}_good_history" / "60s_s0.joblib")
        assert saved["amb"] == "good"
        assert "cr_prev_grad_rate" in saved["cols"]
        assert not any(c.endswith("_ambgood") for c in saved["cols"])
