"""XGB-Graph: neighbor features, training through the GBT loop, and scoring with the saved models."""
import numpy as np
import pandas as pd
import pytest

import src.models.gbt as gbt
import src.models.graph_common as gc
import src.models.label_feats as lf
import src.models.xgb_graph as xg
import src.preds as preds
from tests.test_gbt import SPLITS, features

T = 60


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    out = tmp_path / "processed" / "dev"
    out.mkdir(parents=True)
    for m in (gbt, gc, lf):
        monkeypatch.setattr(m, "OUT", out)
    monkeypatch.setattr(gbt, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(preds, "PREDS_DIR", tmp_path / "preds")
    monkeypatch.setattr(gbt, "GRID", {"learning_rate": [0.1], "max_leaf_nodes": [15], "l2_regularization": [0.0]})
    f = features(80).sort_values("created_ts").reset_index(drop=True)
    f.to_parquet(out / f"features_{T}s.parquet")
    tk = f[["mint", "created_ts", "label", "exclude", "outcome_ts"]].assign(
        drain_ts=np.where(f.label == 0, f.created_ts + 3600, np.nan), graduated_ts=np.nan)
    tk.to_parquet(out / "tokens.parquet")
    rng = np.random.default_rng(0)
    dst = rng.integers(1, len(f), 3000)
    src = (dst * rng.random(3000)).astype(np.int32)      # earlier token -> later token
    np.savez_compressed(out / f"token_graph_{T}s.npz", mint=f.mint.to_numpy(), src=src,
                        dst=dst.astype(np.int32), w=np.ones(3000, np.float32))
    return out, f, tk


@pytest.mark.parametrize("use_labels", [False, True])
def test_score_mode_reproduces_test_scores(dirs, use_labels):
    """Scoring the test days with the saved models and statistics, labels removed, gives the training scores."""
    out, f, tk = dirs
    res = xg.run_checkpoint(T, SPLITS, (0, 1), "xgb_graph_dev", use_labels)
    assert "drained_now" not in res["features"] and "real_sol_frac" in res["features"]
    assert any(c.startswith("nb1_mean_") for c in res["features"])
    assert any(c.startswith("nbl_") for c in res["features"]) == use_labels

    # as for the final test set: labels and outcomes only in labels_final.parquet
    f.drop(columns=["label", "outcome_ts"]).to_parquet(out / f"features_{T}s.parquet")
    tk[["mint", "created_ts", "exclude"]].to_parquet(out / "tokens.parquet")
    tk.drop(columns=["created_ts", "exclude"]).to_parquet(out / "labels_final.parquet")
    n = xg.score_checkpoint(T, "xgb_graph_dev", "xgb_graph_sim", SPLITS["test"], False, use_labels)
    a, b = preds.read("xgb_graph_dev", T), preds.read("xgb_graph_sim", T)
    a_test = a[a.split == "test"].set_index("mint").sort_index()
    b_test = b[b.split == "final"].set_index("mint").sort_index()
    assert n == len(a_test)
    assert "label" not in b_test or b_test.label.isna().all()
    np.testing.assert_allclose(a_test[["score_s0", "score_s1"]], b_test[["score_s0", "score_s1"]], rtol=1e-6)


def test_score_mode_refuses_the_final_test_set_and_a_wrong_variant(dirs):
    xg.run_checkpoint(T, SPLITS, (0,), "xgb_graph_dev")
    with pytest.raises(SystemExit):
        xg.score_checkpoint(T, "xgb_graph_dev", "xgb_graph_final", ("2026-09-21", "2026-10-07"), False)
    with pytest.raises(SystemExit):
        xg.score_checkpoint(T, "xgb_graph_dev", "xgb_graph_lbl_sim", SPLITS["test"], False, use_labels=True)
