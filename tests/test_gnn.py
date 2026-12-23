"""GNN baselines: message direction, epochs chosen on the last train day, and scoring with the saved models."""
import numpy as np
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")

import src.models.gbt as gbt  # noqa: E402
import src.models.gnn as gnn  # noqa: E402
import src.preds as preds  # noqa: E402
from tests.test_gbt import DAY, SPLITS  # noqa: E402
from tests.test_xgb_graph import T, dirs  # noqa: E402,F401  (fixture)

CPU = torch.device("cpu")


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(gnn, "GRID", {"lr": [0.01], "dropout": [0.2]})
    monkeypatch.setattr(gnn, "MAX_EPOCHS", 10)


@pytest.mark.parametrize("kind", ["sage", "bwgnn"])
def test_messages_only_flow_along_the_edges(kind):
    """Chain 0 -> 1 -> 2 (row = receiver): changing token 2 must not change tokens 0 and 1; token 0 reaches 2."""
    P = gnn.to_torch(sp.csr_matrix(([1.0, 1.0], ([1, 2], [0, 1])), shape=(3, 3)), CPU)
    torch.manual_seed(0)
    model = gnn.MODELS[kind](4, 0.0, hidden=32)
    x = torch.randn(3, 4)
    base = gnn.predict(model, x, P)
    later, earlier = x.clone(), x.clone()
    later[2] += 5
    earlier[0] += 5
    np.testing.assert_array_equal(gnn.predict(model, later, P)[:2], base[:2])
    assert gnn.predict(model, later, P)[2] != base[2]
    assert gnn.predict(model, earlier, P)[2] != base[2]


def test_beta_wavelets_order_2():
    """(1 - x/2)^2, (x/2)(1 - x/2), (x/2)^2 divided by B(1,3) = 1/3, B(2,2) = 1/6, B(3,1) = 1/3."""
    np.testing.assert_allclose(gnn.beta_thetas(2), [[3, -3, 0.75], [0, 3, -1.5], [0, 0, 0.75]])


def test_epochs_use_the_last_train_day_and_refit_uses_all_train(dirs, fast, monkeypatch):  # noqa: F811
    _, f, _ = dirs
    calls = []
    real = gnn.train

    def spy(kind, X, P, y, rows, params, seed, epochs=gnn.MAX_EPOCHS, stop=None):
        calls.append((rows, stop))
        return real(kind, X, P, y, rows, params, seed, epochs, stop)
    monkeypatch.setattr(gnn, "train", spy)
    gnn.run_checkpoint("sage", T, SPLITS, (0,), "sage_dev", CPU)
    (fit, stop), (full, none) = calls
    ts = f.created_ts.to_numpy()
    last = gbt.day_range(SPLITS["train"])[1] - DAY
    assert ts[fit].max() < last <= ts[stop].min() and none is None
    assert set(full) == set(fit) | set(stop)
    ok = (~f.exclude.astype(bool) & (f.open_t == 1)).to_numpy()
    assert ok[full].all()


@pytest.mark.parametrize("kind,use_labels", [("sage", False), ("sage", True), ("bwgnn", False)])
def test_score_mode_reproduces_test_scores(dirs, fast, kind, use_labels):  # noqa: F811
    """Scoring the test days with the saved models, labels removed, gives the training scores."""
    out, f, tk = dirs
    res = gnn.run_checkpoint(kind, T, SPLITS, (0, 1), "gnn_dev", CPU, use_labels)
    assert "drained_now" not in res["features"] and "label" not in res["features"]
    assert any(c.startswith("nbl_") for c in res["features"]) == use_labels
    f.drop(columns=["label", "outcome_ts"]).to_parquet(out / f"features_{T}s.parquet")
    tk[["mint", "created_ts", "exclude"]].to_parquet(out / "tokens.parquet")
    tk.drop(columns=["created_ts", "exclude"]).to_parquet(out / "labels_final.parquet")
    n = gnn.score_checkpoint(kind, T, "gnn_dev", "gnn_sim", SPLITS["test"], False, CPU, use_labels)
    a, b = preds.read("gnn_dev", T), preds.read("gnn_sim", T)
    a, b = a[a.split == "test"].set_index("mint").sort_index(), b[b.split == "final"].set_index("mint").sort_index()
    assert n == len(a) and list(a.index) == list(b.index)
    np.testing.assert_allclose(a[["score_s0", "score_s1"]], b[["score_s0", "score_s1"]], rtol=1e-5)
    assert not np.allclose(a.score_s0, a.score_s1)


def test_refuses_the_final_test_set_and_a_wrong_variant(dirs, fast):  # noqa: F811
    gnn.run_checkpoint("sage", T, SPLITS, (0,), "sage_dev", CPU)
    with pytest.raises(SystemExit):
        gnn.score_checkpoint("sage", T, "sage_dev", "x", ("2026-09-21", "2026-10-07"), False, CPU)
    with pytest.raises(SystemExit):
        gnn.score_checkpoint("bwgnn", T, "sage_dev", "x", SPLITS["test"], False, CPU)
    with pytest.raises(SystemExit):
        gnn.score_checkpoint("sage", T, "sage_dev", "x", SPLITS["test"], False, CPU, use_labels=True)
    with pytest.raises(SystemExit):
        gnn.run_checkpoint("sage", T, {**SPLITS, "test": ("2026-09-21", "2026-10-07")}, (0,), "x", CPU)


def test_labels_of_test_tokens_do_not_change_the_scores(dirs, fast):  # noqa: F811
    out, f, _ = dirs
    gnn.run_checkpoint("sage", T, SPLITS, (0,), "a", CPU)
    test = f.created_ts >= gbt.day_range(SPLITS["test"])[0]
    f.assign(label=f.label.where(~test, 1 - f.label)).to_parquet(out / f"features_{T}s.parquet")
    gnn.run_checkpoint("sage", T, SPLITS, (0,), "b", CPU)
    np.testing.assert_array_equal(preds.read("a", T).score_s0, preds.read("b", T).score_s0)
