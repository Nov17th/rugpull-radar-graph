"""XGB-Graph: neighbor features, training through the GBT loop, and scoring with the saved models."""
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import src.graph.token_graph as tg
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


def test_m_suffix():
    assert tg.m_suffix(tg.M_PREV) == ""
    assert tg.m_suffix(3) == "_m3"
    with pytest.raises(ValueError):
        tg.m_suffix(0)


@pytest.mark.parametrize("m_prev,n_edges", [(1, 5), (3, 12), (5, 15)])
def test_build_links_at_most_m_prev_earlier_tokens(m_prev, n_edges):
    """One wallet trades six tokens in a row: token i links from the m_prev tokens just before it."""
    e = pd.DataFrame({"w": 0, "m": np.arange(6), "created_ts": 1_000 + 60 * np.arange(6), "off": 0})
    g = tg.build(e, 60, m_prev)
    assert len(g) == n_edges
    assert (g.src < g.dst).all() and (g.dst - g.src <= m_prev).all()


def reference_build(e, t, m_prev):
    """The first pandas version of token_graph.build (simple, but needs several copies of every edge in memory)."""
    d = e[e.off <= t].sort_values(["w", "m"], kind="stable").reset_index(drop=True)
    prior = d.groupby("w").cumcount().to_numpy()
    w, m, ts = d.w.to_numpy(), d.m.to_numpy(), d.created_ts.to_numpy()
    out = []
    for lag in range(1, m_prev + 1):
        ok = np.zeros(len(d), dtype=bool)
        ok[lag:] = (w[lag:] == w[:-lag]) & (ts[lag:] - ts[:-lag] <= tg.WINDOW_S) & (prior[lag:] <= tg.HUB_MAX)
        idx = np.where(ok)[0]
        out.append(pd.DataFrame({"src": m[idx - lag], "dst": m[idx]}))
    g = pd.concat(out, ignore_index=True)
    g = g[g.src != g.dst]
    return g.groupby(["src", "dst"], as_index=False).size().rename(columns={"size": "w"})


@pytest.mark.parametrize("seed", range(5))
def test_build_matches_the_reference(seed, monkeypatch):
    """Random wallets, tokens, times and hubs: same edges, weights, order and dtypes as the reference."""
    rng = np.random.default_rng(seed)
    monkeypatch.setattr(tg, "HUB_MAX", 4)
    e = pd.DataFrame({"w": rng.integers(0, 20, 600), "m": rng.integers(0, 150, 600)}).drop_duplicates(["w", "m"])
    # creation times follow the node order in the pipeline; here every third seed shuffles them too
    ts = e.m.to_numpy() * 40_000 if seed % 3 else rng.integers(0, 20 * 86_400, len(e))
    e = e.assign(m=e.m.astype(np.int32), created_ts=ts, off=rng.integers(0, 400, len(e)))
    for m_prev in (1, 3, 5, 10, 50):
        for t in (0, 60, 300):
            got, want = tg.build(e, t, m_prev), reference_build(e, t, m_prev)
            pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True))


def test_m_prev_reads_its_own_graph_and_guards_scoring(dirs):
    """--m-prev 3 trains on token_graph_<t>s_m3.npz; its models refuse to score with another graph."""
    out, f, tk = dirs
    g = np.load(out / f"token_graph_{T}s.npz", allow_pickle=True)
    keep = slice(0, 1000)   # a different graph, so reading the wrong file would change the features
    np.savez_compressed(out / f"token_graph_{T}s_m3.npz", mint=g["mint"], src=g["src"][keep], dst=g["dst"][keep],
                        w=g["w"][keep])
    xg.run_checkpoint(T, SPLITS, (0,), "xgb_graph_m3_dev", m_prev=3)
    assert joblib.load(gbt.MODELS_DIR / "xgb_graph_m3_dev" / f"{T}s_graph.joblib")["m_prev"] == 3
    xg.run_checkpoint(T, SPLITS, (0,), "xgb_graph_dev")
    a, b = preds.read("xgb_graph_m3_dev", T), preds.read("xgb_graph_dev", T)
    assert not np.allclose(a.sort_values("mint").score_s0, b.sort_values("mint").score_s0)
    with pytest.raises(SystemExit):
        xg.score_checkpoint(T, "xgb_graph_m3_dev", "xgb_graph_sim", SPLITS["test"], False)
    with pytest.raises(SystemExit):
        xg.score_checkpoint(T, "xgb_graph_dev", "xgb_graph_sim", SPLITS["test"], False, m_prev=3)
    n = xg.score_checkpoint(T, "xgb_graph_m3_dev", "xgb_graph_m3_sim", SPLITS["test"], False, m_prev=3)
    s = preds.read("xgb_graph_m3_sim", T)
    np.testing.assert_allclose(a[a.split == "test"].set_index("mint").sort_index().score_s0,
                               s[s.split == "final"].set_index("mint").sort_index().score_s0, rtol=1e-6)
    assert n == (a.split == "test").sum()


def test_wallet_history_counts_match_the_graph(monkeypatch):
    """scripts/wallet_history.py: sum of min(n_prev, M) over non-hub links = total edge weight of the graph."""
    spec = importlib.util.spec_from_file_location(
        "wallet_history", Path(__file__).resolve().parents[1] / "scripts" / "wallet_history.py")
    wh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wh)
    monkeypatch.setattr(tg, "HUB_MAX", 6)
    monkeypatch.setattr(wh, "HUB_MAX", 6)
    rng = np.random.default_rng(1)
    m = np.repeat(np.arange(400), 4)
    e = pd.DataFrame({"w": rng.integers(0, 60, len(m)), "m": m, "created_ts": 1_000_000 + 3_000 * m,
                      "off": rng.integers(0, 400, len(m))}).drop_duplicates(["w", "m"])
    for t in (60, 300):
        n_prev, hub = wh.history_counts(e, t)
        assert hub.any() and (n_prev > 3).any()
        for mp in (1, 3, 5, 10):
            assert np.minimum(n_prev[~hub], mp).sum() == tg.build(e, t, mp).w.sum()
