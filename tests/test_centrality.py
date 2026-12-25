import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.graph.centrality import run, wallet_centrality
from src.graph.propagate import DAY_S, parse_day


def test_pagerank_and_hits_match_independent_dense_references():
    matrix = np.array([[1., 1.], [1., 0.]])
    B = sp.csr_matrix(np.vstack([matrix, [0., 0.]]))
    values, stats = wallet_centrality(B, iterations=500, tolerance=1e-12)
    adjacency = np.block([[np.zeros((2, 2)), matrix], [matrix.T, np.zeros((2, 2))]])
    transition = adjacency / adjacency.sum(axis=1, keepdims=True)
    stationary = np.linalg.solve(np.eye(4) - 0.85 * transition.T, np.full(4, 0.15 / 4))
    expected = stationary[:2] * (2 / stationary[:2].sum())
    np.testing.assert_allclose(values["pagerank"], np.r_[expected, 0.], atol=1e-10)
    u, _, _ = np.linalg.svd(matrix)
    expected = np.abs(u[:, 0]) * (2 / np.abs(u[:, 0]).sum())
    np.testing.assert_allclose(values["hits"], np.r_[expected, 0.], atol=1e-10)
    assert stats["pagerank_converged"] and stats["hits_converged"]


def test_future_inactive_nodes_cannot_change_historical_normalization():
    B = sp.csr_matrix([[1., 1.], [1., 0.]])
    base, _ = wallet_centrality(B)
    padded = sp.bmat([[B, sp.csr_matrix((2, 3))],
                      [sp.csr_matrix((4, 2)), sp.csr_matrix((4, 3))]], format="csr")
    extended, _ = wallet_centrality(padded)
    for method in base:
        np.testing.assert_array_equal(extended[method][:2], base[method])
        assert not extended[method][2:].any()


def test_empty_history_is_explicit_and_invalid_numerical_settings_fail():
    values, stats = wallet_centrality(sp.csr_matrix((3, 4)))
    assert not values["pagerank"].any() and not values["hits"].any()
    assert stats["active_wallets"] == 0 and stats["hits_iterations"] == 0
    with pytest.raises(ValueError, match="Require"):
        wallet_centrality(sp.csr_matrix([[1.]]), tolerance=np.inf)


def test_centrality_pipeline_is_past_only_and_checkpoint_visible(tmp_path):
    h = parse_day("2026-08-22")
    tok = pd.DataFrame({"mint": ["old0", "old1", "target", "empty"],
                        "creator": ["w0", "w1", "w0", "unseen"],
                        "created_ts": [h - 2 * DAY_S, h - 2 * DAY_S + 10, h + 100, h + 200],
                        "label": [0, 1, 0, 0]})
    tok["slot"], tok["tx_index"], tok["exclude"], tok["grad_5s"] = np.arange(4), 0, False, False
    tok["outcome_ts"], tok["drain_ts"], tok["graduated_ts"] = tok.created_ts + DAY_S, np.nan, np.nan
    tokens = tmp_path / "tokens.parquet"
    tok.to_parquet(tokens, index=False)
    trades = tmp_path / "trades"
    trades.mkdir()
    pd.DataFrame([("old0", "w1", h - 2 * DAY_S + 1, 1),
                  ("target", "w1", h + 101, 1), ("target", "future", h + 131, 31)],
                 columns=["mint", "wallet", "ts", "offset_s"]).to_parquet(trades / "part.parquet")
    out = tmp_path / "out"
    report = run("2026-08-22", "2026-08-23", tokens, trades, out)
    for method in ("pagerank", "hits"):
        a = pd.read_parquet(out / f"{method}_feats_0s.parquet").set_index("mint")
        b = pd.read_parquet(out / f"{method}_feats_30s.parquet").set_index("mint")
        c = pd.read_parquet(out / f"{method}_feats_60s.parquet").set_index("mint")
        assert pd.isna(a.loc["target", f"r_{method}_buyer_mean"])
        assert b.loc["target", f"r_{method}_buyer_mean"] > b.loc["target", f"r_{method}_creator"]
        assert c.loc["target", f"r_{method}_buyer_mean"] < b.loc["target", f"r_{method}_buyer_mean"]
        assert a.loc["empty", f"r_{method}_creator"] == 0
    assert len(report["outputs"]) == 8 and not report["outcome_seeded"]
