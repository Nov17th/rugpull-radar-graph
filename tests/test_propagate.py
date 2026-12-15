import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.data.graph_trades import files_covering
from src.graph.propagate import load, parse_day, propagate, run


def test_restart_reaches_a_wallet_without_direct_seed_history():
    B = sp.csr_matrix([[1, 1, 0], [0, 1, 1], [0, 0, 0]], dtype=float)
    seed = np.array([1, 0, 0])
    np.testing.assert_allclose(propagate(B, seed, 1, 0.5), [0.5, 0, 0])
    np.testing.assert_allclose(propagate(B, seed, 2, 0.5), [0.4375, 0.0625, 0])
    assert propagate(B, seed, 3, 0.5)[1] > 0
    np.testing.assert_allclose(propagate(B, seed, 3, 1), [0.5, 0, 0])


def test_source_files_use_interval_end_timestamps():
    paths = [f"part/trade/trade_202608{d}T120000.parquet" for d in ("14", "15", "16", "17")]
    assert files_covering(paths, parse_day("2026-08-15"), parse_day("2026-08-16")) == paths[1:3]


@pytest.fixture
def pilot(tmp_path):
    s = parse_day("2026-08-15")
    rows = [
        ("bad", "known", s - 7200, s - 3600, 0, False, None),
        ("excluded", "blocked", s - 7200, s - 3600, 0, True, None),
        ("future", "future_wallet", s - 7200, s + 1, 0, False, None),
        ("graduate", "good", s - 7200, None, 1, False, s - 1),
        ("self_grad", "self", s - 7200, None, 1, True, s - 1),
        ("boundary", "boundary_wallet", s - 7200, s, 0, False, None),
        ("target", "unknown", s + 100, None, 0, False, None),
    ]
    tok = pd.DataFrame(rows, columns=[
        "mint", "creator", "created_ts", "drain_ts", "label", "exclude", "graduated_ts"])
    tok["slot"], tok["tx_index"] = np.arange(len(tok)), 0
    tok["rug_ts"] = s - 10000  # TV3 must prefer drain_ts, not the earlier retrospective timestamp.
    tok["outcome_ts"] = s + 86400
    tok["grad_5s"] = tok.mint == "self_grad"
    tokens = tmp_path / "tokens.parquet"
    tok.to_parquet(tokens, index=False)
    trades = tmp_path / "trades"
    trades.mkdir()
    pd.DataFrame([
        ("target", "known", s + 100, 0),
        ("target", "known", s + 100, 0),  # Overlapping source files must not double count.
        ("target", "blocked", s + 101, 1),
        ("target", "future_wallet", s + 102, 2),
        ("target", "good", s + 103, 3),
        ("target", "self", s + 104, 4),
        ("target", "boundary_wallet", s + 105, 5),
        ("target", "late", s + 131, 31),
        ("bad", "late", s, 7200),  # Not an early edge, and not before the snapshot.
    ], columns=["mint", "wallet", "ts", "offset_s"]).to_parquet(trades / "part.parquet", index=False)
    return tokens, trades, tmp_path / "out"


def test_temporal_seeds_checkpoint_filtering_and_exclusions(pilot):
    tokens, trades, out = pilot
    report = run("2026-08-15", "2026-08-16", [1, 2, 3], 0.5, 7, 1, 2000,
                 [0, 30], tokens, trades, out, roles=True)
    f0 = pd.read_parquet(out / "graph_feats_0s_k1.parquet").iloc[0]
    f30 = pd.read_parquet(out / "graph_feats_30s_k1.parquet").iloc[0]
    assert f0.mint == "target"
    assert f0.g_cr_bad == 0
    assert f0.g_buy_bad_mean == 1
    assert f30.g_buy_bad_mean == pytest.approx(1 / 6)
    assert f30.g_buy_good_mean == pytest.approx(1 / 6)
    assert f30.g_n_known == 6
    assert f30.g_snp_n == 3
    assert f30.g_late_n == 3  # The offset=31 wallet must not be visible at t=30.
    assert report["scored_tokens"] == 1
    for k in (1, 2, 3):
        assert pd.read_parquet(out / f"graph_feats_30s_k{k}.parquet").mint.tolist() == ["target"]


def test_hub_filter_uses_only_historical_degree(pilot):
    tokens, trades, out = pilot
    tk = pd.read_parquet(tokens)
    extra = tk.iloc[[0]].copy()
    extra["mint"] = "second_bad"
    pd.concat([tk, extra], ignore_index=True).to_parquet(tokens, index=False)
    report = run("2026-08-15", "2026-08-16", [1], 0.5, 7, 1, 1, [0],
                 tokens, trades, out)
    f = pd.read_parquet(out / "graph_feats_0s_k1.parquet").iloc[0]
    assert f.g_buy_bad_mean == 0
    assert f.g_n_known == 0
    assert report["snapshots"][0]["hub_wallets_removed"] == 1
    assert report["snapshots"][0]["hub_edges_removed"] == 2


def test_last_days_tokens_keep_their_full_checkpoint(pilot):
    tokens, trades, out = pilot
    e = parse_day("2026-08-16")
    tk = pd.read_parquet(tokens)
    last = tk[tk.mint == "target"].copy()
    last["mint"], last["created_ts"] = "last_token", e - 10
    pd.concat([tk, last], ignore_index=True).to_parquet(tokens, index=False)
    pd.DataFrame([("last_token", "known", e + 15, 25)], columns=[
        "mint", "wallet", "ts", "offset_s"]).to_parquet(trades / "tail.parquet", index=False)
    run("2026-08-15", "2026-08-16", [1], 0.5, 7, 1, 2000, [30],
        tokens, trades, out)
    f = pd.read_parquet(out / "graph_feats_30s_k1.parquet").set_index("mint")
    assert f.loc["last_token", "g_buy_bad_mean"] == 0.5


def test_preflight_preserves_outputs_and_reports_missing_trades(pilot):
    tokens, trades, out = pilot
    with pytest.raises(FileNotFoundError, match="No trade Parquet"):
        load(0, parse_day("2026-08-16"), tokens, trades / "missing")
    out.mkdir()
    existing = out / "graph_feats_0s_k1.parquet"
    existing.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="Preserving existing"):
        run("2026-08-15", "2026-08-16", [1], 0.5, 7, 1, 2000, [0],
            tokens, trades, out)
    assert existing.read_bytes() == b"existing"
