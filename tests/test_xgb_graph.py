"""XGB-Graph: neighbor features, training through the GBT loop, and scoring with the saved models."""
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import src.graph.token_graph as tg
import src.models.gbt as gbt
import src.models.graph_common as gc
import src.models.label_feats as lf
import src.models.xgb_graph as xg
import src.preds as preds
from src.graph.propagate import history_graph, seed_snapshot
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
    """One wallet trades a token every hour: token i links from the m_prev tokens just before it."""
    e = pd.DataFrame({"w": 0, "m": np.arange(6), "created_ts": 1_000 + 3_600 * np.arange(6), "off": 0})
    g = tg.build(e, 60, m_prev)
    assert len(g) == n_edges
    assert (g.src < g.dst).all() and (g.dst - g.src <= m_prev).all()


def reference_build(e, t, m_prev):
    """The rule of token_graph.build, one link at a time, with the wallet history taken from the main model."""
    ed = e.assign(ts=e.created_ts + e.off).sort_values(["ts", "w", "m"])
    ed = {c: ed[c].to_numpy() for c in ("w", "m", "ts")}
    pairs = []
    for hour, links in e[e.off <= t].groupby(e.created_ts // 3600 * 3600):
        B = history_graph(ed, hour, tg.WINDOW_S, tg.HUB_MAX, e.w.max() + 1, e.m.max() + 1)[0]
        for i in links.itertuples():
            past = e[(e.w == i.w) & e.m.isin(B[i.w].indices)]
            past = past.assign(ts=past.created_ts + past.off).sort_values(["ts", "m"])
            pairs += [(j, i.m) for j in past.m.tail(m_prev)]
    g = pd.DataFrame(pairs, columns=["src", "dst"], dtype=e.m.dtype)
    return g.groupby(["src", "dst"], as_index=False).size().rename(columns={"size": "w"})


@pytest.mark.parametrize("seed", range(5))
def test_build_follows_the_history_of_the_main_model(seed, monkeypatch):
    """Random wallets, tokens seconds to a day apart, entries exactly when an hour starts, and hubs."""
    rng = np.random.default_rng(seed)
    monkeypatch.setattr(tg, "HUB_MAX", 5)
    e = pd.DataFrame({"w": rng.integers(0, 25, 900), "m": rng.integers(0, 150, 900)}).drop_duplicates(["w", "m"])
    created = 1_000_000 // 3600 * 3600 - 60 + rng.choice([0, 60, 600, 3_600, 90_000], 150).cumsum()
    e = e.assign(m=e.m.astype(np.int32), created_ts=created[e.m], off=rng.choice([0, 1, 60, 300], len(e)))
    e = e.reset_index(drop=True)
    _, first, end = tg.wallet_history(e)
    assert 0 < (end - first > tg.HUB_MAX).mean() < 1
    for t in (0, 60, 300):
        for m_prev in (1, 3, 50):
            pd.testing.assert_frame_equal(tg.build(e, t, m_prev), reference_build(e, t, m_prev))


def test_history_covers_seven_days_and_ends_when_the_hour_starts():
    """A token is created 100 s after an hour starts. The wallet entered its earlier tokens one second before the seven
    days, on their first second, one second before the hour, and when it starts. Only the second and third count."""
    hour = 3_600 * 3_000
    e = pd.DataFrame({"w": 0, "m": range(5), "created_ts": [hour - tg.WINDOW_S - 201, hour - tg.WINDOW_S - 200,
                                                            hour - 201, hour - 200, hour + 100],
                      "off": [200, 200, 200, 200, 0]})
    for t in (0, 60, 300):
        g = tg.build(e, t)
        assert list(g[g.dst == 4].src) == [1, 2]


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


def test_known_outcomes_follow_the_rule_of_the_main_model(tmp_path, monkeypatch):
    """Classes of 300 random neighbors at five hours, against seed_snapshot of the main model."""
    monkeypatch.setattr(lf, "OUT", tmp_path)
    rng, n, start = np.random.default_rng(0), 300, 500_000 * 3_600
    created = start + 900 * np.arange(n)
    drained, graduated, traded = rng.random(n) < 0.5, rng.random(n) < 0.2, rng.random(n) < 0.3
    graduated_ts = np.where(graduated, created + rng.integers(6, 110_000, n), np.nan)
    in_a_day = graduated_ts <= created + 86_400
    tok = pd.DataFrame({
        "mint": [f"t{k}" for k in range(n)], "created_ts": created, "graduated_ts": graduated_ts,
        "label": (in_a_day | (~drained & traded)).astype(int), "exclude": rng.random(n) < 0.1, "grad_5s": False,
        "drain_ts": np.where(drained, created + 3_600, np.nan),
        "outcome_ts": np.where(in_a_day, graduated_ts, created + np.where(drained, 3_600, 86_400))})
    hours = [start + 3_600 * k for k in (25, 40, 60, 74, 110)]
    new = pd.DataFrame({"mint": [f"i{k}" for k in range(5)], "created_ts": [h + 59 for h in hours], "exclude": False})
    nodes = pd.concat([tok, new])
    nodes.to_parquet(tmp_path / "tokens.parquet")
    A = np.zeros((n + 5, n + 5))
    A[n:, :n] = 1  # every old token is a neighbor of the five new ones
    W = lf.known_split(sp.csr_matrix(A), nodes.mint.to_numpy())
    seen = np.zeros(5)
    for k, h in enumerate(hours):
        eligible, labels, _, recent, _ = seed_snapshot(tok, h, np.ones(n, dtype=bool))
        got = {c: W[c][n + k].toarray().ravel()[:n] > 0 for c in W}
        np.testing.assert_array_equal(got["bad"], labels[:, 0] > 0)
        np.testing.assert_array_equal(got["good"], labels[:, 1] > 0)
        np.testing.assert_array_equal(got["dead"], eligible & (labels.sum(axis=1) == 0))
        np.testing.assert_array_equal(got["drain_24h"], recent > 0)
        left_out = ~(got["good"] | got["bad"] | got["dead"] | got["unknown"])
        assert not (left_out & eligible).any()
        seen += [got[c].sum() for c in ("good", "bad", "dead", "drain_24h")] + [left_out.sum()]
    assert (seen > 0).all()


def test_label_features_of_one_token(tmp_path, monkeypatch):
    """Five neighbors: one good, one bad, two dead (one of them with weight 2), one unknown."""
    monkeypatch.setattr(lf, "OUT", tmp_path)
    h, never = 500 * 3600, np.nan
    old = h - 100_000
    pd.DataFrame({"mint": list("abcdei"), "created_ts": [old, old, old, old, h - 7_200, h + 60], "exclude": False,
                  "label": [1, 0, 0, 0, 0, 0],
                  "outcome_ts": [old + 86_400, old + 3_600, old + 86_400, old + 86_400, h - 3_600, h + 3_660],
                  "drain_ts": [never, old + 3_600, never, never, h - 3_600, never],
                  "graduated_ts": never}).to_parquet(tmp_path / "tokens.parquet")
    A = sp.csr_matrix((np.array([1.0, 1, 1, 2, 1]), (np.full(5, 5), np.arange(5))), shape=(6, 6))
    f = lf.label_features(A, np.array(list("abcdei"), dtype=object), prior=0.1).iloc[5]
    # unknown neighbor e has no neighbor of its own, so its estimate is the prior
    expected = {"nbl_good_w": 1, "nbl_bad_w": 1, "nbl_drain_24h_w": 1, "nbl_known_frac": 5 / 6, "nbl_good_rate": 1 / 5,
                "nbl_bad_rate": 1 / 5, "nbl_lp1": (1 + 0.1 + 0.1) / 7, "nbl_lp3": (1 + 0.1 + 0.1) / 7}
    assert f.to_dict() == pytest.approx(expected)


def test_wallet_history_counts_match_the_graph(monkeypatch):
    """scripts/wallet_history.py: sum of min(n_prev, M) over non-hub links = total edge weight of the graph."""
    spec = importlib.util.spec_from_file_location(
        "wallet_history", Path(__file__).resolve().parents[1] / "scripts" / "wallet_history.py")
    wh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wh)
    monkeypatch.setattr(wh, "HUB_MAX", 6)
    monkeypatch.setattr(tg, "HUB_MAX", 6)
    rng = np.random.default_rng(1)
    m = np.repeat(np.arange(400), 4)
    e = pd.DataFrame({"w": rng.integers(0, 60, len(m)), "m": m, "created_ts": 1_000_000 + 3_000 * m,
                      "off": rng.integers(0, 400, len(m))}).drop_duplicates(["w", "m"])
    for t in (60, 300):
        n_prev, hub = wh.history_counts(e, t)
        assert hub.any() and (n_prev > 3).any()
        for mp in (1, 3, 5, 10):
            assert np.minimum(n_prev[~hub], mp).sum() == tg.build(e, t, mp).w.sum()
