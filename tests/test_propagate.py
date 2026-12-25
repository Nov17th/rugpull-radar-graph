import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.data.graph_trades import files_covering
from src.graph.propagate import DAY_S, aggregate, feature_groups, load, parse_day, propagate, run, seed_snapshot

H = parse_day("2026-08-22")


@pytest.fixture
def sources():
    rows = [
        ("bad", H - 2 * DAY_S, 0, H - 2 * DAY_S + 3600, H - 2 * DAY_S + 3600, None, False),
        ("good", H - 2 * DAY_S, 1, H - DAY_S, None, None, False),
        ("neutral", H - 2 * DAY_S, 0, H - DAY_S, None, None, False),
        ("young_bad", H - 7200, 0, H - 3600, H - 3600, None, False),
        ("young_good", H - 7200, 1, H - 100, None, H - 100, False),
        ("boundary", H - DAY_S, 0, H - 3600, H - 3600, None, False),
        ("excluded", H - 2 * DAY_S, 0, H - 3600, H - 3600, None, True),
        ("future_outcome", H - 2 * DAY_S, 1, H + 1, None, None, False),
        ("overlap", H - 2 * DAY_S, 1, H - 2 * DAY_S + 5400,
         H - 2 * DAY_S + 3600, H - 2 * DAY_S + 5400, False),
        ("future_overlap", H - 2 * DAY_S, 0, H - 2 * DAY_S + 3600, H - 2 * DAY_S + 3600, H + 1, False),
    ]
    df = pd.DataFrame(rows, columns=["mint", "created_ts", "label", "outcome_ts",
                                     "drain_ts", "graduated_ts", "exclude"])
    df["grad_5s"] = False
    return df


def test_mature_reference_is_not_all_activity_or_only_positive_seeds(sources):
    mask, labels, prior, recent, stats = seed_snapshot(sources, H, np.ones(len(sources), dtype=bool))
    assert set(sources.loc[mask, "mint"]) == {"bad", "good", "neutral", "future_overlap"}
    np.testing.assert_array_equal(labels.sum(axis=0), [2, 1])
    np.testing.assert_allclose(prior, [0.5, 0.25])
    assert stats["resolved_sources"] == 4
    assert recent[sources.mint == "young_bad"].item() == 1
    assert recent[sources.mint == "excluded"].item() == 0


def test_overlap_policies_use_only_graduations_known_at_the_snapshot(sources):
    history = np.ones(len(sources), dtype=bool)
    base = seed_snapshot(sources, H, history)
    mask, labels, prior, _, _ = seed_snapshot(sources, H, history, "good-only")
    assert mask[sources.mint == "overlap"].item()
    np.testing.assert_array_equal(labels[sources.mint == "overlap"], [[0, 1]])
    np.testing.assert_allclose(prior, [2 / 5, 2 / 5])
    changed = sources.copy()
    changed.loc[changed.mint == "future_overlap", "graduated_ts"] = H + 100000
    other = seed_snapshot(changed, H, history)
    for a, b in zip(base[:4], other[:4]):
        np.testing.assert_array_equal(a, b)


def test_recent_drains_have_an_independent_strict_24_hour_interval(sources):
    df = sources.iloc[:4].copy()
    df["drain_ts"] = [H - DAY_S, H - DAY_S - 1, H, H - 1]
    _, _, _, recent, _ = seed_snapshot(df, H, np.ones(4, dtype=bool))
    np.testing.assert_array_equal(recent, [1, 0, 0, 1])


def test_shuffle_changes_both_outcomes_and_recent_events_without_changing_support(sources):
    history = np.ones(len(sources), dtype=bool)
    base = seed_snapshot(sources, H, history)
    shuffled = [seed_snapshot(sources, H, history, shuffle_seed=s) for s in range(3)]
    assert any(not np.array_equal(x[1], base[1]) for x in shuffled)
    assert any(not np.array_equal(x[3], base[3]) for x in shuffled)
    for result in shuffled:
        np.testing.assert_array_equal(result[0], base[0])
        np.testing.assert_array_equal(result[1].sum(axis=0), base[1].sum(axis=0))
        np.testing.assert_array_equal(result[2], base[2])
        assert result[3].sum() == base[3].sum()
    again = seed_snapshot(sources, H, history, shuffle_seed=0)
    for a, b in zip(again[:4], shuffled[0][:4]):
        np.testing.assert_array_equal(a, b)


def test_smoothing_formula_unseen_wallets_and_depth():
    B = sp.csr_matrix([[1, 1, 0], [0, 1, 1], [0, 0, 0]], dtype=float)
    labels = np.array([[1., 0.], [0., 0.], [0., 1.]])
    prior = np.array([1 / 3, 1 / 3])
    scores = propagate(B, labels, [1, 2, 3], 0.5, 5, prior)
    np.testing.assert_allclose(scores[1][0], [(1 + 5 / 3) / 7, (5 / 3) / 7])
    np.testing.assert_allclose(scores[1][2], prior)
    assert scores[2][1, 0] > scores[1][1, 0]
    for value in scores.values():
        assert np.isfinite(value).all() and (value >= 0).all() and (value <= 1).all()
    restarted = propagate(B, labels, [1, 3], 1, 5, prior)
    np.testing.assert_allclose(restarted[1], restarted[3])
    weak = propagate(B, labels, [1], 0.5, 2, prior)[1]
    strong = propagate(B, labels, [1], 0.5, 10, prior)[1]
    assert abs(strong[0, 0] - prior[0]) < abs(weak[0, 0] - prior[0])


def test_recent_shuffle_preserves_the_first_hour_observation_clock(sources):
    young = sources.iloc[[2]].copy()
    young["mint"], young["created_ts"], young["outcome_ts"] = "too_young", H - 60, H + DAY_S
    df = pd.concat([sources, young], ignore_index=True)
    fixed_zero = (df.created_ts >= H - 3600) | (df.created_ts < H - DAY_S - 3600)
    for seed in range(5):
        _, _, _, recent, _ = seed_snapshot(df, H, np.ones(len(df), dtype=bool), shuffle_seed=seed)
        assert not recent[fixed_zero].any()


def test_empty_seed_population_is_finite_and_explicit(sources):
    mask, labels, prior, _, stats = seed_snapshot(sources, H, np.zeros(len(sources), dtype=bool))
    assert not mask.any() and stats["resolved_sources"] == 0
    np.testing.assert_array_equal(prior, [0, 0])
    scores = propagate(sp.csr_matrix((2, len(sources))), labels, [1, 3], 0.5, 0, prior)
    np.testing.assert_array_equal(scores[3], np.zeros((2, 2)))


@pytest.fixture
def pilot(tmp_path):
    rows = [
        ("bad", "buyer", H - 2 * DAY_S, H - 2 * DAY_S + 3600, 0, False, None),
        ("good", "goodwallet", H - 2 * DAY_S + 10, None, 1, False, None),
        ("neutral", "neutralwallet", H - 2 * DAY_S + 20, None, 0, False, None),
        ("ambiguous", "ambig", H - 2 * DAY_S + 30, H - 2 * DAY_S + 3630,
         1, False, H - 2 * DAY_S + 5430),
        ("fresh", "fresh", H - 7200, H - 3600, 0, False, None),
        ("boundary", "boundary", H - DAY_S, H - DAY_S + 3600, 0, False, None),
        ("excluded", "blocked", H - 2 * DAY_S, H - 2 * DAY_S + 3600, 0, True, None),
        ("target", "probe", H + 100, None, 0, False, None),
    ]
    tok = pd.DataFrame(rows, columns=["mint", "creator", "created_ts", "drain_ts",
                                      "label", "exclude", "graduated_ts"])
    tok["outcome_ts"] = tok.created_ts + DAY_S
    tok.loc[tok.drain_ts.notna(), "outcome_ts"] = tok.drain_ts.dropna()
    tok.loc[tok.graduated_ts.notna(), "outcome_ts"] = tok.graduated_ts.dropna()
    tok["slot"], tok["tx_index"], tok["grad_5s"] = np.arange(len(tok)), 0, False
    tok["rug_ts"] = H - 1000000
    tokens, trades = tmp_path / "tokens.parquet", tmp_path / "trades"
    tok.to_parquet(tokens, index=False)
    trades.mkdir()
    pd.DataFrame([
        ("bad", "probe", H - 2 * DAY_S + 10, 10),
        ("target", "buyer", H + 100, 0),
        ("target", "buyer", H + 100, 0),
        ("target", "fresh", H + 101, 1),
        ("target", "boundary", H + 102, 2),
        ("target", "goodwallet", H + 103, 3),
        ("target", "blocked", H + 104, 4),
        ("target", "ambig", H + 105, 5),
        ("target", "late", H + 131, 31),
    ], columns=["mint", "wallet", "ts", "offset_s"]).to_parquet(trades / "part.parquet", index=False)
    return tokens, trades, tmp_path / "out"


def test_end_to_end_counts_roles_checkpoint_visibility_and_groups(pilot):
    tokens, trades, out = pilot
    report = run("2026-08-22", "2026-08-23", [1, 2, 3], 0.5, 7, 1, 2000,
                 [0, 30], tokens, trades, out)
    f0 = pd.read_parquet(out / "graph_feats_0s_k1_mature_l5_exclude.parquet").iloc[0]
    f30 = pd.read_parquet(out / "graph_feats_30s_k1_mature_l5_exclude.parquet").iloc[0]
    assert f0.g_cr_bad == pytest.approx(4 / 9)
    assert f0.g_cr_n_seed == 1 and f0.g_n_known == 2
    assert f30.g_n_known == 7 and f30.g_n_seed_sum == 3
    assert f30.g_drain_24h_sum == 2
    assert f30.g_snp_n == 3 and f30.g_late_n == 3
    assert report["snapshots"][0]["resolved_sources"] == 3
    groups = feature_groups(f30.index)
    assert "g_cr_deg" in groups["activity"] and "g_n_known" in groups["activity"]
    assert "g_buy_known_share" in groups["activity"]
    assert "g_cr_n_seed" in groups["seed_support"]
    assert "g_cr_drain_24h" in groups["recent_drain"]
    assert "g_cr_bad" in groups["trust"]
    assert set(sum(groups.values(), [])) == set(f30.index) - {"mint"}


def test_no_creator_removes_own_trades_and_creator_role_features(pilot):
    tokens, trades, out = pilot
    raw = pd.read_parquet(trades / "part.parquet")
    own = pd.DataFrame([("bad", "buyer", H - 2 * DAY_S, 0), ("target", "probe", H + 100, 0)],
                       columns=raw.columns)
    pd.concat([raw, own], ignore_index=True).to_parquet(trades / "part.parquet", index=False)
    tok, edges, _ = load(H - 7 * DAY_S, H + DAY_S, tokens, trades, no_creator=True)
    assert not (edges["w"] == tok.creator_w.to_numpy()[edges["m"]]).any()
    assert len(edges["w"]) == 8
    report = run("2026-08-22", "2026-08-23", [1], 0.5, 7, 1, 2000,
                 [0, 30], tokens, trades, out, no_creator=True)
    result = pd.read_parquet(out / report["outputs"][0]["file"]).iloc[0]
    assert report["no_creator"] and not any(c.startswith("g_cr_") for c in result.index)
    assert result.g_n_known == 0 and result.g_snp_n == 1


def test_no_creator_target_without_visible_traders_has_zero_counts():
    empty = np.array([], dtype=np.int64)
    result = aggregate(np.array([0]), np.array([0]), empty, empty, empty,
                       np.zeros((1, 2)), np.zeros(1), np.zeros(1), np.zeros(1),
                       include_creator=False).iloc[0]
    assert result.g_n_known == 0 and result.g_n_seed_sum == 0 and result.g_snp_n == 0
    assert np.isnan(result.g_bad_mean) and not any(c.startswith("g_cr_") for c in result.index)


def test_unresolved_activity_cannot_dilute_scores_at_any_depth(pilot):
    tokens, trades, out = pilot
    run("2026-08-22", "2026-08-23", [1, 2, 3], 0.5, 7, 1, 2000, [0], tokens, trades, out)
    tok = pd.read_parquet(tokens)
    extra = pd.concat([tok[tok.mint == "target"]] * 100, ignore_index=True)
    extra["mint"] = [f"unresolved_{i}" for i in range(100)]
    extra["created_ts"] = H - 7200 + np.arange(100)
    extra["outcome_ts"] = extra.created_ts + DAY_S
    pd.concat([tok, extra], ignore_index=True).to_parquet(tokens, index=False)
    second = out.parent / "extra_activity"
    run("2026-08-22", "2026-08-23", [1, 2, 3], 0.5, 7, 1, 2000, [0], tokens, trades, second)
    for k in (1, 2, 3):
        name = f"graph_feats_0s_k{k}_mature_l5_exclude.parquet"
        a, b = (pd.read_parquet(p / name).iloc[0] for p in (out, second))
        assert b.g_cr_deg == a.g_cr_deg + 100
        assert b.g_cr_n_seed == a.g_cr_n_seed
        np.testing.assert_allclose([a.g_cr_bad, a.g_cr_good], [b.g_cr_bad, b.g_cr_good])


def test_last_token_keeps_checkpoint_trades_after_exclusive_creation_end(pilot):
    tokens, trades, out = pilot
    tok = pd.read_parquet(tokens)
    last = tok[tok.mint == "target"].copy()
    end = H + DAY_S
    last["mint"], last["created_ts"], last["outcome_ts"] = "last", end - 10, end + DAY_S
    pd.concat([tok, last], ignore_index=True).to_parquet(tokens, index=False)
    pd.DataFrame([("last", "buyer", end + 15, 25)], columns=[
        "mint", "wallet", "ts", "offset_s"]).to_parquet(trades / "tail.parquet", index=False)
    run("2026-08-22", "2026-08-23", [1], 0.5, 7, 1, 2000, [30], tokens, trades, out)
    f = pd.read_parquet(out / "graph_feats_30s_k1_mature_l5_exclude.parquet").set_index("mint")
    assert f.loc["last", "g_buy_n_seed_mean"] == 1
    assert f.loc["last", "g_late_n"] == 1


def test_subrange_preserves_first_seen_edges_at_the_lookback_boundary(pilot):
    tokens, trades, out = pilot
    tok = pd.read_parquet(tokens)
    crossing = tok[tok.mint == "bad"].copy()
    crossing["mint"], crossing["creator"], crossing["created_ts"] = "crossing", "probe", H - 2 * DAY_S - 10
    crossing["drain_ts"] = crossing.created_ts + 3600
    crossing["outcome_ts"] = crossing.drain_ts
    earlier = tok[tok.mint == "target"].copy()
    earlier["mint"], earlier["creator"], earlier["created_ts"] = "earlier", "earlier_probe", H - DAY_S + 100
    earlier["outcome_ts"] = earlier.created_ts + DAY_S
    pd.concat([tok, crossing, earlier], ignore_index=True).to_parquet(tokens, index=False)
    c = H - 2 * DAY_S - 10
    pd.DataFrame([
        ("crossing", "buyer", c + 1, 1),
        ("crossing", "buyer", c + 20, 20),
        ("crossing", "probe", c + 25, 25),
    ], columns=["mint", "wallet", "ts", "offset_s"]).to_parquet(trades / "crossing.parquet", index=False)
    broad, narrow = out / "broad", out / "narrow"
    for start, folder in (("2026-08-21", broad), ("2026-08-22", narrow)):
        run(start, "2026-08-23", [1, 2, 3], 0.5, 2, 1, 2000, [0, 30], tokens, trades, folder)
    for k in (1, 2, 3):
        for t in (0, 30):
            name = f"graph_feats_{t}s_k{k}_mature_l5_exclude.parquet"
            a, b = (pd.read_parquet(folder / name).set_index("mint").loc[["target"]]
                    for folder in (broad, narrow))
            pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12)


def test_preserves_existing_outputs_and_requires_time_certain_drain(pilot):
    tokens, trades, out = pilot
    out.mkdir()
    existing = out / "graph_feats_0s_k1_mature_l5_exclude.parquet"
    existing.write_bytes(b"preserve")
    with pytest.raises(FileExistsError, match="Preserving existing"):
        run("2026-08-22", "2026-08-23", [1], 0.5, 7, 1, 2000, [0], tokens, trades, out)
    assert existing.read_bytes() == b"preserve"
    pd.read_parquet(tokens).drop(columns=["drain_ts"]).to_parquet(tokens, index=False)
    with pytest.raises(ValueError, match="rug_ts cannot replace"):
        run("2026-08-22", "2026-08-23", [1], 0.5, 7, 1, 2000, [0], tokens, trades, out / "new")


def test_final_lock_is_checked_before_opening_inputs(tmp_path):
    with pytest.raises(SystemExit, match="final test set"):
        run("2026-09-21", "2026-09-22", [1], 0.5, 7, 1, 2000, [0],
            tmp_path / "not-opened.parquet", tmp_path, tmp_path / "out")


def test_retrospective_drain_timestamp_cannot_enter_recent_count(pilot):
    tokens, trades, out = pilot
    tok = pd.read_parquet(tokens)
    tok.loc[tok.mint == "bad", "drain_ts"] -= 1
    tok.to_parquet(tokens, index=False)
    with pytest.raises(ValueError, match="time-certain drain_ts"):
        run("2026-08-22", "2026-08-23", [1], 0.5, 7, 1, 2000, [0], tokens, trades, out)


def test_source_files_use_interval_end_timestamps():
    paths = [f"part/trade/trade_202608{d}T120000.parquet" for d in ("14", "15", "16", "17")]
    assert files_covering(paths, parse_day("2026-08-15"), parse_day("2026-08-16")) == paths[1:3]
