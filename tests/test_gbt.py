"""GBT training loop: evaluation set, early stopping on the last train day, saved models, final scoring."""
import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev
import src.models.gbt as gbt
import src.preds as preds
from src.data.hf_files import parse_day

DAY = 86_400
D0 = parse_day("2026-08-15").timestamp()
SPLITS = {"train": ("2026-08-15", "2026-08-21"), "val": ("2026-08-22", "2026-08-24"),
          "test": ("2026-08-24", "2026-08-28")}


def features(n_per_day=150, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(13):                       # 15-27 Aug
        n = n_per_day
        x = rng.normal(size=n)
        label = (rng.random(n) < 1 / (1 + np.exp(-(2 * x - 2)))).astype(int)
        mx = rng.uniform(0, 5, n) * (rng.random(n) > 0.1)
        rows.append(pd.DataFrame({
            "mint": [f"m{d}_{i}" for i in range(n)], "creator": "c", "created_ts": D0 + d * DAY + rng.integers(0, DAY, n),
            "label": label, "exclude": rng.random(n) < 0.05, "is_new_creator": (rng.random(n) < 0.4).astype(int),
            "outcome_ts": 0, "open_t": (rng.random(n) < 0.8).astype(int), "x": x, "noise": rng.normal(size=n),
            "mayhem": (rng.random(n) < 0.1).astype(int), "drained_now": 0, "real_sol_max": mx,
            "real_sol_now": mx * rng.uniform(0.02, 1, n)}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    out = tmp_path / "processed" / "dev"
    out.mkdir(parents=True)
    monkeypatch.setattr(gbt, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(gbt, "OUT", out)
    monkeypatch.setattr(preds, "PREDS_DIR", tmp_path / "preds")
    monkeypatch.setattr(ev, "OUT", out)
    monkeypatch.setattr(ev, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(gbt, "GRID", {"learning_rate": [0.1], "max_leaf_nodes": [15], "l2_regularization": [0.0]})
    return out


def test_prepare_keeps_open_non_excluded_and_replaces_drained_now():
    df = gbt.prepare(features())
    assert df.open_t.eq(1).all() and not df.exclude.any()
    assert "drained_now" not in df and "real_sol_frac" in df
    assert df.loc[df.real_sol_max == 0, "real_sol_frac"].isna().all()
    assert gbt.prepare(df).equals(df)        # idempotent


def test_early_stopping_uses_last_train_day(monkeypatch):
    df = gbt.prepare(features())
    tr = gbt.split(df, SPLITS)["train"]
    fit, stop = gbt.es_parts(tr, SPLITS["train"], "last_day")
    last = parse_day("2026-08-20").timestamp()
    assert fit.created_ts.max() < last <= stop.created_ts.min()
    assert len(fit) + len(stop) == len(tr)
    seen = {}
    real_fit = gbt.HistGradientBoostingClassifier.fit

    def spy(self, X, y, **kw):
        seen["n_val"] = len(kw["X_val"])
        return real_fit(self, X, y, **kw)
    monkeypatch.setattr(gbt.HistGradientBoostingClassifier, "fit", spy)
    gbt._fit(fit, stop, ["x", "noise"], {"learning_rate": 0.1}, 0)
    assert seen["n_val"] == len(stop)


def test_score_saved_reproduces_test_scores_and_evaluation(dirs):
    """Scoring the test days with the saved models, labels removed, gives the training run's scores and metrics."""
    f = features()
    f.to_parquet(dirs / "features_60s.parquet")
    f[["mint", "created_ts"]].assign(n_trades_24h=1, grad_24h=False, creator_buy_share_pre_grad=0.0) \
        .to_parquet(dirs / "tokens.parquet")
    res = gbt.fit_report(gbt.load_table(60), 60, SPLITS, (0, 1), "gbt_baseline_dev")
    assert res["sizes"]["train_stop"]["n"] > 0
    f.drop(columns=["label"]).to_parquet(dirs / "features_60s.parquet")      # as for the final test set
    f[["mint", "label"]].to_parquet(dirs / "labels_final.parquet")
    n = gbt.score_saved(60, "gbt_baseline_dev", "gbt_baseline_sim", SPLITS["test"], False)
    a, b = preds.read("gbt_baseline_dev", 60), preds.read("gbt_baseline_sim", 60)
    a_test = a[a.split == "test"].set_index("mint").sort_index()
    b_test = b[b.split == "final"].set_index("mint").sort_index()
    assert n == len(a_test)
    assert b_test.label.isna().all()          # final rows carry no label
    np.testing.assert_allclose(a_test[["score_s0", "score_s1"]], b_test[["score_s0", "score_s1"]])

    f.to_parquet(dirs / "features_60s.parquet")
    ref = ev.evaluate("dev", ["gbt_baseline"], [], 0, [60], "test")
    f.drop(columns=["label"]).to_parquet(dirs / "features_60s.parquet")
    got = ev.evaluate("sim", ["gbt_baseline"], [], 0, [60], "final", labels=dirs / "labels_final.parquet")
    assert ref["models"] == got["models"]


def test_training_refuses_the_final_test_set(dirs):
    f = features()
    with pytest.raises(SystemExit):
        gbt.fit_report(f, 60, {**SPLITS, "test": ("2026-09-21", "2026-10-07")}, (0,), None)


def test_amb_view_keeps_one_version_of_history_columns():
    df = features().assign(cr_prev_grad=1, cr_prev_drain_rate=0.5, cr_prev_grad_ambgood=2,
                           cr_prev_drain_rate_ambgood=0.25)
    drop, good = gbt.prepare(df), gbt.prepare(df, amb="good")
    assert not any(c.endswith("_ambgood") for c in [*drop.columns, *good.columns])
    assert (drop.cr_prev_grad.eq(1).all(), drop.cr_prev_drain_rate.eq(0.5).all()) == (True, True)
    assert (good.cr_prev_grad.eq(2).all(), good.cr_prev_drain_rate.eq(0.25).all()) == (True, True)
    assert list(drop.columns) == [c for c in good.columns]   # same feature names, same order
    assert gbt.prepare(good, amb="good").equals(good)        # idempotent
    with pytest.raises(ValueError):
        gbt.prepare(df, amb="bad")
