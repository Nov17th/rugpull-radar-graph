"""Error analysis: outcome types, error rates, gain by early buyers and the listed tokens."""
import numpy as np
import pandas as pd

import src.error_analysis as ea
import src.evaluate as ev
import src.preds as preds
from tests.test_gbt import features

T = 60


def run(folder, monkeypatch, split: str) -> dict[str, pd.DataFrame]:
    """Analyse a good model against a weak one. For the final split, only labels_final.parquet has the outcomes."""
    folder.mkdir()
    monkeypatch.setattr(preds, "PREDS_DIR", folder / "preds")
    monkeypatch.setattr(ev, "OUT", folder)
    monkeypatch.setattr(ea, "EXPERIMENTS", folder)
    rng = np.random.default_rng(1)
    f = features()
    f[ea.FEATURES] = 1.0
    f["n_wallets_other"] = rng.integers(0, 40, len(f))
    f.to_parquet(folder / f"features_{T}s.parquet")

    survived, coin = f.label == 1, rng.random(len(f)) < 0.5
    outcomes = f[["mint", "label"]].assign(grad_24h=survived & coin, drained_1h=~survived & coin, n_trades_24h=1,
                                           max_real_sol_24h=rng.uniform(0, 0.3, len(f)),
                                           creator_buy_share_pre_grad=0.0)
    final = split == "final"
    outcomes.to_parquet(folder / ("labels_final.parquet" if final else "tokens.parquet"))
    if final:
        f[["mint"]].to_parquet(folder / "tokens.parquet")

    is_val = f.created_ts < f.created_ts.quantile(0.4)
    p = f.assign(split=np.where(is_val, "val", split), label=f.label.where(is_val | (not final)))
    for model, noise in (("good", 0.5), ("weak", 3.0)):
        preds.write(p.assign(score_s0=f.label + rng.normal(0, noise, len(f))), f"{model}_dev", T)
    return ea.analyse("good", "weak", "dev", split, [T], B=20)


def test_outcome_type():
    d = pd.DataFrame({"label": [1, 1, 0, 0, 0], "grad_24h": [True, False, False, False, False],
                      "drained_1h": [True, False, True, False, False], "max_real_sol_24h": [5, 1, 0.01, 0.01, 2]})
    assert list(ea.outcome_type(d)) == ea.OUTCOMES


def test_tables(tmp_path, monkeypatch):
    res = run(tmp_path / "dev", monkeypatch, "test")
    outcomes, buyers, tokens = res["outcomes"], res["buyers"].set_index("creators"), res["tokens"]
    assert list(outcomes.outcome) == ea.OUTCOMES
    assert (outcomes.error_rate < outcomes.error_rate_ref).all()
    n = buyers.groupby("creators").n.sum()
    assert n["all"] == n["new"] + n["known"] == outcomes.n.sum()
    assert np.allclose(buyers["diff"], buyers.pr_auc - buyers.pr_auc_ref) and (buyers.loc["all", "diff"] > 0).all()
    failed = tokens.outcome.isin(ea.OUTCOMES[2:])
    assert tokens[failed].score.min() > tokens[~failed].score.max()
    assert len(list((tmp_path / "dev").glob("errors_good_vs_weak_dev_*.csv"))) == 3


def test_final_split_reads_outcomes_from_labels_file(tmp_path, monkeypatch):
    dev, final = run(tmp_path / "dev", monkeypatch, "test"), run(tmp_path / "final", monkeypatch, "final")
    for name in dev:
        pd.testing.assert_frame_equal(dev[name], final[name])
