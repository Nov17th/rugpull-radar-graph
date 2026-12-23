"""Metrics, the fast bootstrap and the final-test lock."""
from datetime import date

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.eval import metrics, recall_at_precision, top_precision, top_precision_per_day
from src.evaluate import Ranked, holm, paired_bootstrap, two_sided_p
from src.lock import require_unlock, touches_final
from src.data.hf_files import parse_day


def _data(n=400, seed=1, ties=True):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    s = y * 0.5 + rng.random(n)
    if ties:
        s = np.round(s, 1)      # many tied scores
    return y, s


@pytest.mark.parametrize("ties", [False, True])
def test_ranked_matches_sklearn(ties):
    y, s = _data(ties=ties)
    r = Ranked(y, s)
    assert r.ap() == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert r.roc() == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_weights_equal_duplicated_rows():
    y, s = _data()
    w = np.random.default_rng(2).integers(0, 4, len(y))
    yy, ss = np.repeat(y, w), np.repeat(s, w)
    r = Ranked(y, s)
    assert r.ap(w) == pytest.approx(average_precision_score(yy, ss), abs=1e-12)
    assert r.roc(w) == pytest.approx(roc_auc_score(yy, ss), abs=1e-12)


def test_bootstrap_equals_resampling_rows():
    """The weighted bootstrap gives the same deltas as concatenating the drawn hours (the former method)."""
    y, s0 = _data(600, 3)
    s1 = s0 + np.random.default_rng(4).normal(0, 0.3, len(y))
    block = np.arange(len(y)) // 25
    got = paired_bootstrap(y, s0, s1, block, 50, np.random.default_rng(0))
    rng, blocks, deltas = np.random.default_rng(0), np.unique(block), []
    for _ in range(50):
        idx = np.concatenate([np.where(block == b)[0] for b in rng.choice(blocks, size=len(blocks))])
        if y[idx].sum():
            deltas.append(average_precision_score(y[idx], s1[idx]) - average_precision_score(y[idx], s0[idx]))
    assert got["B"] == len(deltas)
    assert got["ci_low"] == pytest.approx(np.percentile(deltas, 2.5), abs=1e-12)
    assert got["ci_high"] == pytest.approx(np.percentile(deltas, 97.5), abs=1e-12)
    assert got["share_le_0"] == pytest.approx(np.mean(np.array(deltas) <= 0))


def test_two_sided_p_matches_the_95_interval():
    """p < 0.05 exactly when the percentile 95% interval excludes 0 (with B large enough for the +1 to vanish)."""
    rng = np.random.default_rng(5)
    for shift in np.linspace(-0.004, 0.004, 41):
        d = rng.normal(shift, 0.0015, 4000)
        lo, hi = np.percentile(d, [2.5, 97.5])
        excludes = lo > 0 or hi < 0
        p = two_sided_p(d)
        if abs(min((d <= 0).mean(), (d >= 0).mean()) - 0.025) > 0.002:   # skip the boundary itself
            assert (p < 0.05) == excludes
    # the case raised in review: interval [-0.0001, +0.0033] contains 0, so p must not be below 0.05
    d = np.r_[np.full(36, -0.0005), np.linspace(0.0001, 0.004, 964)]
    assert np.percentile(d, 2.5) < 0 and two_sided_p(d) >= 0.05


def test_top_precision_counts_ties_fractionally():
    y = np.array([1, 0, 1, 0, 0, 0])
    s = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])
    # top 2: the 0.9 positive + one of four tied rows holding one positive -> (1 + 1/4) / 2
    assert top_precision(y, s, 2) == pytest.approx(0.625)
    # per day: day 0 holds the first three rows, day 1 the rest
    ts = np.array([0, 0, 0, 86_400, 86_400, 86_400])
    assert top_precision_per_day(y, s, ts, k=1) == pytest.approx((1.0 + 0.0) / 2)


def test_recall_at_precision():
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([6, 5, 4, 3, 2, 1])
    assert recall_at_precision(y, s, 0.75) == pytest.approx(1.0)   # top 4: 3/4 precision, all positives
    assert recall_at_precision(y, s, 0.9) == pytest.approx(2 / 3)


def test_metrics_empty_and_one_class():
    m = metrics(np.array([]), np.array([]), 0.5, np.array([]))
    assert m["n"] == 0 and np.isnan(m["pr_auc"])
    m = metrics(np.zeros(5), np.arange(5), 0.5, np.zeros(5))
    assert np.isnan(m["pr_auc"]) and m["p_at_1pct"] == 0


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_final_test_lock():
    lo, hi = parse_day("2026-09-21").timestamp(), parse_day("2026-10-07").timestamp()
    dev_lo, dev_hi = parse_day("2026-08-24").timestamp(), parse_day("2026-08-28").timestamp()
    assert touches_final(lo, hi) and not touches_final(dev_lo, dev_hi)
    require_unlock(dev_lo, dev_hi, False, "dev")                     # development test set: never locked
    with pytest.raises(SystemExit):
        require_unlock(lo, hi, False, "final", today=date(2026, 12, 22))
    with pytest.raises(SystemExit):
        require_unlock(lo, hi, True, "final", today=date(2026, 12, 21))
    require_unlock(lo, hi, True, "final", today=date(2026, 12, 22))


def test_pair_subsets_split_creators_and_mayhem():
    import pandas as pd
    from src.evaluate import PAIR_SUBSETS
    d = pd.DataFrame({"is_new_creator": [1, 0, 0, 1, 0], "mayhem": [0, 1, 0, 1, 1]})
    n = {k: len(PAIR_SUBSETS[k](d)) for k in ("new_creator", "old_creator", "non_mayhem", "mayhem")}
    assert n == {"new_creator": 2, "old_creator": 3, "non_mayhem": 2, "mayhem": 3}
    assert PAIR_SUBSETS["mayhem"](d.drop(columns="mayhem")).empty
