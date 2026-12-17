"""Shared metrics for every model. The positive class is survival (label = 1).

Every number is computed on open, non-excluded tokens only (see docs/CONVENTIONS.md); filtering is done by the
caller. The MCC threshold is chosen on validation and reused unchanged on the test set.

Metrics:
  pr_auc         average precision, the primary metric
  roc_auc        secondary
  mcc            at the validation threshold
  p_top100_day   precision among the 100 highest survival scores of each day, averaged over days
  p_at_1pct      precision among the top 1% of scores (p_at_5pct: top 5%)
  r_at_p50       highest recall reachable with precision >= 0.5 (0 when no threshold reaches it)
Top-k precisions count tied scores fractionally (expected precision under a random order of the ties), so a
model with few distinct scores, such as a rule, is not helped or hurt by the order of the rows.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, precision_recall_curve, roc_auc_score

TOP_K_DAY = 100
TOP_FRACS = {"p_at_1pct": 0.01, "p_at_5pct": 0.05}
RECALL_AT_PRECISION = 0.5
DAY_S = 86_400


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold with the highest MCC, chosen on validation and reused on test."""
    qs = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 200)))
    scores = [matthews_corrcoef(y, p >= q) for q in qs]
    return float(qs[int(np.argmax(scores))])


def _defined(y: np.ndarray) -> bool:
    return len(y) > 0 and 0 < y.sum() < len(y)


def top_precision(y: np.ndarray, s: np.ndarray, k: int) -> float:
    """Precision among the k highest scores; the tie group at the cut counts by its share of positives."""
    n = len(y)
    if n == 0 or k <= 0:
        return float("nan")
    k = min(k, n)
    order = np.argsort(-s, kind="stable")
    cut = s[order[k - 1]]
    above = s > cut
    tied = s == cut
    expected = y[above].sum() + (k - above.sum()) * y[tied].mean()
    return float(expected / k)


def top_precision_per_day(y: np.ndarray, s: np.ndarray, created_ts: np.ndarray, k: int = TOP_K_DAY) -> float:
    """Mean over UTC days of the precision among each day's k highest scores."""
    day = np.asarray(created_ts) // DAY_S
    vals = [top_precision(y[day == d], s[day == d], k) for d in np.unique(day)]
    return float(np.mean(vals)) if vals else float("nan")


def recall_at_precision(y: np.ndarray, s: np.ndarray, target: float = RECALL_AT_PRECISION) -> float:
    if not _defined(y):
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, s)
    ok = precision >= target
    return float(recall[ok].max()) if ok.any() else 0.0


def metrics(y, p, thr: float, created_ts=None) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "base_rate": float(y.mean()) if len(y) else float("nan")}
    nan = float("nan")
    if _defined(y):
        out["pr_auc"] = float(average_precision_score(y, p))
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["mcc"] = float(matthews_corrcoef(y, p >= thr))
    else:
        out["pr_auc"] = out["roc_auc"] = out["mcc"] = nan
    for key, frac in TOP_FRACS.items():
        out[key] = top_precision(y, p, int(np.ceil(frac * len(y)))) if len(y) else nan
    out["r_at_p50"] = recall_at_precision(y, p)
    out["p_top100_day"] = top_precision_per_day(y, p, np.asarray(created_ts)) if created_ts is not None else nan
    return out


SUBSETS = {
    "all": lambda d: d,
    "new_creator": lambda d: d[d.is_new_creator == 1],
    "non_mayhem": lambda d: d[d.mayhem == 0] if "mayhem" in d else d.iloc[0:0],
    "mayhem": lambda d: d[d.mayhem == 1] if "mayhem" in d else d.iloc[0:0],
}


def report(df: pd.DataFrame, score_col: str, thr: float) -> dict:
    """Metrics per subset. df needs label, is_new_creator, created_ts and the score column; mayhem is optional.

    The keys "all" and "cold_start" (new creators) are kept for the scripts that already read them."""
    res = {}
    for name, pick in SUBSETS.items():
        d = pick(df)
        if name in ("mayhem", "non_mayhem") and "mayhem" not in df:
            continue
        res[name] = metrics(d["label"].to_numpy(), d[score_col].to_numpy(), thr, d["created_ts"].to_numpy())
    res["cold_start"] = res["new_creator"]
    return res
