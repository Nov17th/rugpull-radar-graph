"""XGB-Graph baseline (after GADBench): GBT on the token's own features + features aggregated from neighbors.

Neighbors come from the directed, time-safe token-token graph (src/graph/token_graph.py). Aggregates of the
log-transformed, standardized features: 1-hop mean, 2-hop mean, 1-hop max, plus in-degree.
Neighbor labels are not used unless --label-feats is given.
The learner is the same as the GBT baseline (sklearn HistGradientBoosting, same grid), for a fair comparison.

Train mode saves, next to the GBT models, the train statistics used to standardize the features (and the train
label rate for --label-feats). Score mode (--load) reuses them and the saved models on another table without
retraining: this is how the final test set is scored on 22 Dec. The graph of that table is built first with
src.graph.token_graph.

--m-prev M trains on the graph built with `src.graph.token_graph --m-prev M` and adds _m<M> to the result
name (xgb_graph_m10_dev, ...), so the default models are kept. scripts/compare_m_prev.py compares the values.

Examples:
    python -m src.models.xgb_graph --tag dev --train ... --val ... --test ...
    python -m src.models.xgb_graph --tag dev --m-prev 10 --seeds 0
    PROC_OUT=final python -m src.graph.token_graph
    PROC_OUT=final python -m src.models.xgb_graph --load xgb_graph_dev --tag final --unlock-test
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from src import preds
from src.config import CHECKPOINTS, EXPERIMENTS, FINAL, SPLITS
from src.features.baseline_features import ID_COLS
from src.graph.token_graph import M_PREV, m_suffix
from src.lock import require_unlock
from src.models import gbt
from src.models.graph_common import load_nodes, scale_stats, transform
from src.models.label_feats import label_features, train_prior


def max_agg(A, X: np.ndarray, chunk_edges: int = 2_000_000) -> np.ndarray:
    """Row-wise max over in-neighbors; a node with no neighbor gets 0. Works in chunks to save memory."""
    n, f = X.shape
    out = np.zeros((n, f), dtype=np.float32)
    ptr, idx = A.indptr, A.indices
    start = 0
    while start < n:
        end = int(np.searchsorted(ptr, ptr[start] + chunk_edges, side="right")) - 1
        end = min(max(end, start + 1), n)
        lo, hi = ptr[start], ptr[end]
        if hi > lo:
            rows = np.arange(start, end)
            has = ptr[rows + 1] > ptr[rows]
            vals = X[idx[lo:hi]]
            red = np.maximum.reduceat(vals, (ptr[rows[has]] - lo), axis=0)
            out[rows[has]] = red
        start = end
    return out


def graph_table(t: int, splits: dict, use_labels: bool, restrict_k: int | None = None,
                stats: dict | None = None, m_prev: int = M_PREV) -> tuple[pd.DataFrame, dict]:
    """Scored tokens with their own and neighbor features, and the train statistics (computed when stats is None)."""
    df, cols, P, A, parts = load_nodes(t, splits, restrict_k, m_prev)
    X = df[cols].to_numpy(dtype=np.float64, na_value=np.nan)
    if stats is None:
        mu, sd = scale_stats(X, parts["train"])
        stats = {"cols": cols, "mu": mu, "sd": sd, "prior": train_prior(df, parts) if use_labels else None,
                 "m_prev": m_prev}
    elif stats["cols"] != cols:
        sys.exit(f"[{t}s] the feature columns differ from the ones the model was trained on")
    Xt = transform(X, stats["mu"], stats["sd"])
    mean1 = P @ Xt
    mean2 = P @ mean1
    mx1 = max_agg(A, Xt)
    indeg = np.diff(A.indptr)
    agg = pd.DataFrame(np.hstack([mean1, mean2, mx1]).astype(np.float32),
                       columns=[f"nb1_mean_{c}" for c in cols] + [f"nb2_mean_{c}" for c in cols]
                       + [f"nb1_max_{c}" for c in cols])
    agg["nb_indeg"] = indeg
    agg["nb_wdeg"] = np.asarray(A.sum(axis=1)).ravel()
    if use_labels:
        # label version: add neighbor labels known before the start of the creation hour
        L = label_features(A, df.mint.to_numpy(), stats["prior"])
        agg = pd.concat([agg, L], axis=1)
    full = pd.concat([df[[c for c in ID_COLS if c in df] + cols + ["in_eval"]], agg], axis=1)
    full = full[full.in_eval].drop(columns="in_eval").reset_index(drop=True)
    full["exclude"] = full["exclude"].astype(bool)
    if "label" in full:
        full["label"] = full["label"].astype(int)
    print(f"[{t}s] {len(full):,} scored tokens, {len(cols)} own features + {agg.shape[1]} neighbor features, "
          f"{np.mean(indeg > 0):.1%} of nodes have a neighbor", flush=True)
    return full, stats


def run_checkpoint(t: int, splits: dict, seeds, preds_name: str, use_labels: bool = False,
                   restrict_k: int | None = None, m_prev: int = M_PREV) -> dict:
    full, stats = graph_table(t, splits, use_labels, restrict_k, m_prev=m_prev)
    res = gbt.fit_report(full, t, splits, seeds, preds_name)
    joblib.dump(stats, gbt.MODELS_DIR / preds_name / f"{t}s_graph.joblib")
    return res


def score_checkpoint(t: int, load_name: str, out_name: str, score_range: tuple[str, str], unlock: bool,
                     use_labels: bool = False, restrict_k: int | None = None, split_name: str = "final",
                     m_prev: int = M_PREV) -> int:
    """Score the tokens created in score_range with the models and statistics saved under load_name."""
    require_unlock(*gbt.day_range(score_range), unlock, f"scoring {score_range[0]} - {score_range[1]}")
    f = gbt.MODELS_DIR / load_name / f"{t}s_graph.joblib"
    if not f.exists():
        sys.exit(f"no saved statistics for {load_name} at {t}s: rerun the training (python -m src.models.xgb_graph)")
    stats = joblib.load(f)
    if use_labels != (stats["prior"] is not None):
        sys.exit(f"{load_name} was trained {'with' if stats['prior'] is not None else 'without'} --label-feats")
    trained_m = stats.get("m_prev", M_PREV)  # models saved before --m-prev existed used the default
    if trained_m != m_prev:
        sys.exit(f"{load_name} was trained on the graph with --m-prev {trained_m}, not {m_prev}")
    lo, hi = gbt.day_range(score_range)
    files = sorted((gbt.MODELS_DIR / load_name).glob(f"{t}s_s*.joblib"))
    val = preds.read(load_name, t)
    if not files or val is None:
        sys.exit(f"no saved models or preds for {load_name} at {t}s: train it first")
    full, _ = graph_table(t, {"score": score_range}, use_labels, restrict_k, stats, m_prev)
    df = full[(full.created_ts >= lo) & (full.created_ts < hi)].reset_index(drop=True)
    for mf in files:  # same scoring as gbt.score_saved, on the table built here
        saved = joblib.load(mf)
        df[f"score_s{saved['seed']}"] = saved["model"].predict_proba(df[saved["cols"]])[:, 1] if len(df) else []
    preds.write(pd.concat([val[val.split == "val"], df.assign(split=split_name)], ignore_index=True), out_name, t)
    return len(df)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--label-feats", action="store_true", help="add known neighbor labels; result name gets _lbl")
    ap.add_argument("--restrict", type=int, metavar="K", help="score only tokens that have graph_feats_<t>s_k{K}")
    ap.add_argument("--load", metavar="MODEL_TAG", help="score mode: use the models saved as MODEL_TAG")
    ap.add_argument("--score", nargs=2, metavar=("START", "END"), default=list(FINAL["test"]),
                    help="score mode: creation range to score (default: final test set)")
    ap.add_argument("--split-name", default="final", help="score mode: value of the split column")
    ap.add_argument("--unlock-test", action="store_true", help="allow the final test set (from 22 Dec only)")
    ap.add_argument("--m-prev", type=int, default=M_PREV,
                    help=f"use the graph built with this many earlier tokens per wallet (default {M_PREV})")
    a = ap.parse_args()
    name = "xgb_graph" + ("_lbl" if a.label_feats else "") + m_suffix(a.m_prev)

    if a.load:
        for t in a.checkpoints:
            n = score_checkpoint(t, a.load, f"{name}_{a.tag}", tuple(a.score), a.unlock_test, a.label_feats,
                                 a.restrict, a.split_name, a.m_prev)
            print(f"[{t}s] scored {n:,} tokens with {a.load}", flush=True)
        return

    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    results = [run_checkpoint(t, splits, a.seeds, f"{name}_{a.tag}", a.label_feats, a.restrict, a.m_prev)
               for t in a.checkpoints]
    EXPERIMENTS.mkdir(exist_ok=True)
    out = EXPERIMENTS / f"{name}_{a.tag}.json"
    out.write_text(json.dumps({"splits": splits, "results": results}, indent=2, ensure_ascii=False))
    for r in results:
        v, s = r["summary"]["val"], r["summary"]["test"]
        print(f"{r['checkpoint_s']:>4}s val PR-AUC {v['all']['pr_auc'][0]:.3f} "
              f"(new creator {v['new_creator']['pr_auc'][0]:.3f}) | test PR-AUC {s['all']['pr_auc'][0]:.3f} "
              f"(new creator {s['new_creator']['pr_auc'][0]:.3f})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
