"""XGB-Graph baseline (after GADBench): GBT on the token's own features + features aggregated from neighbors.

Neighbors come from the directed, time-safe token-token graph (src/graph/token_graph.py). Aggregates of the
log-transformed, standardized features: 1-hop mean, 2-hop mean, 1-hop max, plus in-degree.
Neighbor labels are not used unless --label-feats is given.
The learner is the same as the GBT baseline (sklearn HistGradientBoosting, same grid), for a fair comparison.

Example:
    python -m src.models.xgb_graph --tag dev --train ... --val ... --test ...
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import CHECKPOINTS, EXPERIMENTS, SPLITS
from src.features.baseline_features import ID_COLS
from src.models.gbt import fit_report
from src.models.graph_common import load_nodes, transform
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


def run_checkpoint(t: int, splits: dict, seeds, preds_name: str, use_labels: bool = False,
                   restrict_k: int | None = None) -> dict:
    df, cols, P, A, parts = load_nodes(t, splits, restrict_k)
    X = df[cols].to_numpy(dtype=np.float64, na_value=np.nan)
    Xt = transform(X, parts["train"])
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
        L = label_features(A, df.mint.to_numpy(), train_prior(df, parts))
        agg = pd.concat([agg, L], axis=1)
    full = pd.concat([df[ID_COLS + cols + ["in_eval"]], agg], axis=1)
    full = full[full.in_eval].drop(columns="in_eval").reset_index(drop=True)
    full["exclude"] = full["exclude"].astype(bool)
    full["label"] = full["label"].astype(int)
    print(f"[{t}s] {len(full):,} scored tokens, {len(cols)} own features + {agg.shape[1]} neighbor features, "
          f"{np.mean(indeg > 0):.1%} of nodes have a neighbor", flush=True)
    return fit_report(full, t, splits, seeds, preds_name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--label-feats", action="store_true", help="add known neighbor labels; result name gets _lbl")
    ap.add_argument("--restrict", type=int, metavar="K", help="score only tokens that have graph_feats_<t>s_k{K}")
    a = ap.parse_args()
    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    name = "xgb_graph" + ("_lbl" if a.label_feats else "")
    results = [run_checkpoint(t, splits, a.seeds, f"{name}_{a.tag}", a.label_feats, a.restrict) for t in a.checkpoints]
    EXPERIMENTS.mkdir(exist_ok=True)
    out = EXPERIMENTS / f"{name}_{a.tag}.json"
    out.write_text(json.dumps({"splits": splits, "results": results}, indent=2, ensure_ascii=False))
    for r in results:
        s = r["summary"]["test"]
        print(f"{r['checkpoint_s']:>4}s PR-AUC {s['all']['pr_auc'][0]:.3f}  new creator {s['new_creator']['pr_auc'][0]:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
