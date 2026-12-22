"""How much of each wallet's recent history the token graph keeps for a given M_PREV (src.graph.token_graph).

For every wallet-token link used by the graph at checkpoint t (the wallet traded the token within its first
t seconds, or created it), n_prev is the number of earlier tokens the same wallet touched within WINDOW_S
(7 days) before. With M_PREV = M, that link brings min(n_prev, M) edges into the graph, and hub links (wallets
that had touched more than HUB_MAX tokens before) bring none. So M only matters for links with n_prev > M.

Printed per checkpoint, over non-hub links with n_prev >= 1 (the links that can create edges):
- quantiles of n_prev;
- for each M: the share of these links whose whole 7-day history is linked (n_prev <= M), and the share of
  all possible history edges that are kept, sum(min(n_prev, M)) / sum(n_prev).
The values compared by scripts/compare_m_prev.py were chosen from this output, before anything was trained.

Example:
    PROC_OUT=dev python scripts/wallet_history.py
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CHECKPOINTS  # noqa: E402
from src.graph.token_graph import HUB_MAX, M_PREV, WINDOW_S, load_edges  # noqa: E402

M_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50]
QUANTILES = [0.5, 0.75, 0.9, 0.95, 0.99]


def history_counts(e, t: int) -> tuple[np.ndarray, np.ndarray]:
    """(n_prev, hub) per wallet-token link at checkpoint t, in the order used by token_graph.build."""
    d = e[e.off <= t].sort_values(["w", "m"], kind="stable").reset_index(drop=True)
    prior = d.groupby("w").cumcount().to_numpy()
    ts = d.created_ts.to_numpy(np.int64)
    # node order follows creation time, so (wallet, creation time) is sorted; the wallet term dominates
    key = d.w.to_numpy(np.int64) * 10_000_000_000 + ts
    start = np.searchsorted(key, key - WINDOW_S, side="left")
    n_prev = np.arange(len(d)) - start
    return n_prev, prior > HUB_MAX


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    a = ap.parse_args()
    t0 = time.time()
    mints, e = load_edges(max(a.checkpoints))
    print(f"loaded {len(mints):,} tokens, {len(e):,} wallet-token links ({time.time() - t0:.0f}s)")
    for t in a.checkpoints:
        n_prev, hub = history_counts(e, t)
        n = n_prev[~hub & (n_prev >= 1)]
        print(f"\n== {t}s: {len(n_prev):,} links, {hub.mean():.1%} from hub wallets, "
              f"{len(n):,} non-hub links with at least one earlier token in {WINDOW_S // 86_400} days")
        if not len(n):
            continue
        qs = np.quantile(n, QUANTILES)
        print("n_prev quantiles: " + ", ".join(f"p{int(q * 100)} = {v:.0f}" for q, v in zip(QUANTILES, qs)))
        print(f"{'M':>4} | {'whole history linked':>21} | {'history edges kept':>19} | edges (sum of weights)")
        total = n.sum()
        for m in M_GRID:
            kept = np.minimum(n, m).sum()
            mark = "  <- default" if m == M_PREV else ""
            print(f"{m:>4} | {(n <= m).mean():>21.1%} | {kept / total:>19.1%} | {kept:,}{mark}")
    print(f"\n({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
