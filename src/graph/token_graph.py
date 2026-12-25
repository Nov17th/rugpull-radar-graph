"""Directed, time-safe token-token graph for the graph baselines (XGB-Graph, GNN).

Edge j -> i when one wallet entered token i within its first t seconds, and entered token j earlier: within the first
300 s of j, and during the 7 days before the hour in which i was created. The creator counts as entering at second 0.
Each wallet links token i only from the M tokens that it entered last. Hub wallets, which entered more than HUB_MAX
tokens during those 7 days, bring no edge. Before the limit M, the history of a wallet is therefore exactly the one
that the main model reads (history_graph in src/graph/propagate.py): same tokens, same period, same hubs.

Why there is no leakage: j was created before i, so the features of j at checkpoint t exist when i is scored. Messages
only flow from past to present, so a train node never receives information from a val/test node. Labels are not used.

Output: data/processed/<preset>/token_graph_<t>s.npz with mint (node order), src, dst, w (shared wallets).
--m-prev M (other than the default) writes token_graph_<t>s_m<M>.npz instead, so the default graph is kept.

Examples:
    python -m src.graph.token_graph --checkpoints 0 30 60 300
    python -m src.graph.token_graph --m-prev 20         # tuning on validation (scripts/compare_m_prev.py)
"""
import argparse
import os
import time

import duckdb
import numpy as np
import pandas as pd

from src.config import duck, CHECKPOINTS, OUT, TRADES_DIR

M_PREV = int(os.environ.get("M_PREV", 5))  # chosen on validation among 1, 2, 5, 10, 20, 50 (scripts/compare_m_prev.py)
WINDOW_S = 7 * 86_400
HUB_MAX = 2000
EARLY_S = 300  # a wallet belongs to the history of a token if it entered within this time


def m_suffix(m_prev: int) -> str:
    """File and model-name suffix for a graph built with m_prev earlier tokens per wallet ("" for the default)."""
    if m_prev < 1:
        raise ValueError(f"m_prev must be at least 1, not {m_prev}")
    return "" if m_prev == M_PREV else f"_m{m_prev}"


def load_edges(t_max: int) -> tuple[np.ndarray, pd.DataFrame]:
    """(tokens in creation order, wallet-token links with the second at which the wallet entered the token)."""
    con = duck(duckdb.connect())
    tokens = (OUT / "tokens.parquet").as_posix()
    trades = (TRADES_DIR / "*.parquet").as_posix()
    con.execute(f"""
        CREATE TEMP TABLE tk AS
        SELECT (row_number() OVER (ORDER BY created_ts, slot, tx_index) - 1)::INT AS m,
               mint, creator, created_ts
        FROM '{tokens}'
    """)
    # GROUP BY with min(): trades duplicated across files do not change the result
    e = con.execute(f"""
        WITH x AS (
            SELECT t.wallet, t.mint, min(t.offset_s) AS off
            FROM read_parquet('{trades}') t SEMI JOIN tk USING (mint)
            WHERE t.offset_s <= {t_max} GROUP BY 1, 2
            UNION ALL SELECT creator, mint, 0 FROM tk
        ), y AS (SELECT wallet, mint, min(off) AS off FROM x GROUP BY 1, 2)
        SELECT dense_rank() OVER (ORDER BY y.wallet)::INT - 1 AS w, tk.m, tk.created_ts, y.off::INT AS off
        FROM y JOIN tk USING (mint)
    """).df()
    mints = con.execute("SELECT mint FROM tk ORDER BY m").df().mint.to_numpy()
    return mints, e


def wallet_history(e: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(e sorted by wallet and entry time, first, end): rows first to end - 1 are what the wallet of a link entered
    during the 7 days before the hour in which the token of that link was created."""
    e = e.assign(entered=e.created_ts + e.off).sort_values(["w", "entered", "m"], ignore_index=True)
    wallet = e.w.to_numpy(np.int64) << 32  # with a time added, it orders by wallet, then by time
    entered = wallet + e.entered.to_numpy(np.int64)
    hour = wallet + e.created_ts.to_numpy(np.int64) // 3600 * 3600
    return e, np.searchsorted(entered, hour - WINDOW_S), np.searchsorted(entered, hour)


def build(e: pd.DataFrame, t: int, m_prev: int = M_PREV) -> pd.DataFrame:
    """Edges (src, dst, w = number of shared wallets), sorted by (src, dst). e must hold every link up to EARLY_S.

    To save memory, each link is stored as one int64 key src * n + dst, then sorted and counted.
    """
    e, first, end = wallet_history(e)
    m = e.m.to_numpy(np.int64)
    n = int(m.max()) + 1 if len(m) else 1
    links = np.flatnonzero((e.off.to_numpy() <= t) & (end - first <= HUB_MAX))
    n_src = np.minimum(end - first, m_prev)[links]

    keys = np.empty(n_src.sum(), dtype=np.int64)
    k = 0
    for back in range(1, m_prev + 1):
        i = links[n_src >= back]
        keys[k:k + len(i)] = m[end[i] - back] * n + m[i]
        k += len(i)
    keys.sort()
    new = np.ones(len(keys), dtype=bool)  # first row of each distinct edge
    np.not_equal(keys[1:], keys[:-1], out=new[1:])
    start = np.flatnonzero(new)
    del new
    w_edge = np.diff(start, append=len(keys))
    keys = keys[start]  # distinct edges
    del start
    src = (keys // n).astype(e.m.dtype)
    keys %= n
    return pd.DataFrame({"src": src, "dst": keys.astype(e.m.dtype), "w": w_edge}, copy=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--m-prev", type=int, default=M_PREV,
                    help=f"earlier tokens linked per wallet (default {M_PREV}); other values get their own file")
    a = ap.parse_args()
    suffix = m_suffix(a.m_prev)
    t0 = time.time()
    mints, e = load_edges(max(EARLY_S, *a.checkpoints))
    print(f"loaded {len(mints):,} tokens, {len(e):,} wallet-token links ({time.time() - t0:.0f}s)", flush=True)
    for t in a.checkpoints:
        g = build(e, t, a.m_prev)
        out = OUT / f"token_graph_{t}s{suffix}.npz"
        np.savez_compressed(out, mint=mints, src=g.src.to_numpy(np.int32), dst=g.dst.to_numpy(np.int32),
                            w=g.w.to_numpy(np.float32))
        indeg = np.bincount(g.dst.to_numpy(), minlength=len(mints))
        print(f"-> {out.name}: {len(g):,} edges, {np.mean(indeg > 0):.1%} of tokens have a neighbor ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
