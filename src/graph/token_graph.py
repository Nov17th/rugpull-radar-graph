"""Directed, time-safe token-token graph for the graph baselines (XGB-Graph, GNN).

Edge j -> i (j created before i) when one wallet traded both tokens, each within its first t seconds
(the creator counts as trading at second 0). For each wallet, token i links only from the M most recent
earlier tokens that wallet touched (within a 7-day window). A wallet that had already touched more than
HUB_MAX tokens BEFORE is skipped; only past information is used.

Why there is no leakage: the features of j at checkpoint t exist at created_j + t <= created_i + t, and
both wallet-token links happen before the scoring time of their token. Messages only flow from past to
present, so a train node never receives information from a val/test node. Labels are not used.

Output: data/processed/<preset>/token_graph_<t>s.npz with mint (node order), src, dst, w (shared wallets).
--m-prev M (other than the default) writes token_graph_<t>s_m<M>.npz instead, so the default graph is kept.

Examples:
    python -m src.graph.token_graph --checkpoints 0 30 60 300
    python -m src.graph.token_graph --m-prev 20         # tuning on validation (scripts/compare_m_prev.py)
"""
import argparse
import time

import duckdb
import numpy as np
import pandas as pd

from src.config import duck, CHECKPOINTS, OUT, TRADES_DIR

M_PREV = 5  # chosen on validation (22 Dec) among 1, 2, 5, 10, 20, 50 with scripts/compare_m_prev.py
WINDOW_S = 7 * 86_400
HUB_MAX = 2000


def m_suffix(m_prev: int) -> str:
    """File and model-name suffix for a graph built with m_prev earlier tokens per wallet ("" for the default)."""
    if m_prev < 1:
        raise ValueError(f"m_prev must be at least 1, not {m_prev}")
    return "" if m_prev == M_PREV else f"_m{m_prev}"


def load_edges(t_max: int) -> tuple[np.ndarray, pd.DataFrame]:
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


def build(e: pd.DataFrame, t: int, m_prev: int = M_PREV) -> pd.DataFrame:
    """Edges (src, dst, w = number of shared wallets), sorted by (src, dst).

    Each link is stored as one int64 key src * n + dst, then sorted and counted: about 35 bytes per edge at
    peak, against about 135 for the pandas version kept in tests/test_xgb_graph.py.
    """
    d = e[e.off <= t].sort_values(["w", "m"], kind="stable").reset_index(drop=True)
    prior = d.groupby("w").cumcount().to_numpy()
    w, m, ts = d.w.to_numpy(), d.m.to_numpy(), d.created_ts.to_numpy()
    n = int(m.max()) + 1 if len(m) else 1

    def links():
        """(lag, rows i that link from row i - lag) for lag = 1..m_prev."""
        same = np.flatnonzero(prior <= HUB_MAX)  # rows of non-hub links
        for lag in range(1, m_prev + 1):
            # rows sorted by wallet: if row i - lag has the same wallet, so does every row in between,
            # so the rows kept for lag are a subset of those kept for lag - 1
            same = same[same >= lag]
            same = same[w[same] == w[same - lag]]
            if not len(same):
                return
            j = same - lag
            yield lag, same[(ts[same] - ts[j] <= WINDOW_S) & (m[same] != m[j])]

    keys = np.empty(sum(len(i) for _, i in links()), dtype=np.int64)  # first pass counts, second fills
    k = 0
    for lag, i in links():
        keys[k:k + len(i)] = m[i - lag].astype(np.int64) * n + m[i]
        k += len(i)
    keys.sort()
    first = np.ones(len(keys), dtype=bool)  # first row of each distinct edge
    np.not_equal(keys[1:], keys[:-1], out=first[1:])
    start = np.flatnonzero(first)
    del first
    w_edge = np.diff(start, append=len(keys))
    keys = keys[start]  # distinct edges
    del start
    src = (keys // n).astype(m.dtype)
    keys %= n
    return pd.DataFrame({"src": src, "dst": keys.astype(m.dtype), "w": w_edge}, copy=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--m-prev", type=int, default=M_PREV,
                    help=f"earlier tokens linked per wallet (default {M_PREV}); other values get their own file")
    a = ap.parse_args()
    suffix = m_suffix(a.m_prev)
    t0 = time.time()
    mints, e = load_edges(max(a.checkpoints))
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
