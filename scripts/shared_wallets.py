"""How often the wallets behind a new token have a known past, and how this past relates to survival.

Describes the open training tokens of the development split (report, "Shared wallets"). The past of a wallet follows the
main model: the tokens that it entered in the 7 days before the hour in which the new token was created. A wallet with
more than HUB_MAX such tokens is ignored. An older token counts if its outcome was known by that hour (outcome_times in
src/models/label_feats.py). Tokens that were drained in their first hour but survived by graduating never count.

Example:
    python scripts/shared_wallets.py
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CHECKPOINTS, PROC, SPLITS, TRADES_DIR, duck  # noqa: E402
from src.graph.token_graph import EARLY_S, HUB_MAX, WINDOW_S, wallet_history  # noqa: E402
from src.models import label_feats  # noqa: E402
from src.models.gbt import split  # noqa: E402

DEV = PROC / "dev"
T_OUTCOME = 60  # checkpoint of the second table
LOW, HIGH = 0.05, 0.2  # share of the older tokens that survived
TRADERS = [("all", 0, np.inf), ("3-9 early traders", 3, 9)]


def load_links() -> tuple[np.ndarray, pd.DataFrame]:
    """Tokens in creation order, and the wallet-token links up to EARLY_S. `creator` marks the wallet that created the
    token, which load_edges in src/graph/token_graph.py does not keep."""
    con = duck(duckdb.connect())
    con.execute(f"""
        CREATE TEMP TABLE tk AS
        SELECT (row_number() OVER (ORDER BY created_ts, slot, tx_index) - 1)::INT AS m, mint, creator, created_ts
        FROM '{(DEV / "tokens.parquet").as_posix()}'
    """)
    links = con.execute(f"""
        WITH x AS (
            SELECT t.wallet, t.mint, min(t.offset_s) AS off
            FROM read_parquet('{(TRADES_DIR / "*.parquet").as_posix()}') t SEMI JOIN tk USING (mint)
            WHERE t.offset_s <= {EARLY_S} GROUP BY 1, 2
            UNION ALL SELECT creator, mint, 0 FROM tk
        ), y AS (SELECT wallet, mint, min(off) AS off FROM x GROUP BY 1, 2)
        SELECT dense_rank() OVER (ORDER BY y.wallet)::INT - 1 AS w, tk.m, tk.created_ts, y.off::INT AS off,
               y.wallet = tk.creator AS creator
        FROM y JOIN tk USING (mint)
    """).df()
    return con.execute("SELECT mint FROM tk ORDER BY m").df().mint.to_numpy(), links


def add_past(links: pd.DataFrame, mints: np.ndarray) -> pd.DataFrame:
    """Adds to every link how many older tokens of its wallet have a known outcome, and how many of them survived."""
    links, first, end = wallet_history(links)
    tokens = pd.read_parquet(DEV / "tokens.parquet", columns=["mint", "label", "drained_1h"])
    tokens = tokens.set_index("mint").loc[mints]
    survived = (tokens.label == 1).to_numpy()
    label_feats.OUT = DEV
    known_at = label_feats.outcome_times(mints).known.to_numpy()  # inf for excluded tokens
    counts = np.isfinite(known_at) & ~(tokens.drained_1h.astype(bool).to_numpy() & survived)

    m = links.m.to_numpy()
    wallet = links.w.to_numpy(np.int64) << 32  # same sort keys as in wallet_history
    hour = wallet + links.created_ts.to_numpy(np.int64) // 3600 * 3600

    def number(of_tokens: np.ndarray) -> np.ndarray:
        """Tokens of the wallet with a known outcome, minus those that it entered before the 7 days."""
        use = of_tokens[m]
        known = np.sort(wallet[use] + known_at[m[use]].astype(np.int64))
        entered = wallet[use] + links.entered.to_numpy(np.int64)[use]
        return np.searchsorted(known, hour) - np.searchsorted(entered, hour - WINDOW_S)
    usable = end - first <= HUB_MAX
    return links.assign(known=number(counts) * usable, survived=number(counts & survived) * usable)


def per_token(links: pd.DataFrame, column: str, n: int) -> np.ndarray:
    return np.bincount(links.m, links[column], n)


def main() -> None:
    mints, links = load_links()
    links, n = add_past(links, mints), len(mints)
    rows = []
    for t in CHECKPOINTS:
        seen = links[links.off <= t]
        past = pd.DataFrame({"mint": mints, "known": per_token(seen, "known", n),
                             "survived": per_token(seen, "survived", n),
                             "by_creator": per_token(seen[seen.creator], "known", n),
                             "by_traders": per_token(seen[~seen.creator], "known", n)})
        f = pd.read_parquet(DEV / f"features_{t}s.parquet", columns=["mint", "created_ts", "exclude", "open_t", "label",
                                                                     "is_new_creator", "n_wallets_other"])
        f = f[(f.open_t == 1) & ~f.exclude.astype(bool)].merge(past, on="mint")
        train = split(f, SPLITS)["train"]
        new = train[train.is_new_creator.astype(bool)]
        rows.append({"t": t, "tokens": len(train), "known past": (train.known > 0).mean(),
                     "new creators, by creator": (new.by_creator > 0).mean(),
                     "new creators, by early traders": (new.by_traders > 0).mean()})
        if t == T_OUTCOME:
            outcome = train[train.known > 0].assign(share=lambda d: d.survived / d.known)
    print("Share of the open training tokens with at least one older token whose outcome is known")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    rows = []
    for name, low, high in TRADERS:
        d = outcome[outcome.n_wallets_other.between(low, high)]
        for share, g in ((f"at most {LOW:.0%}", d[d.share <= LOW]), (f"more than {HIGH:.0%}", d[d.share > HIGH])):
            rows.append({"tokens": name, "older tokens that survived": share, "n": len(g),
                         "survival rate": g.label.mean(), "median early traders": g.n_wallets_other.median()})
    print(f"\nSurvival rate at {T_OUTCOME} s by the share of these older tokens that survived")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
