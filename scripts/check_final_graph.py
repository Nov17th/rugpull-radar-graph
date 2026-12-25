"""Check the token graph and the neighbor features of XGB-Graph on random tokens of the final test set.

The neighbors are computed again from the trades with one SQL query that shares no code with
src/graph/token_graph.py (only the value of M_PREV), and the neighbor features are computed again from them, token by
token. No label is read. Run from the repository root:
    PROC_OUT=final python scripts/check_final_graph.py
"""
import argparse
import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FINAL, OUT, TRADES_DIR, duck  # noqa: E402
from src.graph.token_graph import M_PREV  # noqa: E402
from src.models import gbt  # noqa: E402
from src.models.xgb_graph import graph_table  # noqa: E402

FEATURES = ["n_trades", "n_wallets_other", "buy_sol", "real_sol_max", "cr_prev_5d", "mayhem"]


def neighbors_from_trades(t: int, sample: list[str]) -> pd.DataFrame:
    """Neighbors of the sampled tokens. Each wallet that entered a token within t seconds (or created it) brings the
    last M_PREV tokens that it had entered, within their first 300 s, in the 7 days before the hour in which the token
    was created. A wallet that entered more than 2,000 tokens in these 7 days brings none."""
    con = duck(duckdb.connect())
    con.register("sample", pd.DataFrame({"mint": sample}))
    con.execute(f"""
        CREATE TEMP TABLE token AS
        SELECT mint, creator, created_ts, created_ts - created_ts % 3600 AS hour, (created_ts, slot, tx_index) AS born
        FROM '{(OUT / "tokens.parquet").as_posix()}';
        CREATE TEMP TABLE entry AS
        SELECT wallet, mint, min(ts) AS ts, min(offset_s) AS second FROM (
            SELECT wallet, mint, ts, offset_s FROM read_parquet('{(TRADES_DIR / "*.parquet").as_posix()}')
            WHERE offset_s <= 300 AND mint IN (SELECT mint FROM token)
            UNION ALL SELECT creator, mint, created_ts, 0 FROM token)
        GROUP BY ALL;
        CREATE TEMP TABLE mine AS
        SELECT wallet, mint, hour FROM entry JOIN token USING (mint)
        WHERE second <= {t} AND mint IN (SELECT mint FROM sample);
        CREATE TEMP TABLE theirs AS
        SELECT wallet, mint, born, ts FROM entry JOIN token USING (mint)
        WHERE wallet IN (SELECT wallet FROM mine)""")
    return con.execute(f"""
        WITH past AS (
            SELECT a.mint, b.mint AS neighbor, count(*) OVER wallet AS entered,
                   row_number() OVER (wallet ORDER BY b.ts DESC, b.born DESC) AS recency
            FROM mine a JOIN theirs b ON a.wallet = b.wallet AND b.ts >= a.hour - 7 * 86400 AND b.ts < a.hour
            WINDOW wallet AS (PARTITION BY a.mint, a.wallet))
        SELECT mint, neighbor, count(*) AS shared FROM past
        WHERE recency <= {M_PREV} AND entered <= 2000 GROUP BY ALL ORDER BY ALL""").df()


def neighbors_from_graph(t: int, sample: list[str]) -> pd.DataFrame:
    g = np.load(OUT / f"token_graph_{t}s.npz", allow_pickle=True)
    keep = np.isin(g["dst"], np.flatnonzero(np.isin(g["mint"].astype(str), sample)))
    return pd.DataFrame({"mint": g["mint"][g["dst"][keep]], "neighbor": g["mint"][g["src"][keep]],
                         "shared": g["w"][keep]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[30, 60])
    ap.add_argument("--n", type=int, default=500, help="number of random tokens")
    a = ap.parse_args()
    for t in a.checkpoints:
        stats = joblib.load(gbt.MODELS_DIR / "xgb_graph_dev" / f"{t}s_graph.joblib")
        table, _ = graph_table(t, {"score": FINAL["test"]}, use_labels=False, stats=stats)
        lo, hi = gbt.day_range(FINAL["test"])
        table = table[(table.created_ts >= lo) & (table.created_ts < hi)].sample(a.n, random_state=0).set_index("mint")

        sql = neighbors_from_trades(t, list(table.index))
        both = sql.merge(neighbors_from_graph(t, list(table.index)), on=["mint", "neighbor"], how="outer",
                         suffixes=("_sql", "_graph"), indicator=True)
        same = (both._merge == "both") & (both.shared_sql == both.shared_graph)
        print(f"[{t}s] {sql.mint.nunique()} of {a.n} tokens have neighbors, {len(sql):,} edges; edges that differ: "
              f"{int((~same).sum())}")

        raw = pd.read_parquet(OUT / f"features_{t}s.parquet", columns=["mint", *FEATURES]).set_index("mint").astype(float)
        for c in FEATURES:
            k = stats["cols"].index(c)
            z = (np.sign(raw[c]) * np.log1p(raw[c].abs()) - stats["mu"][k]) / (stats["sd"][k] or 1.0)
            e = sql.assign(z=sql.neighbor.map(z.fillna(0)))
            e["zw"] = e.z * e.shared
            by = e.groupby("mint")
            mean = (by.zw.sum() / by.shared.sum()).reindex(table.index, fill_value=0)
            top = by.z.max().reindex(table.index, fill_value=0)
            print(f"       {c:<16} largest difference: mean {(mean - table[f'nb1_mean_{c}']).abs().max():.1e}, "
                  f"max {(top - table[f'nb1_max_{c}']).abs().max():.1e}")


if __name__ == "__main__":
    main()
