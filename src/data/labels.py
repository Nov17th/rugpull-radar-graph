"""Label each token and record its outcome times -> <OUT>/tokens.parquet (OUT = data/processed/<PROC_OUT>).

Label (see docs/CONVENTIONS.md), over the 24 h after creation:
  label = 1 if the token graduates within 24 h, OR
            (not drained in hour 1 AND hours 1-24 hold >= 5 trades from >= 3 wallets other than the creator
             AND max_real_sol_24h >= SURV_MIN_SOL)
  label = 0 otherwise.

Drained in hour 1: take the trades with 0 <= offset_s <= 3600 in trade order (config.trade_ord), creator trades
included. peak_1h = highest real_sol, last_1h = real_sol after the last trade.
  drained_1h = there is a trade in hour 1 AND peak_1h > 0 AND last_1h <= DRAIN_FRAC * peak_1h.

Excluded (exclude = true):
  graduated within SELF_GRAD_S seconds, OR the 24 h window passes the end of the trade data, OR
  gap1h_min > 0, OR gaplate_min >= GAPLATE_MAX_MIN.
Gap columns (from data_gaps.csv: trade gaps >= 5 min, create gaps >= 10 min), overlap in minutes or hours:
  gap1h_min   : trade gaps overlapping [created, created + 1 h]
  gaplate_min : trade gaps overlapping [created + 1 h, created + 24 h]
  histgap_h   : create gaps overlapping [created - 5 days, created) (reporting only, not used to exclude)

Times:
  graduated_ts : graduation
  rug_ts       : ts of the last hour-1 trade of a drained token (reference only: at that moment it is not yet
                 known whether more trades follow)
  drain_ts     : created_ts + 3600 for a drained token, when the drain is certain. History features and graph
                 seeds use this time for the bad outcome.
  outcome_ts   : graduated within 24 h -> graduated_ts; drained and not graduated -> created_ts + 3600;
                 otherwise created_ts + 86400

Example:
    PROC_OUT=dev python -m src.data.labels --start 2026-08-10 --end 2026-08-28
"""
import argparse
import os

import duckdb

from src.config import (duck, trade_ord, trades_src, DRAIN_FRAC, DRAIN_WINDOW_S, GAP_CREATE_MIN_S,
                        GAP_TRADE_MIN_S, GAPLATE_MAX_MIN, GAPS_CSV, LABEL_HORIZON_S, LATE_MIN_TRADES, SOL_VIRTUAL_RESERVE_0, SPLITS,
                        LATE_MIN_WALLETS, LOOKBACK_S, OUT, PROC, SELF_GRAD_S, SURV_MIN_SOL)
from src.data.hf_files import parse_day


def build_tokens(start: str, end: str, *, observed_trade_end: int | None = None) -> None:
    """Build a label window. A verified local trade slice can supply feed coverage."""
    s, e = int(parse_day(start).timestamp()), int(parse_day(end).timestamp())
    con = duck(duckdb.connect())
    creates = (PROC / "creates.parquet").as_posix()
    grads = (PROC / "graduates.parquet").as_posix()

    # Tokens quoted in another currency than SOL are excluded (see docs/CONVENTIONS.md). They are recognised by the
    # virtual SOL reserve at creation, so creates.parquet must carry it for every token in the window.
    create_columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM '{creates}'").fetchall()}
    if "virtual_sol_reserves" not in create_columns:
        raise ValueError("creates.parquet lacks virtual_sol_reserves: rebuild it with build_tables --refresh")
    missing = con.execute(f"""SELECT count(*) FROM '{creates}'
        WHERE created_ts >= {s} AND created_ts < {e} AND virtual_sol_reserves IS NULL""").fetchone()[0]
    if missing:
        raise ValueError(f"virtual_sol_reserves is null for {missing:,} tokens in the label window")
    quote_exclusion = f"k.virtual_sol_reserves <> {SOL_VIRTUAL_RESERVE_0}"
    con.execute(f"CREATE TEMP TABLE tok AS SELECT * FROM '{creates}' "
                f"WHERE created_ts >= {s} AND created_ts < {e}")
    # Trades only exist in the first 24 h after creation, so filter on ts before de-duplication (saves memory)
    con.execute(f"CREATE TEMP TABLE tr AS SELECT t.* FROM "
                f"{trades_src(f'ts >= {s} AND ts <= {e + LABEL_HORIZON_S + 3600}')} t "
                f"SEMI JOIN tok USING (mint)")
    cover_end = con.execute("SELECT max(ts) FROM tr").fetchall()[0][0]
    if observed_trade_end is not None:
        if not s <= observed_trade_end <= e + LABEL_HORIZON_S + 3600:
            raise ValueError("observed trade coverage is outside the input window")
        if cover_end is not None and observed_trade_end < cover_end:
            raise ValueError("observed trade coverage precedes an included trade")
        cover_end = observed_trade_end
    if cover_end is None:
        raise ValueError("no observed trade coverage for the label window")
    # Graduations after the end of the trade data are not used, so the tables do not depend on how far the
    # graduate table reaches (and hold nothing from later periods).
    con.execute(f"CREATE TEMP TABLE gr AS SELECT * FROM '{grads}' WHERE graduated_ts <= {cover_end}")

    # FEAT_BUCKETS > 1: aggregate per hash(mint) bucket and append (same result, less temporary disk on large runs)
    nb = int(os.environ.get("FEAT_BUCKETS", 1))
    for bi in range(nb):
        bucket = f"WHERE hash(t.mint) % {nb} = {bi}" if nb > 1 else ""
        head = "CREATE TEMP TABLE agg AS" if bi == 0 else "INSERT INTO agg"
        con.execute(f"""
        {head}
        SELECT t.mint,
               count(*) AS n_trades_24h,
               count(DISTINCT t.wallet) AS n_wallets_24h,
               count(*) FILTER (WHERE t.offset_s > {DRAIN_WINDOW_S} AND t.wallet <> k.creator) AS n_late_trades,
               count(DISTINCT t.wallet) FILTER (WHERE t.offset_s > {DRAIN_WINDOW_S} AND t.wallet <> k.creator)
                   AS n_late_wallets,
               max(t.real_sol) AS max_real_sol_24h,
               count(*) FILTER (WHERE t.offset_s BETWEEN 0 AND {DRAIN_WINDOW_S}) AS n_trades_1h,
               max(t.real_sol) FILTER (WHERE t.offset_s BETWEEN 0 AND {DRAIN_WINDOW_S}) AS peak_1h,
               arg_max(t.real_sol, {trade_ord()})
                   FILTER (WHERE t.offset_s BETWEEN 0 AND {DRAIN_WINDOW_S}) AS last_1h,
               arg_max(t.ts, {trade_ord()})
                   FILTER (WHERE t.offset_s BETWEEN 0 AND {DRAIN_WINDOW_S}) AS last_1h_ts
        FROM tr t JOIN tok k USING (mint) {bucket}
        GROUP BY t.mint
    """)
    # Share of SOL bought by the creator itself before graduation: used to inspect label noise (self-graduation)
    con.execute(f"""
        CREATE TEMP TABLE selfbuy AS
        SELECT t.mint,
               (sum(round(t.sol * 1e9)::HUGEINT) FILTER (WHERE t.wallet = k.creator) / 1e9)
                   / nullif((sum(round(t.sol * 1e9)::HUGEINT) / 1e9), 0) AS creator_buy_share_pre_grad
        FROM tr t JOIN tok k USING (mint) JOIN gr g USING (mint)
        WHERE t.is_buy AND t.ts <= g.graduated_ts
        GROUP BY t.mint
    """)
    con.execute("DROP TABLE tr")
    # Data gaps: seconds of overlap between the token's windows and the gaps
    con.execute(f"""
        CREATE TEMP TABLE gp AS
        SELECT kind, gap_start::BIGINT AS gs, gap_end::BIGINT AS ge
        FROM read_csv_auto('{GAPS_CSV.as_posix()}')
        WHERE (kind = 'trade' AND dur_s >= {GAP_TRADE_MIN_S}) OR (kind = 'create' AND dur_s >= {GAP_CREATE_MIN_S})
    """)

    def overlap(kind: str, lo: int, hi: int, name: str, unit: int) -> str:
        return f"""
            SELECT k.mint, sum(greatest(0, least(g.ge, k.created_ts + {hi}) - greatest(g.gs, k.created_ts + {lo})))
                           / {unit} AS {name}
            FROM tok k JOIN gp g ON g.kind = '{kind}' AND g.gs < k.created_ts + {hi} AND g.ge > k.created_ts + {lo}
            GROUP BY k.mint"""
    con.execute(f"CREATE TEMP TABLE g1 AS {overlap('trade', 0, DRAIN_WINDOW_S, 'gap1h_min', 60)}")
    con.execute(f"CREATE TEMP TABLE g2 AS {overlap('trade', DRAIN_WINDOW_S, LABEL_HORIZON_S, 'gaplate_min', 60)}")
    con.execute(f"CREATE TEMP TABLE g3 AS {overlap('create', -LOOKBACK_S, 0, 'histgap_h', 3600)}")

    late_ok = f"n_late_trades >= {LATE_MIN_TRADES} AND n_late_wallets >= {LATE_MIN_WALLETS}"
    if SURV_MIN_SOL > 0:
        late_ok += f" AND max_real_sol_24h >= {SURV_MIN_SOL}"
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "tokens.parquet"
    con.execute(f"""
        COPY (
        WITH b AS (
            SELECT k.mint, k.creator, k.tx_signer, k.token_name, k.symbol, k.uri, k.is_mayhem_mode,
                   k.created_ts, k.slot, k.tx_index,
                   {quote_exclusion} AS quote_excluded,
                   g.graduated_ts,
                   coalesce(a.n_trades_24h, 0) AS n_trades_24h,
                   coalesce(a.n_wallets_24h, 0) AS n_wallets_24h,
                   coalesce(a.n_late_trades, 0) AS n_late_trades,
                   coalesce(a.n_late_wallets, 0) AS n_late_wallets,
                   coalesce(a.max_real_sol_24h, 0) AS max_real_sol_24h,
                   coalesce(a.n_trades_1h, 0) AS n_trades_1h, a.peak_1h, a.last_1h, a.last_1h_ts,
                   sb.creator_buy_share_pre_grad,
                   coalesce(g.graduated_ts - k.created_ts <= {LABEL_HORIZON_S}, false) AS grad_24h,
                   coalesce(g.graduated_ts - k.created_ts <= {SELF_GRAD_S}, false) AS grad_5s,
                   coalesce(a.n_trades_1h > 0 AND a.peak_1h > 0 AND a.last_1h <= {DRAIN_FRAC} * a.peak_1h,
                            false) AS drained_1h,
                   coalesce(g1.gap1h_min, 0) AS gap1h_min,
                   coalesce(g2.gaplate_min, 0) AS gaplate_min,
                   coalesce(g3.histgap_h, 0) AS histgap_h
            FROM tok k
            LEFT JOIN gr g USING (mint)
            LEFT JOIN agg a USING (mint)
            LEFT JOIN selfbuy sb USING (mint)
            LEFT JOIN g1 USING (mint) LEFT JOIN g2 USING (mint) LEFT JOIN g3 USING (mint)
        )
        SELECT * EXCLUDE (quote_excluded),
               (grad_24h OR (NOT drained_1h AND {late_ok}))::INT AS label,
               quote_excluded OR grad_5s OR created_ts + {LABEL_HORIZON_S} > {cover_end}
                   OR gap1h_min > 0 OR gaplate_min >= {GAPLATE_MAX_MIN} AS exclude,
               CASE WHEN drained_1h THEN last_1h_ts END AS rug_ts,
               CASE WHEN drained_1h THEN created_ts + {DRAIN_WINDOW_S} END AS drain_ts,
               CASE WHEN grad_24h THEN graduated_ts
                    WHEN drained_1h THEN created_ts + {DRAIN_WINDOW_S}
                    ELSE created_ts + {LABEL_HORIZON_S} END AS outcome_ts
        FROM b
        ) TO '{out.as_posix()}' (FORMAT parquet)
    """)
    if os.environ.get("PIPELINE_PRESET") == "final" or end > SPLITS["test"][1]:
        print(f"tokens written -> {out}")
        return
    r = con.execute(f"""
        SELECT count(*), sum(exclude::INT), avg(label) FILTER (WHERE NOT exclude),
               avg(grad_24h::INT) FILTER (WHERE NOT exclude), avg(drained_1h::INT) FILTER (WHERE NOT exclude),
               avg((n_trades_24h = 0)::INT) FILTER (WHERE NOT exclude)
        FROM '{out.as_posix()}'
    """).fetchall()[0]
    print(f"tokens: {r[0]:,} | excluded: {r[1]:,} | survive: {r[2]:.2%} | graduate 24 h: {r[3]:.2%} "
          f"| drained hour 1: {r[4]:.2%} | no trade: {r[5]:.2%} | end of trade data: {cover_end} "
          f"| gaplate >= {GAPLATE_MAX_MIN} min | floor {SURV_MIN_SOL} SOL -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    build_tokens(a.start, a.end)


if __name__ == "__main__":
    main()
