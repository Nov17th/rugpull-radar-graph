"""Per-token features (no graph) at each checkpoint -> <OUT>/features_<t>s.parquet.

Only information available before created_ts + t is used:
- Creator: tokens created in the previous 5 days / 24 h / 1 h, time since the previous token, and how many of
  the creator's earlier tokens graduated / were drained / survived, counting only outcomes known before this
  token was created. The window is a fixed 5 days (LOOKBACK_S) so that early train days and test days share
  the same definition. cr_prev_drain_rate = drained / cr_prev_resolved over the creator's non-excluded tokens
  created in those 5 days but more than 24 h before, whose outcome is therefore known (NULL if none).
  Tokens drained in hour 1 that still graduate within 24 h are ambiguous: the default columns drop them from both
  good and bad outcomes once that is known, the *_ambgood columns count them as good (docs/CONVENTIONS.md).
- Content: tokens with the same name / symbol in the previous 24 h and their outcomes, name length, IPFS uri,
  mayhem mode, hour of day.
- Behaviour up to t: trades, wallets, SOL bought and sold, whether the creator sold, current curve...
  Checkpoint 0 uses every trade in the creation second.
- Bundle (--bundle): wallets other than the creator buying in the creation slot.

is_new_creator = the creating wallet made no token in the previous 5 days.
open_t = the token is still open at t (see docs/CONVENTIONS.md). Models train and evaluate on open_t = 1 only.
Outcomes of earlier tokens come from non-excluded tokens only, the same rule for good and bad outcomes;
the bad outcome is dated drain_ts (when the drain is certain).

Reads <OUT>/tokens.parquet, writes <OUT>/features_<t>s.parquet (OUT = data/processed/<PROC_OUT>).

Example:
    PROC_OUT=dev python -m src.features.baseline_features --bundle
"""
import argparse
import os

import duckdb

from src.config import (duck, trade_ord, trades_src, CHECKPOINTS, DRAIN_SOL, LABEL_HORIZON_S, LOOKBACK_S,
                        OPEN_MIN_FRAC, OUT, PROC)

# Drained in hour 1 and graduated within 24 h: the outcome is ambiguous (mostly mayhem tokens that "graduate"
# with an almost empty curve). Default history columns drop these tokens; *_ambgood columns count them as good.
AMBIG = "(drain_ts IS NOT NULL AND label = 1)"

ID_COLS = ["mint", "creator", "created_ts", "label", "exclude", "is_new_creator", "outcome_ts", "open_t"]


def _history_tables(con) -> None:
    creates = (PROC / "creates.parquet").as_posix()
    tokens = (OUT / "tokens.parquet").as_posix()
    con.execute(f"CREATE TEMP TABLE tok AS SELECT * FROM '{tokens}'")

    # Creator's creation history: uses every create, including days before the labelled range
    con.execute(f"""
        CREATE TEMP TABLE cr AS
        SELECT mint,
               count(*) OVER (PARTITION BY creator ORDER BY created_ts
                              RANGE BETWEEN {LOOKBACK_S} PRECEDING AND CURRENT ROW) - 1 AS cr_prev_5d,
               count(*) OVER (PARTITION BY creator ORDER BY created_ts
                              RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) - 1 AS cr_prev_24h,
               count(*) OVER (PARTITION BY creator ORDER BY created_ts
                              RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW) - 1 AS cr_prev_1h,
               CASE WHEN created_ts - lag(created_ts) OVER w <= {LOOKBACK_S}
                    THEN created_ts - lag(created_ts) OVER w END AS cr_gap_s,
               count(*) OVER (PARTITION BY lower(trim(token_name)) ORDER BY created_ts
                              RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) - 1 AS name_dup_24h,
               count(*) OVER (PARTITION BY lower(trim(symbol)) ORDER BY created_ts
                              RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) - 1 AS sym_dup_24h
        FROM '{creates}'
        WINDOW w AS (PARTITION BY creator ORDER BY created_ts, slot, tx_index)
    """)

    # Creator drain rate over resolved tokens only. A drain is known at +3600 but survival only at +86400, so a
    # rate over every recent token would count recent drains and miss recent survivals. Only the creator's
    # non-excluded tokens created in the 5 days before, and more than LABEL_HORIZON_S before, count: every such
    # token has outcome_ts <= created_ts + LABEL_HORIZON_S, strictly before the query token's creation.
    # Ambiguous tokens (drained in hour 1 AND graduated within 24 h, i.e. drain_ts set and label = 1):
    #   default columns   -> dropped from both the drained and the resolved count;
    #   *_ambgood columns -> counted as good (resolved, not drained).
    con.execute(f"""
        CREATE TEMP TABLE cr_rate AS
        SELECT mint, cr_prev_resolved,
               cr_prev_resolved_drain / nullif(cr_prev_resolved, 0) AS cr_prev_drain_rate,
               cr_prev_resolved_ambgood,
               cr_prev_resolved_drain / nullif(cr_prev_resolved_ambgood, 0) AS cr_prev_drain_rate_ambgood
        FROM (SELECT mint,
                     coalesce(sum(CASE WHEN NOT exclude AND NOT {AMBIG} THEN 1 ELSE 0 END) OVER w, 0)
                         AS cr_prev_resolved,
                     coalesce(sum(CASE WHEN NOT exclude THEN 1 ELSE 0 END) OVER w, 0) AS cr_prev_resolved_ambgood,
                     coalesce(sum(CASE WHEN NOT exclude AND drain_ts IS NOT NULL AND label = 0 THEN 1 ELSE 0 END)
                              OVER w, 0) AS cr_prev_resolved_drain
              FROM tok
              WINDOW w AS (PARTITION BY creator ORDER BY created_ts
                           RANGE BETWEEN {LOOKBACK_S} PRECEDING AND {LABEL_HORIZON_S + 1} PRECEDING))
    """)

    # Outcomes of other tokens, counting only events in the 5 days BEFORE the token was created.
    # Graduated, drained and survived all count non-excluded tokens only.
    # Sort key ts*2+ord: the query row (ord=0) comes before events in the same second (ord=1), so same-second
    # events are not counted; a RANGE of 2*LOOKBACK_S on this key is 5 days.
    #
    # Ambiguous tokens (AMBIG) first count like any other: drain at drain_ts, graduation at graduated_ts, survival
    # at outcome_ts. They are known to be ambiguous only at amb_ts = greatest(drain_ts, outcome_ts); from then on
    #   default columns   -> the drain, graduation and survival are taken back (no good and no bad outcome);
    #   *_ambgood columns -> only the drain is taken back (good outcome). The drain count is the same in both.
    # A correction must only remove an event that is still in the 5-day window. Correction columns (c*) therefore
    # use a running total: -1 at amb_ts (ord=1: counted once amb_ts < creation) and +1 at event_ts + LOOKBACK_S + 1
    # (ord=0), the second the original event leaves the window. amb_ts - event_ts < 24 h < LOOKBACK_S.
    L = LOOKBACK_S
    amb_ts = "greatest(drain_ts, outcome_ts)"
    for key, alias in [("creator", "cr"), ("lower(trim(token_name))", "nm")]:
        # Drain is observed at +3600 even if the token later graduates.
        # The separate outcome timestamp controls when the survival label is known.
        con.execute(f"""
            CREATE TEMP TABLE ev_{alias} AS
            SELECT {key} AS k, created_ts AS ts, 0 AS ord, mint, 0 AS g, 0 AS d, 0 AS s, 0 AS cg, 0 AS cd, 0 AS cs
            FROM tok
            UNION ALL SELECT {key}, graduated_ts, 1, NULL, 1, 0, 0, 0, 0, 0 FROM tok
                      WHERE graduated_ts IS NOT NULL AND NOT grad_5s AND NOT exclude
            UNION ALL SELECT {key}, drain_ts, 1, NULL, 0, 1, 0, 0, 0, 0 FROM tok
                      WHERE drain_ts IS NOT NULL AND NOT exclude
            UNION ALL SELECT {key}, outcome_ts, 1, NULL, 0, 0, 1, 0, 0, 0 FROM tok WHERE label = 1 AND NOT exclude
            UNION ALL SELECT {key}, {amb_ts}, 1, NULL, 0, 0, 0, -1, -1, -1 FROM tok WHERE {AMBIG} AND NOT exclude
            UNION ALL SELECT {key}, graduated_ts + {L + 1}, 0, NULL, 0, 0, 0, 1, 0, 0 FROM tok
                      WHERE {AMBIG} AND NOT exclude
            UNION ALL SELECT {key}, drain_ts + {L + 1}, 0, NULL, 0, 0, 0, 0, 1, 0 FROM tok
                      WHERE {AMBIG} AND NOT exclude
            UNION ALL SELECT {key}, outcome_ts + {L + 1}, 0, NULL, 0, 0, 0, 0, 0, 1 FROM tok
                      WHERE {AMBIG} AND NOT exclude
        """)
        con.execute(f"""
            CREATE TEMP TABLE h_{alias} AS
            SELECT mint,
                   sum(g) OVER w + sum(cg) OVER wc AS {alias}_prev_grad,
                   sum(d) OVER w + sum(cd) OVER wc AS {alias}_prev_drain,
                   sum(s) OVER w + sum(cs) OVER wc AS {alias}_prev_surv,
                   sum(g) OVER w AS {alias}_prev_grad_ambgood,
                   sum(s) OVER w AS {alias}_prev_surv_ambgood
            FROM ev_{alias}
            WINDOW w AS (PARTITION BY k ORDER BY ts * 2 + ord
                         RANGE BETWEEN {2 * L} PRECEDING AND CURRENT ROW),
                   wc AS (PARTITION BY k ORDER BY ts * 2 + ord
                          RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            QUALIFY mint IS NOT NULL
        """)

def build_features(checkpoints: list[int], bundle: bool = False) -> None:
    con = duck(duckdb.connect())
    _history_tables(con)
    lo, hi = con.execute("SELECT min(created_ts), max(created_ts) FROM tok").fetchall()[0]
    where = f"offset_s <= {max(checkpoints)} AND ts >= {lo} AND ts <= {hi + max(checkpoints)}"
    con.execute(f"CREATE TEMP TABLE tr AS SELECT t.* FROM {trades_src(where)} t SEMI JOIN tok USING (mint)")

    for t in checkpoints:
        bun_sel = ("""count(DISTINCT t.wallet) FILTER (WHERE t.is_buy AND t.wallet <> k.creator AND t.slot = k.slot)
                       AS n_slot_other,
                   coalesce((sum(round(t.sol * 1e9)::HUGEINT)
                       FILTER (WHERE t.is_buy AND t.wallet <> k.creator AND t.slot = k.slot) / 1e9), 0)
                       AS slot_other_sol,
                   (count(*) FILTER (WHERE t.is_buy AND t.wallet = k.creator AND t.slot = k.slot) > 0)::INT
                       AS dev_buy_slot,
                   """ if bundle else "")
        bun_out = (", coalesce(b.n_slot_other, 0) AS n_slot_other, coalesce(b.slot_other_sol, 0) AS slot_other_sol, "
                   "coalesce(b.dev_buy_slot, 0) AS dev_buy_slot" if bundle else "")
        con.execute("DROP TABLE IF EXISTS beh")
        # FEAT_BUCKETS > 1: aggregate per hash(mint) bucket and append (same result, less temporary disk)
        nb = int(os.environ.get("FEAT_BUCKETS", 1))
        for bi in range(nb):
            bucket = f"AND hash(t.mint) % {nb} = {bi}" if nb > 1 else ""
            head = "CREATE TEMP TABLE beh AS" if bi == 0 else "INSERT INTO beh"
            con.execute(f"""
            {head}
            SELECT t.mint,
                   count(*) AS n_trades,
                   count(*) FILTER (WHERE t.is_buy) AS n_buys,
                   count(*) FILTER (WHERE NOT t.is_buy) AS n_sells,
                   count(DISTINCT t.wallet) AS n_wallets,
                   count(DISTINCT t.wallet) FILTER (WHERE t.wallet <> k.creator) AS n_wallets_other,
                   coalesce((sum(round(t.sol * 1e9)::HUGEINT) FILTER (WHERE t.is_buy) / 1e9), 0) AS buy_sol,
                   coalesce((sum(round(t.sol * 1e9)::HUGEINT) FILTER (WHERE NOT t.is_buy) / 1e9), 0) AS sell_sol,
                   coalesce((sum(round(t.sol * 1e9)::HUGEINT) FILTER (WHERE t.is_buy AND t.wallet = k.creator) / 1e9),
                            0) AS cr_buy_sol,
                   coalesce((sum(round(t.sol * 1e9)::HUGEINT) FILTER (WHERE NOT t.is_buy AND t.wallet = k.creator)
                             / 1e9), 0) AS cr_sell_sol,
                   (count(*) FILTER (WHERE NOT t.is_buy AND t.wallet = k.creator) > 0)::INT AS cr_sold,
                   arg_max(t.real_sol, {trade_ord()}) AS real_sol_now,
                   max(t.real_sol) AS real_sol_max,
                   (count(*) FILTER (WHERE NOT t.is_buy AND t.real_sol < {DRAIN_SOL}) > 0)::INT AS drained_now,
                   min(t.offset_s) FILTER (WHERE t.wallet <> k.creator) AS first_other_offset,
                   {bun_sel}max(t.sol) FILTER (WHERE t.is_buy) AS max_buy_sol
            FROM tr t JOIN tok k USING (mint)
            WHERE t.offset_s <= {t} {bucket}
            GROUP BY t.mint
        """)
        out = OUT / f"features_{t}s.parquet"
        con.execute(f"""
            COPY (
            SELECT k.mint, k.creator, k.created_ts, k.label, k.exclude, k.outcome_ts,
                   (cr.cr_prev_5d = 0)::INT AS is_new_creator,
                   cr.cr_prev_5d, cr.cr_prev_24h, cr.cr_prev_1h, cr.cr_gap_s,
                   hc.cr_prev_grad, hc.cr_prev_drain, hc.cr_prev_surv,
                   rt.cr_prev_resolved, rt.cr_prev_drain_rate,
                   hc.cr_prev_grad_ambgood, hc.cr_prev_surv_ambgood,
                   rt.cr_prev_resolved_ambgood, rt.cr_prev_drain_rate_ambgood,
                   cr.name_dup_24h, cr.sym_dup_24h,
                   hn.nm_prev_grad, hn.nm_prev_drain, hn.nm_prev_surv,
                   hn.nm_prev_grad_ambgood, hn.nm_prev_surv_ambgood,
                   length(k.token_name) AS name_len, length(k.symbol) AS sym_len,
                   (k.uri ILIKE '%ipfs%')::INT AS uri_ipfs,
                   coalesce(k.is_mayhem_mode, false)::INT AS mayhem,
                   (k.creator <> k.tx_signer)::INT AS creator_ne_signer,
                   hour(to_timestamp(k.created_ts)) AS hour_utc,
                   coalesce(b.n_trades, 0) AS n_trades, coalesce(b.n_buys, 0) AS n_buys,
                   coalesce(b.n_sells, 0) AS n_sells, coalesce(b.n_wallets, 0) AS n_wallets,
                   coalesce(b.n_wallets_other, 0) AS n_wallets_other,
                   coalesce(b.buy_sol, 0) AS buy_sol, coalesce(b.sell_sol, 0) AS sell_sol,
                   coalesce(b.cr_buy_sol, 0) AS cr_buy_sol, coalesce(b.cr_sell_sol, 0) AS cr_sell_sol,
                   coalesce(b.cr_sold, 0) AS cr_sold,
                   coalesce(b.real_sol_now, 0) AS real_sol_now, coalesce(b.real_sol_max, 0) AS real_sol_max,
                   coalesce(b.drained_now, 0) AS drained_now,
                   b.first_other_offset, b.max_buy_sol{bun_out},
                   ((k.graduated_ts IS NULL OR k.graduated_ts > k.created_ts + {t})
                    AND (coalesce(b.real_sol_max, 0) = 0
                         OR coalesce(b.real_sol_now, 0) > {OPEN_MIN_FRAC} * b.real_sol_max))::INT AS open_t
            FROM tok k
            JOIN cr USING (mint)
            LEFT JOIN h_cr hc USING (mint)
            LEFT JOIN cr_rate rt USING (mint)
            LEFT JOIN h_nm hn USING (mint)
            LEFT JOIN beh b USING (mint)
            ) TO '{out.as_posix()}' (FORMAT parquet)
        """)
        n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
        print(f"features t={t}s: {n:,} rows -> {out.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--bundle", action="store_true", help="add creation-slot bundle features")
    a = ap.parse_args()
    build_features(a.checkpoints, a.bundle)


if __name__ == "__main__":
    main()
