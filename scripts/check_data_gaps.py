"""Find gaps and anomalies in the HF data over the whole period (run after src.data.build_tables).

    python scripts/check_data_gaps.py     # prints a report and writes data/processed/data_gaps.csv

Reads creates.parquet, graduates.parquet and trades/*.parquet only. src.data.labels reads data_gaps.csv to set
the gap columns and `exclude`. Findings are summarised in docs/DATA_GAPS.md.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import duckdb  # noqa: E402

from src.config import PROC, duck, trades_src  # noqa: E402

C = f"'{(PROC / 'creates.parquet').as_posix()}'"
G = f"'{(PROC / 'graduates.parquet').as_posix()}'"
T = trades_src()
# Gaps (DISTINCT ts) and per-token maxima do not change with de-duplication, so these steps read the files
# directly: de-duplicating 197 million trades needs more than 4 GB of memory.
TR = f"read_parquet('{(PROC / 'trades' / '*.parquet').as_posix()}')"
# A gap is longer than: create ~17 tokens/min, trade thousands of trades/min, graduate ~15/hour
GAP_MIN_S = {"create": 600, "trade": 300, "graduate": 3600}

sealed = os.environ.get("PIPELINE_PRESET") == "final"
graduate_events = "" if sealed else f"UNION ALL SELECT 'graduate', graduated_ts FROM {G}"

con = duckdb.connect()
duck(con)
q = lambda s: con.execute(s).fetchall()  # noqa: E731


def show(title, rows):
    print(f"\n## {title}")
    for r in rows:
        print("  ", r)


# 1. Coverage of each table
if not sealed:
    show("Coverage (table, first, last, rows)", q(f"""
    SELECT 'create', to_timestamp(min(created_ts)), to_timestamp(max(created_ts)), count(*) FROM {C}
    UNION ALL SELECT 'graduate', to_timestamp(min(graduated_ts)), to_timestamp(max(graduated_ts)), count(*) FROM {G}
    UNION ALL SELECT 'trade', to_timestamp(min(ts)), to_timestamp(max(ts)), count(*) FROM {T}"""))

# 2. Gaps: time between two consecutive events longer than the threshold
con.execute(f"""
CREATE TABLE gaps AS
WITH ev AS (
    SELECT 'create' kind, created_ts ts FROM {C}
    {graduate_events}
    UNION ALL SELECT 'trade', ts FROM {TR}
), d AS (SELECT DISTINCT kind, ts FROM ev),
l AS (SELECT kind, ts AS gap_start, lead(ts) OVER (PARTITION BY kind ORDER BY ts) AS gap_end FROM d)
SELECT kind, gap_start, gap_end, gap_end - gap_start AS dur_s FROM l
WHERE (kind = 'create' AND gap_end - gap_start >= {GAP_MIN_S['create']})
   OR (kind = 'trade' AND gap_end - gap_start >= {GAP_MIN_S['trade']})
   OR (kind = 'graduate' AND gap_end - gap_start >= {GAP_MIN_S['graduate']})
ORDER BY gap_start""")
con.execute(f"COPY gaps TO '{(PROC / 'data_gaps.csv').as_posix()}' (HEADER)")
show("Gaps (kind, start, end, minutes)", q("""
    SELECT kind, to_timestamp(gap_start), to_timestamp(gap_end), round(dur_s / 60.0, 1) FROM gaps ORDER BY gap_start"""))

# The sealed pipeline only needs gaps; outcome diagnostics are for dev.
if sealed:
    con.close()
    raise SystemExit(0)

# 3. Graduations without a create (token created before the data starts, or create missing)
show("Graduations without a create, by day (days with > 60 only)", q(f"""
    SELECT strftime(to_timestamp(graduated_ts), '%m-%d'), count(*) FROM {G} g ANTI JOIN {C} c USING (mint)
    GROUP BY 1 HAVING count(*) > 60 ORDER BY 1"""))

# 4. Can graduation be inferred from trades? Peak curve of graduated tokens
con.execute(f"""
CREATE TABLE mx AS
SELECT t.mint, max(t.real_sol) AS max_sol, max(t.ts) AS last_ts
FROM {TR} t GROUP BY 1""")
show("Peak real_sol of graduated tokens (n with trades, n with peak 0, p1, p5, p50)", q(f"""
    SELECT count(*), count(*) FILTER (WHERE max_sol <= 0), quantile_cont(max_sol, [0.01, 0.05, 0.5])
    FROM mx JOIN {G} USING (mint)"""))
show("Tokens WITHOUT a graduation whose peak real_sol >= 0.9 x the median of graduated tokens, by day (>= 5)", q(f"""
    WITH th AS (SELECT 0.9 * quantile_cont(max_sol, 0.5) v FROM mx JOIN {G} USING (mint))
    SELECT strftime(to_timestamp(c.created_ts), '%m-%d'), count(*)
    FROM mx JOIN {C} c USING (mint) ANTI JOIN {G} g USING (mint), th
    WHERE max_sol >= th.v GROUP BY 1 HAVING count(*) >= 5 ORDER BY 1"""))
show("Tokens with bonding-curve trades more than 60 s after graduation", q(f"""
    SELECT count(*) FROM mx JOIN {G} g USING (mint) WHERE last_ts > g.graduated_ts + 60"""))

# 5. Trade order: a null tx_index makes "the last trade of hour 1" ambiguous
show("Trades with null tx_index / all trades", q(f"SELECT count(*) FILTER (WHERE tx_index IS NULL), count(*) FROM {T}"))

# 6. Per creation day: tokens, share with trades, share graduated within 24 h, share in mayhem mode
show("By day (day, tokens, with trades, graduated 24 h, mayhem)", q(f"""
    SELECT strftime(to_timestamp(c.created_ts), '%m-%d') d, count(*),
           round(avg((mx.mint IS NOT NULL)::INT), 3),
           round(avg(coalesce(g.graduated_ts - c.created_ts BETWEEN 0 AND 86400, false)::INT), 4),
           round(avg(c.is_mayhem_mode::INT), 3)
    FROM {C} c LEFT JOIN mx USING (mint) LEFT JOIN {G} g USING (mint)
    GROUP BY 1 ORDER BY 1"""))
