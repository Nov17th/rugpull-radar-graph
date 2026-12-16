from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import duckdb

base=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ["TV3_CODE"])))
from src.data.offline_creates import enrich_creates, sql_path as lit

source=Path(os.environ["TV3_PROCESSED"])
qsrc=Path(os.environ["TV3_QUOTE_DIR"])/"create_cols.parquet"
work=Path(os.environ["TV3_CACHE"]).parent
work.mkdir(parents=True,exist_ok=True)
out=Path(os.environ["TV3_CACHE"])
con=duckdb.connect(config={"threads":4,"memory_limit":"4GB","temp_directory":str(work/"spill")})
def day(d): return int(datetime(2026,8,d,tzinfo=timezone.utc).timestamp())
s,e=day(10),day(28)
if not out.exists():
    bounded=work/"creates-source.parquet"
    con.execute(f"""copy (select * from read_parquet({lit(source/"creates.parquet")})
        where created_ts >= {day(5)} and created_ts < {e})
        to {lit(bounded)} (format parquet)""")
    enrich_creates(con,bounded,qsrc,out,s,e)
tokens=source/"tv3check2/tokens.parquet"
print("dev rows, missing reserve, reserve flagged, already exclude, extra, extra no trade",con.execute(f"""
select count(*),count_if(c.virtual_sol_reserves is null),count_if(c.virtual_sol_reserves<>30000000000),
count_if(t.exclude and c.virtual_sol_reserves<>30000000000),
count_if(not t.exclude and c.virtual_sol_reserves<>30000000000),
count_if(not t.exclude and c.virtual_sol_reserves<>30000000000 and n_trades_24h=0)
from read_parquet({lit(tokens)}) t join read_parquet({lit(out)}) c using(mint)
where c.created_ts>={s} and c.created_ts<{e}
""").fetchone(),flush=True)
print("cache outside approved dev (creation history preserved, reserve not certified)",
      con.execute(f"select count(*) from read_parquet({lit(out)}) where created_ts<{s} or created_ts>={e}").fetchone())
