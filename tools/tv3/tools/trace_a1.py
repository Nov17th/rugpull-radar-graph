"""Trace new A1 exclusions without changing published token schemas."""
import os
from pathlib import Path
import duckdb

qroot=Path(os.environ["TV3_QUOTE_DIR"])
processed=Path(os.environ["TV3_PROCESSED"])
case=Path(os.environ["TV3_CASE"])
c=duckdb.connect(config={"threads":min(4,int(os.environ.get("DUCKDB_THREADS","4"))),
                        "memory_limit":"4GB","temp_directory":str(case/"reason-spill")})
def rd(p): return "read_parquet('" + p.as_posix().replace("'","''") + "')"
a=rd(processed/"tv3check2/tokens.parquet")
b=rd(case/"result/tokens.parquet")
r=rd(qroot/"create_cols.parquet")
c.execute(f"""create view audit as select a.mint,c_vsol,a.exclude old_exclude,b.exclude trial_exclude,
case when c_vsol is null then 'missing reserve'
when c_vsol<>30000000000 then 'creation reserve differs from 30 billion' else 'A1 does not apply' end reason,
a.n_trades_24h=0 no_trade,a.is_mayhem_mode mayhem
from {a} a join {b} b on a.mint=b.mint left join {r} r on a.mint=r.mint""")
print(c.execute("""select reason,no_trade,mayhem,count(*),count_if(old_exclude),
count_if(trial_exclude and not old_exclude) from audit group by all order by all""").fetchall())
if os.environ.get("TV3_PRIVATE_REASON_OUT"):
    p=Path(os.environ["TV3_PRIVATE_REASON_OUT"])
    if p.exists(): raise FileExistsError(p)
    target=p.as_posix().replace("'","''")
    c.execute(f"copy audit to '{target}' (format parquet)")
