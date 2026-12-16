"""Verify full DEV trial, including a separate reference-based A1 history correction."""
from datetime import datetime, timezone
import os
from pathlib import Path
import duckdb
base=Path(__file__).resolve().parent
p=Path(os.environ["TV3_PROCESSED"])/"tv3check2"
work=Path(os.environ["TV3_CASE"])
out=work/"result"
cache=Path(os.environ["TV3_CACHE"])
c=duckdb.connect(config={"threads":4,"memory_limit":"4GB","temp_directory":str(work/"compare-spill")})
def lit(f): return "'"+f.as_posix().replace("'","''")+"'"
def relation(f): return f"read_parquet({lit(f)})"
def q(sql): return c.execute(sql).fetchall()
def view(name,file): q(f"create or replace temp view {name} as select * from {relation(file)}")
def day(d): return int(datetime(2026,8,d,tzinfo=timezone.utc).timestamp())
def log(*a): print(*a,flush=True)
view("old",p/"tokens.parquet")
view("new",out/"tokens.parquet")
view("cr0",cache)
log("creation cache earliest/latest and rows before train",q(f"""select min(created_ts),max(created_ts),
    count_if(created_ts<{day(15)}) from cr0"""))
inputs=sorted((p.parent/"trades_t4").glob("trade_*.parquet"))
arg="["+",".join(map(lit,inputs))+"]"
log("raw trade footer min/max and row groups without timestamp stats",q(f"""select
    min(try_cast(stats_min_value as bigint)),max(try_cast(stats_max_value as bigint)),
    count(*)-count(try_cast(stats_max_value as bigint)) from parquet_metadata({arg}) where path_in_schema='ts'"""))
for n in ["old","new"]:
    log(n,"rows/null/duplicate, ts min,max",q(f"""select count(*),count(*)-count(mint),count(mint)-count(distinct mint),
    min(created_ts),max(created_ts) from {n}"""))
q(f"""create temp table correction as select old.*,cr0.virtual_sol_reserves<>30000000000 a1,
case when old.created_ts<{day(15)} then 'history' when old.created_ts<{day(21)} then 'train'
when old.created_ts<{day(22)} then 'purge' when old.created_ts<{day(24)} then 'val' else 'test' end split
from old inner join cr0 on old.mint=cr0.mint""")
log("tokens mint only old/new",q("""select count_if(old.mint is not null and new.mint is null),
count_if(old.mint is null and new.mint is not null) from old full join new on old.mint=new.mint"""))
cols=[x[0] for x in q("describe new") if x[0]!="mint"]
diff=q("select "+",".join(f'count_if(a."{x}" is distinct from b."{x}")' for x in cols)+" from old a inner join new b on a.mint=b.mint")[0]
log("token exact changes",{x:n for x,n in zip(cols,diff) if n})
log("split total / a1 / already excluded / added / mayhem added / no trade added / unexplained exclusion",
q("""select split,count(*),count_if(a1),count_if(a1 and a.exclude),count_if(a1 and not a.exclude),
count_if(a1 and not a.exclude and a.is_mayhem_mode),
count_if(a1 and not a.exclude and a.n_trades_24h=0),count_if(b.exclude is distinct from (a.exclude or a1))
from correction a join new b on a.mint=b.mint group by 1 order by min(a.created_ts)"""))
for key,alias in [("creator","cr"),("lower(trim(token_name))","nm")]:
    q(f"""create temp table {alias} as with e as (
      select mint,{key} k,created_ts ts,0 ord,0 g,0 d,0 u from correction
      union all select null,{key},graduated_ts,1,1,0,0 from correction where a1 and not exclude and not grad_5s and graduated_ts is not null
      union all select null,{key},drain_ts,1,0,1,0 from correction where a1 and not exclude and drain_ts is not null
      union all select null,{key},outcome_ts,1,0,0,1 from correction where a1 and not exclude and label=1)
      select mint,sum(g) over w g,sum(d) over w d,sum(u) over w u from e
      window w as(partition by k order by ts*2+ord range between 864000 preceding and current row)
      qualify mint is not null""")
for t in [0,30,60,300]:
    f=f"features_{t}s.parquet"
    view("a",p/f)
    view("b",out/f)
    log(t,"mint counts and integrity",q("""select count(a.mint),count(b.mint),count(distinct a.mint),count(distinct b.mint),
    count_if(a.mint is null),count_if(b.mint is null) from a full join b on a.mint=b.mint"""))
    checks=[x[0] for x in q("describe b") if x[0]!="mint"]
    differences=q("select "+",".join(f'count_if(a."{x}" is distinct from b."{x}")' for x in checks)+" from a inner join b on a.mint=b.mint")[0]
    log(t,"exact differing columns",{k:n for k,n in zip(checks,differences) if n})
    tests=[]
    for alias in ["cr","nm"]:
        for feature,x in [("grad","g"),("drain","d"),("surv","u")]:
            col=alias+"_prev_"+feature
            tests.append(f"count_if(b.{col} is distinct from (a.{col}-{alias}.{x}))")
    tests.append("count_if(b.cr_prev_drain_rate is distinct from (a.cr_prev_drain-cr.d)/nullif(b.cr_prev_5d,0))")
    log(t,"unexplained history deltas",q("select "+",".join(tests)+" from a join b on a.mint=b.mint join cr on a.mint=cr.mint join nm on a.mint=nm.mint"))
    log(t,"token alignment (label/exclude)",q("""select count_if(b.label is distinct from new.label),count_if(b.exclude is distinct from new.exclude)
      from b join new on b.mint=new.mint"""))
    log(t,"split/open counts old and new / removed by A1",q("""select c.split,
      count_if(a.open_t=1 and not a.exclude),count_if(b.open_t=1 and not b.exclude),
      count_if(a.open_t=1 and not a.exclude and c.a1)
      from a join b on a.mint=b.mint join correction c on a.mint=c.mint group by 1 order by min(c.created_ts)"""))
