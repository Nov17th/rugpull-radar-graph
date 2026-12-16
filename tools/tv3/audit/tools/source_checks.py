import os
"""Coverage, source consistency, independent gaps, and old-cohort checks."""
import csv,json,pathlib,duckdb
from datetime import datetime,timezone
base=pathlib.Path(os.environ["TV3_AUDIT_DIR"])
p=pathlib.Path(os.environ["TV3_PROCESSED"])
case=pathlib.Path(os.environ["TV3_CASE_2"])
quote=pathlib.Path(os.environ["TV3_QUOTE_DIR"])
c=duckdb.connect(str(base/"audit.duckdb"),read_only=True,config={"threads":4,"memory_limit":"4GB","temp_directory":str(base/"spill")})
c.execute("set TimeZone = 'UTC'")
def q(s):return c.execute(s).fetchall()
def lit(p):return "'"+p.as_posix().replace("'","''")+"'"
def rd(p):return f"read_parquet({lit(p)})"
def day(d):return int(datetime(2026,8,d,tzinfo=timezone.utc).timestamp())
def log(a,sql):print(a,q(sql),flush=True)
files=sorted((p/"trades_t4").glob("trade_*.parquet"))
arg="["+",".join(map(lit,files))+"]"
log("trade-footer UTC observed feed min/max",f"""select to_timestamp(min(try_cast(stats_min_value as bigint))),
to_timestamp(max(try_cast(stats_max_value as bigint))) from parquet_metadata({arg}) where path_in_schema='ts'""")
log("creates key parity/only dev/field difference",f"""with src as (
 select * from {rd(p/'creates.parquet')} where created_ts>={day(10)} and created_ts<{day(28)})
select count(distinct src.mint),count(distinct t.mint),count(*) filter(where src.mint is null or t.mint is null),
count(*) filter(where src.created_ts is distinct from t.created_ts or src.creator is distinct from t.creator or src.is_mayhem_mode is distinct from t.is_mayhem_mode)
from src full join tokens t on src.mint=t.mint""")
q(f"""create temp table regenerated as with stamp as (
select 'trade' kind,ts from read_parquet({arg}) where ts between {day(10)} and {day(29)+86400}
union all select 'create',created_ts from {rd(p/'creates.parquet')} where created_ts between {day(5)} and {day(29)}
), nextstamp as (select kind,ts a,lead(ts) over(partition by kind order by ts) b from (select distinct kind,ts from stamp))
select kind,a,b,b-a duration from nextstamp where
(kind='trade' and b-a>=300 and a<{day(29)} and b>{day(10)}) or
(kind='create' and b-a>=600 and a<{day(28)} and b>{day(5)})""")
q(f"""create temp table existing as select kind,gap_start a,gap_end b,dur_s duration from read_csv_auto({lit(case/'data_gaps.csv')})
where (kind='trade' and dur_s>=300 and gap_start<{day(29)} and gap_end>{day(10)}) or
(kind='create' and dur_s>=600 and gap_start<{day(28)} and gap_end>{day(5)})""")
log("raw timestamp gap comparison total/only recomputed/only old", """select
(select count(*) from regenerated),(select count(*) from (select * from regenerated except all select * from existing)),
(select count(*) from (select * from existing except all select * from regenerated))""")
log("main/other A2 grad after drain, A3 observed grad>24, precreate, late peak", """select
case when split in ('train','val','test') and not exclude then 'main' else 'outside main' end,
count(*) filter(where not exclude and grad_24h and drained_1h and graduated_ts>drain_ts),
count(*) filter(where not exclude and graduated_ts>created_ts+86400),
count(*) filter(where graduated_ts<created_ts),count(*) filter(where short),count(*) filter(where short and not exclude),
count(*) filter(where amax<0) from checkrows group by 1 order by 1""")
log("old quote cohorts counts before/after exclude",f"""with a as (
select t.*,q.c_vsol from {rd(p/'tv3check2/tokens.parquet')} t inner join {rd(quote/'create_cols.parquet')} q on t.mint=q.mint),
x as (select *,label=0 and n_late_trades>=5 and n_late_wallets>=3 and c_vsol<>30000000000 pick,
created_ts>={day(15)} and (created_ts<{day(21)} or created_ts>={day(22)}) scored from a)
select count(*) filter(where pick),count(*) filter(where pick and not exclude),
count(*) filter(where pick and scored),count(*) filter(where pick and scored and not exclude) from x""")
q("""create temp view agg as select *,case when split in ('train','val','test') and not exclude then true else false end main from checkrows""")
log("denominators scope, size, positive, excludes, no trade, mayhem", """select main,count(*),sum(label),count(*) filter(where exclude),
count(*) filter(where an=0),count(*) filter(where is_mayhem_mode) from agg group by 1 order by 1""")
for col,name in [("split","split"),("utc_day","day"),("is_mayhem_mode","mayhem")]:
    por=f"read_csv_auto({lit(base/'anomalies_split_day_mayhem.csv')})"
    names=["strong_late_negative","recovered_negative","sparse_positive","unusual_graduate","concentrated","near_threshold","any_flag"]
    stats=",".join(f"sum({x}) {x},sum({x})/sum(n) {x}_rate" for x in names)
    q(f"""copy (select {col},label,sum(n) n,{stats} from {por}
     group by all order by 1,2) to {lit(base/f'anomalies_by_{name}.csv')} (header,format csv)""")
