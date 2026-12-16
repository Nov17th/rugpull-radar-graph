import os
from pathlib import Path
from datetime import datetime,timezone
import duckdb
base=Path(__file__).resolve().parent
p=Path(os.environ["TV3_PROCESSED"])
z=Path(os.environ["TV3_QUOTE_DIR"])
c=duckdb.connect(config={"threads":4,"memory_limit":"4GB","temp_directory":str(Path(os.environ["TV3_CASE"])/"audit-spill")})
def path(f): return "'"+f.as_posix().replace("'","''")+"'"
def read(f): return f"read_parquet({path(f)})"
def q(sql):return c.execute(sql).fetchall()
def s(d):return int(datetime(2026,8,d,tzinfo=timezone.utc).timestamp())
for n,f in [("t",p/"tv3check2/tokens.parquet"),("r",z/"create_cols.parquet")]:
    q(f"create view {n} as select * from {read(f)}")
    print(n,q(f"select count(*),count(*)-count(mint),count(mint)-count(distinct mint) from {n}"))
print("coverage",q(f"select count_if(created_ts<{s(10)} or created_ts>={s(28)} or created_ts is null) from t"))
print("missing each/NULL reserve",q("select count_if(t.mint is null),count_if(r.mint is null),count_if(r.mint is not null and c_vsol is null) from t full join r using(mint)"))
q(f"""create view x as select t.*,c_vsol,
case when created_ts<{s(15)} then 'history' when created_ts<{s(21)} then 'train' when created_ts<{s(22)} then 'purge'
when created_ts<{s(24)} then 'val' else 'test' end split,
n_late_trades>=5 and n_late_wallets>=3 and label=0 pick
from t join r using(mint) where c_vsol<>30000000000""")
q("""create view cohort as select *,pick and not grad_24h and not drained_1h and max_real_sol_24h<0.1 floor_flip,
label is distinct from (grad_24h or (not drained_1h and n_late_trades>=5 and n_late_wallets>=3))::int counter_flip from x""")
for cond in ("true","split in ('train','val','test')"):
  print(cond,q(f"""select count(*), count_if(not exclude),count_if(pick),count_if(pick and not exclude),
  count_if(pick and grad_24h),count_if(pick and drained_1h),count_if(pick and max_real_sol_24h<0.1),
  count_if(floor_flip),count_if(floor_flip and not exclude),count_if(counter_flip),count_if(counter_flip and not exclude),
  count_if(pick and (peak_1h < 0.1 or peak_1h is null)),count_if(pick and not exclude and n_trades_24h=0)
  from cohort where {cond}"""))
print("split / cohort / kept / pick / kept pick / drained / flip / kept flip",q("""select split,count(*),count_if(not exclude),
count_if(pick),count_if(pick and not exclude),count_if(pick and drained_1h),count_if(counter_flip),count_if(counter_flip and not exclude)
from cohort group by 1 order by min(created_ts)"""))
parts=sorted((z/"parts").glob("trade_*.parquet"))
fs=sorted((p/"trades_t4").glob("trade_*.parquet"))
assert len(fs)==43 and [f.name for f in fs]==[f.name for f in parts]
arg=lambda items:"["+",".join(map(path,items))+"]"
q(f"""create temp table zero as select mint,sum(n) n,sum(n_all0) n0
from read_parquet({arg(parts)}) group by 1""")
print("zq traded/missing reserve cohort/extra reserve cohort/mixed",q("""select
count_if(x.mint is not null and coalesce(z.n=z.n0,false)),count_if(x.n_trades_24h>0 and not coalesce(z.n=z.n0,false)),
count_if(z.n=z.n0 and x.mint is null),count_if(z.n0>0 and z.n0<z.n)
from x full join zero z using(mint)"""))
q(f"""create temp table late as
with raw as (select a.*,struct_pack(f:=parse_filename(filename,true),r:=hf_row) k
from read_parquet({arg(fs)},filename=true) a semi join x b on a.mint=b.mint),
d as (select mint,wallet,arg_min(offset_s,k) dt from raw group by mint,wallet,slot,tx_index,is_buy,sol)
select d.mint,count(*) n,count(distinct d.wallet) w from d inner join x on d.mint=x.mint
where d.dt>3600 and d.dt<=86400 and d.wallet<>x.creator group by d.mint""")
print("recalc traded count / count diff / wallets diff / eligibility diff",q("""select count(*),
count_if(coalesce(l.n,0)<>n_late_trades),count_if(coalesce(l.w,0)<>n_late_wallets),
count_if((coalesce(l.n,0)>=5 and coalesce(l.w,0)>=3)<>(n_late_trades>=5 and n_late_wallets>=3))
from x left join late l on x.mint=l.mint where n_trades_24h>0"""))
