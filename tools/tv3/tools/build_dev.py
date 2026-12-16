"""Build full TV3 dev from verified processed Parquet, one shard at a time."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

threads=int(os.environ.get("DUCKDB_THREADS","4"))
assert threads in (1,2,4)
os.environ.update(DUCKDB_THREADS=str(threads), DUCKDB_MEMORY_LIMIT="4GB", PIPELINE_PRESET="dev",
                  TV3_REQUIRE_RESERVE="1", FEAT_BUCKETS="1")
base=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ["TV3_CODE"])))
import duckdb
from src import config
from src.data import labels
from src.data.offline_creates import sql_path as lit
from src.features import baseline_features as features

work=Path(os.environ["TV3_CASE"])
work.mkdir(parents=True,exist_ok=True)
out=work/"result"
out.mkdir(exist_ok=True)
state=work/"run_state"
state.mkdir(exist_ok=True)
config.DATA=work
p=Path(os.environ["TV3_PROCESSED"])
cache=Path(os.environ["TV3_CACHE"])
files=sorted((p/"trades_t4").glob("trade_*.parquet"))
assert len(files)==43 and all("20260810"<=f.name[6:14]<="20260829" for f in files)
def day(d): return int(datetime(2026,8,d,tzinfo=timezone.utc).timestamp())
s,e=day(10),day(28)
limit=e+90000
def log(*args): print(*args,flush=True)
original_duck=config.duck
def configure(con):
    con=original_duck(con)
    actual,limit=con.execute("select current_setting('threads'),current_setting('memory_limit')").fetchone()
    assert actual==threads
    log("effective build connection",actual,limit)
    return con
config.duck=labels.duck=features.duck=configure
def connect(): return configure(duckdb.connect())
def read(f): return f"read_parquet({lit(f)})"
def multi(fs, extra=""): return "read_parquet(["+",".join(map(lit,fs))+"]"+extra+")"
def mark(name): (state/f"{name}.done").touch()
def done(name): return (state/f"{name}.done").is_file()
def copy(con,query,path): con.execute(f"copy ({query}) to {lit(path)} (format parquet)")
def all_inputs(): return multi(files,", filename=true")
m=16
key="mint,wallet,slot,tx_index,is_buy,sol"
def trade_source(file,where=""):
    raw=read(file)
    return f"""(select {key},arg_min(ts,k) ts,arg_min(offset_s,k) offset_s,arg_min(real_sol,k) real_sol,
      min(k).f src_file,min(k).r src_row
      from (select *,struct_pack(f:=source_file,r:=hf_row) k from {raw} {"where "+where if where else ""}) group by {key})"""

disk=shutil.disk_usage(work).free
# Leave headroom for the materialized source shards, output and DuckDB spill.
assert disk>12*1024**3,disk
coverage_path=work/"coverage.json"
if "--preflight" in sys.argv:
    with connect() as con:
        bounds = con.execute(f"select count(*),count(distinct mint),count_if(virtual_sol_reserves is null) from {read(cache)} where created_ts>={s} and created_ts<{e}").fetchone()
        assert bounds==(710921,710921,0),bounds
        schema=con.execute(f"""select name,type,count(distinct file_name) from parquet_schema([{','.join(map(lit,files))}])
         where name in ('hf_row','ts') group by all order by 1""").fetchall()
        assert schema==[("hf_row","INT64",43),("ts","INT64",43)],schema
    log("preflight OK",len(files),bounds)
    raise SystemExit(0)
if not done("prepare"):
    with connect() as con:
        assert con.execute(f"select count(*),count(distinct mint),count_if(virtual_sol_reserves is null) from {read(cache)} where created_ts>={s} and created_ts<{e}").fetchone()==(710921,710921,0)
        cols=con.execute(f"""select name,type,count(distinct file_name) from parquet_schema([{','.join(map(lit,files))}])
        where name in ('hf_row','ts') group by all order by 1""").fetchall()
        assert cols==[("hf_row","INT64",43),("ts","INT64",43)],cols
        con.execute(f"""create temp view accepted as select mint from {read(cache)} where created_ts>={s} and created_ts<{e}""")
        con.execute(f"""copy (select a.* exclude(filename),parse_filename(filename,true) source_file,hash(a.mint)%{m} shard
          from {all_inputs()} a semi join accepted b on a.mint=b.mint where ts between {s} and {limit})
          to {lit(work/'trade-shards')} (format parquet, partition_by(shard), overwrite_or_ignore)""")
        # Recover the exact upper timestamp from the deduplicated trades at the trailing edge.
        q=f"""with tail as (select a.* from {all_inputs()} a semi join accepted b on a.mint=b.mint
          where ts between {e+86400-7200} and {limit}),
          keys as (select distinct {key} from tail),
          ordered as (
          select arg_min(a.ts,struct_pack(f:=parse_filename(a.filename,true),r:=a.hf_row)) ts
          from {all_inputs()} a inner join keys b on """+" and ".join(f"a.{k} is not distinct from b.{k}" for k in key.split(","))+f"""
          where a.ts between {s} and {limit} group by {','.join('a.'+k for k in key.split(','))})
          select max(ts) from ordered"""
        cov=con.execute(q).fetchone()[0]
        # Late follow-up can end earlier than the last creation's +24h.
        assert cov is not None and cov>=e+86400-7200,cov
        copy(con,f"select * from {read(p/'graduates.parquet')} where graduated_ts<={cov}",work/"graduates.parquet")
        gaps=f"""with events as (
          select 'create' kind,created_ts ts from {read(p/'creates.parquet')} where created_ts between {day(5)} and {day(29)}
          union all select 'trade',ts from {all_inputs()}
          ), d as (select distinct kind,ts from events), a as (select kind,ts gap_start,lead(ts) over(partition by kind order by ts) gap_end from d)
          select *,gap_end-gap_start dur_s from a where (kind='create' and gap_end-gap_start>=600)
          or (kind='trade' and gap_end-gap_start>=300)"""
        con.execute(f"copy ({gaps}) to {lit(work/'data_gaps.csv')} (format csv, header)")
        region=f"""where (kind='trade' and dur_s>=300 and gap_start<{e+86400} and gap_end>{s})
          or (kind='create' and dur_s>=600 and gap_start<{e} and gap_end>{day(5)})"""
        columns="kind,gap_start,gap_end,dur_s"
        a=f"select {columns} from read_csv_auto({lit(work/'data_gaps.csv')}) {region}"
        b=f"select {columns} from read_csv_auto({lit(p/'data_gaps.csv')}) {region}"
        log("gaps only local/reference",con.execute(f"select count(*) from ({a} except all {b}) union all select count(*) from ({b} except all {a})").fetchall())
        coverage_path.write_text(json.dumps({"observed_trade_end":cov,"disk_free_preflight":disk,
           "source_commit_claim":"ab6b5950d90f62e14b559017f588eec1eb95e0e6", "trade_raw_source_revision":"unverified",
           "creates":str(cache),"trades":[str(f) for f in files],"graduates":str(p/"graduates.parquet"),
           "development_window_utc":["2026-08-10","2026-08-28"],"shards":m,"memory_limit":"4GB","threads":threads,
           "duckdb":duckdb.__version__,"python":sys.version.split()[0]},indent=2),encoding="utf-8")
    mark("prepare")
cov=json.loads(coverage_path.read_text())["observed_trade_end"]
log("preflight approved; observed trade end",datetime.fromtimestamp(cov,timezone.utc).isoformat())
for i in range(m):
    stage=work/f"shard-{i:02d}"
    stage.mkdir(exist_ok=True)
    shard_paths=sorted((work/f"trade-shards/shard={i}").glob("*.parquet"))
    assert len(shard_paths)==1,shard_paths
    trade=shard_paths[0]
    if not done(f"labels-{i:02d}"):
        with connect() as con:
            copy(con,f"select * from {read(cache)} where created_ts>={s} and created_ts<{e} and hash(mint)%{m}={i}",stage/"creates.parquet")
        grad=stage/"graduates.parquet"
        if not grad.exists(): shutil.copyfile(work/"graduates.parquet",grad)
        labels.PROC=labels.OUT=stage
        labels.GAPS_CSV=work/"data_gaps.csv"
        labels.trades_src=lambda where="", f=trade: trade_source(f,where)
        labels.build_tokens("2026-08-10","2026-08-28",observed_trade_end=cov)
        mark(f"labels-{i:02d}")
        log("labels shard",i+1,"of",m)
if not done("tokens"):
    with connect() as con:
        copy(con,"select * from "+multi([work/f"shard-{i:02d}/tokens.parquet" for i in range(m)]),out/"tokens.parquet")
    mark("tokens")
context=work/"history-context"
context.mkdir(exist_ok=True)
if not (context/"creates.parquet").exists(): shutil.copyfile(cache,context/"creates.parquet")
with connect() as shared:
    if not done("features"):
        features.PROC=context
        features.OUT=out
        features._history_tables(shared)
        shared.execute("alter table tok rename to tok_all")
        actual_duck=features.duck
        actual_history=features._history_tables
        class Borrow:
            def connect(self): return shared
        actual_db=features.duckdb
        try:
            features.duckdb=Borrow()
            features.duck=lambda active: active
            for i in range(m):
                if done(f"features-{i:02d}"): continue
                stage=work/f"shard-{i:02d}"
                trade=next((work/f"trade-shards/shard={i}").glob("*.parquet"))
                def history(conn, i=i):
                    for name in ("tok","tr","beh"): conn.execute(f"drop table if exists {name}")
                    conn.execute(f"create temp table tok as select * from tok_all where hash(mint)%{m}={i}")
                features._history_tables=history
                features.trades_src=lambda where="", f=trade: trade_source(f,where)
                features.OUT=stage
                features.build_features(config.CHECKPOINTS,bundle=True)
                mark(f"features-{i:02d}")
                log("features shard",i+1,"of",m)
        finally:
            features.duckdb=actual_db
            features.duck=actual_duck
            features._history_tables=actual_history
        for t in config.CHECKPOINTS:
            name=f"features_{t}s.parquet"
            copy(shared,"select * from "+multi([work/f"shard-{i:02d}/{name}" for i in range(m)]),out/name)
        mark("features")
log("full dev output complete",out)
