import pathlib,os,duckdb,hashlib,json
from datetime import datetime,timezone
base=pathlib.Path(os.environ["TV3_AUDIT_DIR"])
base.mkdir(parents=True,exist_ok=True)
bundle=pathlib.Path(__file__).resolve().parents[2]
proc=pathlib.Path(os.environ["TV3_PROCESSED"])
case=pathlib.Path(os.environ["TV3_CASE_2"])
quote=pathlib.Path(os.environ["TV3_QUOTE_DIR"])
m=json.loads((bundle/"INPUT_SHA256.json").read_text())
manifest=json.loads((bundle/"OUTPUT_SHA256.json").read_text())
rows=[]
for r in m["files"]+manifest["cases"]["2"]:
    p=({"processed":proc,"quote":quote}.get(r.get("root"),case))/r["relative"]
    with p.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
    assert (sha,p.stat().st_size)==(r["sha256"],r["bytes"]),p.name
    rows.append(dict(root=r.get("root","case_2"),relative=r["relative"],sha256=sha,bytes=p.stat().st_size))
print("inputs verified",len(rows),flush=True)
(base/"inputs.json").write_text(json.dumps(rows,indent=2))
c=duckdb.connect(str(base/"audit.duckdb"),config={"threads":4,"memory_limit":"4GB","temp_directory":str(base/"spill")})
def q(s):return c.execute(s).fetchall()
def lit(x):return "'"+pathlib.Path(x).as_posix().replace("'","''")+"'"
def rd(x):return f"read_parquet({lit(x)})"
def d(n):return int(datetime(2026,8,n,tzinfo=timezone.utc).timestamp())
fs=sorted((proc/"trades_t4").glob("trade_*.parquet"))
assert len(fs)==43
s,e=d(10),d(28)
lim=e+90000
raw="read_parquet(["+",".join(map(lit,fs))+"],filename=true)"
q(f"""create or replace table tokens as select t.*,r.c_vsol,
case when created_ts<{d(15)} then 'history' when created_ts<{d(21)} then 'train'
when created_ts<{d(22)} then 'purge' when created_ts<{d(24)} then 'val' else 'test' end split
from {rd(case/'result/tokens.parquet')} t join {rd(quote/'create_cols.parquet')} r on t.mint=r.mint""")
assert q("select count(*),count(distinct mint),count(c_vsol) from tokens")[0]==(710921,710921,710921)
assert q(f"select count(*) from tokens where created_ts<{s} or created_ts>={e} or created_ts is null")[0][0]==0
if not (base/"partitions.done").exists():
    q(f"""copy (select a.* exclude(filename),parse_filename(filename,true) f,k.created_ts,t.creator,hash(a.mint)%32 shard
    from {raw} a join tokens k on a.mint=k.mint join (select mint,creator from tokens) t on a.mint=t.mint
    where a.ts between {s} and {lim} or a.ts is null)
    to {lit(base/'trade-work')} (format parquet,partition_by(shard),overwrite_or_ignore)""")
    (base/"partitions.done").touch()
key="mint,wallet,slot,tx_index,is_buy,sol"
metrics=[]
for i in range(32):
    paths=sorted((base/f"trade-work/shard={i}").glob("*.parquet"))
    src="read_parquet(["+",".join(map(lit,paths))+"])"
    row=q(f"""select count(*),count(*) filter(where wallet is null),count(*) filter(where tx_index is null),
    count(*) filter(where hf_row is null or hf_row<0),count(*) filter(where ts<created_ts or offset_s<0),
    count(*) filter(where offset_s>86400),count(*) filter(where ts-created_ts is distinct from offset_s),
    count(*) filter(where real_sol is null or sol is null or is_buy is null or ts is null)
    from {src}""")[0]; metrics.append(row)
    q(f"""create or replace temp table dt as
    with a as (select {key},arg_min(struct_pack(t:=ts,o:=offset_s,r:=real_sol),struct_pack(f:=f,i:=hf_row)) v,
    min(struct_pack(f:=f,i:=hf_row)) tie
    from {src} where ts between {s} and {lim} group by {key})
    select a.* exclude(v),v.t ts,v.o dt,v.r real_sol,t.creator from a join tokens t on a.mint=t.mint""")
    q(f"""create or replace temp table m as select mint,count(*) n,count(distinct wallet) w,
       count(*) filter(where dt between 0 and 3600) n1,
       count(*) filter(where dt>3600 and dt<=86400 and wallet<>creator) late,
       count(distinct wallet) filter(where dt>3600 and dt<=86400 and wallet<>creator) wallets,
       max(real_sol) max_sol,max(real_sol) filter(where dt between 0 and 3600) peak,
       max(real_sol) filter(where dt>3600 and dt<=86400) late_peak,
       first(real_sol order by slot desc,coalesce(tx_index,2147483647) desc,tie.f desc,tie.i desc)
          filter(where dt between 0 and 3600 and real_sol is not null) last_sol,
       first(ts order by slot desc,coalesce(tx_index,2147483647) desc,tie.f desc,tie.i desc)
          filter(where dt between 0 and 3600) last_ts,
       max(ts) coverage_ts from dt group by mint""")
    q("""create or replace temp table top_wallet as select mint,max(n) max_late_wallet
    from (select mint,wallet,count(*) n from dt where dt>3600 and dt<=86400 and wallet<>creator group by mint,wallet)
    group by mint""")
    q(f"""copy (select m.*,coalesce(max_late_wallet,0) max_late_wallet from m left join top_wallet w on m.mint=w.mint)
    to {lit(base/f'metrics-{i:02}.parquet')} (format parquet)""")
    print("computed shard",i+1,"of 32",flush=True)
q(f"""create or replace table trades_metrics as select * from read_parquet([{','.join(lit(f) for f in sorted(base.glob('metrics-*.parquet')))}])""")
counts={"raw_rows":0,"null_wallet":0,"null_tx_index":0,"missing_hf_row":0,"pre_creation":0,"over_24h":0,"offset_timestamp_mismatch":0,"null_trade_fields":0}
counts.update(zip(counts,map(sum,zip(*metrics))))
counts["dedup_rows"]=q("select sum(n) from trades_metrics")[0][0]
counts["removed_duplicates"]=counts["raw_rows"]-counts["dedup_rows"]
counts["cover_end"]=q("select max(coverage_ts) from trades_metrics")[0][0]
(base/"raw_checks.json").write_text(json.dumps(counts,indent=2))
print(counts,flush=True)
