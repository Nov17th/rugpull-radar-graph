"""Compare both complete dev builds exactly, by mint."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

left=Path(os.environ["TV3_CASE_2"])
right=Path(os.environ["TV3_CASE_4"])
processed=Path(os.environ["TV3_PROCESSED"])
out=Path(os.environ["TV3_COMPARE_DIR"])
out.mkdir(parents=True,exist_ok=True)
threads=int(os.environ.get("DUCKDB_THREADS","4"))
assert threads in (1,2,4)
con=duckdb.connect(config={"threads":threads,"memory_limit":"4GB","temp_directory":str(out/"spill")})
def lit(p): return "'"+p.as_posix().replace("'","''")+"'"
def q(s): return con.execute(s).fetchall()
def day(d): return int(datetime(2026,8,d,tzinfo=timezone.utc).timestamp())
parts={}
passed=True
for name in ["tokens",*[f"features_{i}s" for i in (0,30,60,300)]]:
    l=left/"result"/f"{name}.parquet"
    r=right/"result"/f"{name}.parquet"
    a,b=pq.read_schema(l),pq.read_schema(r)
    same=a.equals(b,check_metadata=False)
    q(f"create or replace temp view l as select * from read_parquet({lit(l)})")
    q(f"create or replace temp view r as select * from read_parquet({lit(r)})")
    cardinality=[q(f"select count(*),count(*)-count(mint),count(mint)-count(distinct mint) from {x}")[0] for x in ["l","r"]]
    joined="from l full join r on l.mint=r.mint"
    counts=q(f"select count_if(l.mint is null),count_if(r.mint is null) {joined}")[0]
    diff={}
    if same:
        cols=[x for x in a.names if x!="mint"]
        defs=",".join(f'count_if(l."{k}" is distinct from r."{k}")' for k in cols)
        diff=dict(zip(cols,q(f"select {defs} from l join r on l.mint=r.mint")[0]))
    stat={}
    for side in ["l","r"]:
        has_open="open_t" in a.names
        open_count=",count_if(not exclude and open_t=1)" if has_open else ""
        stat[side]=q(f"""select case when created_ts<{day(15)} then 'history' when created_ts<{day(21)} then 'train'
        when created_ts<{day(22)} then 'purge' when created_ts<{day(24)} then 'val' else 'test' end split,
        count(*),count_if(exclude){open_count} from {side} group by 1 order by min(created_ts)""")
    parts[name]=dict(schema_equal=same,column_count=len(a),cardinality=cardinality,only_4=counts[0],only_2=counts[1],
                     exact_differences_by_column=diff,split_counts=stat)
    passed &= same and all(x==(710921,0,0) for x in cardinality) and not any(counts) and not any(diff.values()) and stat["l"]==stat["r"]
    print(name,same,len(a),cardinality,counts,{k:n for k,n in diff.items() if n},flush=True)
def gaps(case):
    return f"""select lower(trim(kind)) kind,gap_start::bigint s,gap_end::bigint e,dur_s::bigint d
        from read_csv_auto({lit(case/'data_gaps.csv')})"""
gl,gr=gaps(left),gaps(right)
gap=q(f"select count(*) from ({gl} except all {gr}) union all select count(*) from ({gr} except all {gl})")
prior=processed/"tv3check2/tokens.parquet"
a1=q(f"""select count_if(a.exclude and not b.exclude),count_if(not a.exclude and b.exclude),
count_if(a.label is distinct from b.label) from read_parquet({lit(left/'result/tokens.parquet')}) a
join read_parquet({lit(prior)}) b on a.mint=b.mint""")[0]
passed &= gap==[(0,),(0,)] and a1==(16342,0,0)
payload=dict(threads=con.execute("select current_setting('threads')").fetchone()[0],
             tables=parts,gaps_only_2_and_only_4=gap,trial_add_removed_or_label_changed=a1,passed=passed)
(out/"comparison.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
print("gaps",gap,"A1 additions/removals/label changes",a1,"passed",passed)
if not passed: raise SystemExit(1)
