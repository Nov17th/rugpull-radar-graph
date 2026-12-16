import os
"""Offline comparison against untouched TV3 outputs and rule sensitivity."""
import json,csv,pathlib,duckdb
from datetime import datetime,timezone
base=pathlib.Path(os.environ["TV3_AUDIT_DIR"])
proc=pathlib.Path(os.environ["TV3_PROCESSED"])
case=pathlib.Path(os.environ["TV3_CASE_2"])
c=duckdb.connect(str(base/"audit.duckdb"),config={"threads":4,"memory_limit":"4GB","temp_directory":str(base/"spill")})
c.execute("set TimeZone = 'UTC'")
def q(s):return c.execute(s).fetchall()
def lit(p):return "'"+pathlib.Path(p).as_posix().replace("'","''")+"'"
def rd(p):return f"read_parquet({lit(p)})"
def csvout(name,sql):
    c.execute(f"copy ({sql}) to {lit(base/(name+'.csv'))} (header,format csv)")
def ts(n):return int(datetime(2026,8,n,tzinfo=timezone.utc).timestamp())
info=json.loads((base/"raw_checks.json").read_text())
cover=int(info["cover_end"])
print("coverage",datetime.fromtimestamp(cover,timezone.utc).isoformat(),flush=True)
q(f"""create or replace temp table gr as select g.mint,min(g.graduated_ts) event
from {rd(proc/'graduates.parquet')} g inner join tokens t on g.mint=t.mint
where g.graduated_ts<={cover} group by 1""")
print("graduate source duplicate/null mint within token scope and coverage",q(f"""select count(*)-count(g.mint),
count(g.mint)-count(distinct g.mint) from {rd(proc/'graduates.parquet')} g inner join tokens t on g.mint=t.mint where g.graduated_ts<={cover}"""),flush=True)
q(f"""create or replace temp table gap_overlaps as
with g as (select kind,gap_start::bigint a,gap_end::bigint b,dur_s
from read_csv_auto({lit(case/'data_gaps.csv')})),
windows as (select * from (values ('g1','trade',0,3600,300,60),('g2','trade',3600,86400,300,60),
('g3','create',-432000,0,600,3600)) w(id,kind,lo,hi,minimum,unit))
select t.mint,w.id,sum(least(t.created_ts+w.hi,g.b)-greatest(t.created_ts+w.lo,g.a))/max(w.unit) overlap_duration
from tokens t cross join windows w join g on w.kind=g.kind and g.dur_s>=w.minimum
and g.a<t.created_ts+w.hi and g.b>t.created_ts+w.lo group by t.mint,w.id""")
q("""create or replace temp table gp as pivot gap_overlaps on id using first(overlap_duration) group by mint""")
q(f"""create or replace table checkrows as
with a as (select t.*,gr.event,
coalesce(m.n,0) an,coalesce(m.w,0) aw,coalesce(m.n1,0) an1,coalesce(m.late,0) al,coalesce(m.wallets,0) alw,
coalesce(m.max_sol,0) amax,m.peak apeak,m.last_sol alast,m.last_ts alast_ts,
coalesce(m.max_late_wallet,0) topwallet,m.late_peak,coalesce(gp.g1,0) ag1,coalesce(gp.g2,0) ag2,coalesce(gp.g3,0) ag3
from tokens t left join gr on t.mint=gr.mint left join trades_metrics m on t.mint=m.mint
left join gp on t.mint=gp.mint),
b as (select *,coalesce(event-created_ts<=86400,false) ag24,
coalesce(event-created_ts<=5,false) fast,
coalesce(an1>0 and apeak>0 and alast<=0.01*apeak,false) adrain,
c_vsol<>30000000000 quote_ex,created_ts+86400>{cover} short,
ag1>0 early_gap,ag2>=60 late_gap from a)
select *,
        (ag24 or (not adrain and al>=5 and alw>=3 and amax>=0.1))::int computed_label,
        (quote_ex or fast or short or early_gap or late_gap) computed_exclude,
        case when adrain then created_ts+3600 end computed_drain_ts,
        case when adrain then alast_ts end computed_rug_ts,
        case when ag24 then event when adrain then created_ts+3600 else created_ts+86400 end computed_outcome_ts
from b""")
pairs={"graduated_ts":"event","grad_24h":"ag24","grad_5s":"fast","n_trades_24h":"an","n_wallets_24h":"aw",
       "n_trades_1h":"an1","n_late_trades":"al","n_late_wallets":"alw","peak_1h":"apeak","last_1h":"alast",
       "last_1h_ts":"alast_ts","max_real_sol_24h":"amax","gap1h_min":"ag1","gaplate_min":"ag2","histgap_h":"ag3",
       "drained_1h":"adrain","exclude":"computed_exclude","label":"computed_label","rug_ts":"computed_rug_ts",
       "drain_ts":"computed_drain_ts","outcome_ts":"computed_outcome_ts"}
checks=" UNION ALL ".join(f"select '{a}' field,count(*) filter(where {a} is distinct from {b}) mismatches from checkrows" for a,b in pairs.items())
csvout("rule_parity",checks)
print("nonzero rule discrepancies",q(f"select * from ({checks}) where mismatches<>0"),flush=True)
scope="split in ('train','val','test')"
csvout("cohorts","""select split,is_mayhem_mode,label,count(*) n,
count(*) filter(where not exclude) kept,count(*) filter(where exclude) excluded,
count(*) filter(where an=0) no_trade,count(*) filter(where an=0 and not exclude) kept_no_trade,
count(*) filter(where event<created_ts) graduation_before_create,
count(*) filter(where creator is null or created_ts is null or label is null or exclude is null) null_required
from checkrows group by all order by 1,2,3""")
csvout("exclusion_overlap","""select split,quote_ex,fast,short,early_gap,late_gap,count(*) n,
count(*) filter(where is_mayhem_mode) mayhem,count(*) filter(where an=0) no_trade
from checkrows group by all order by 1,2,3,4,5,6""")
print("main N by class",q(f"select label,count(*) from checkrows where not exclude and {scope} group by 1 order by 1"),flush=True)
for key,alias in [("creator","cr"),("lower(trim(token_name))","nm")]:
    q(f"""create temp table {alias} as with stream as (
         select mint,{key} k,created_ts ts,0 gg,0 dd,0 ss from checkrows
         union all select null,{key},event,1,0,0 from checkrows where not computed_exclude and not fast and event is not null
         union all select null,{key},computed_drain_ts,0,1,0 from checkrows where not computed_exclude and computed_drain_ts is not null
         union all select null,{key},computed_outcome_ts,0,0,1 from checkrows where not computed_exclude and computed_label=1)
         select mint,coalesce(sum(gg) over h,0) g,coalesce(sum(dd) over h,0) d,coalesce(sum(ss) over h,0) s
         from stream window h as (partition by k order by ts range between 432000 preceding and 1 preceding) qualify mint is not null""")
for sec in [0,30,60,300]:
    f=case/f"result/features_{sec}s.parquet"
    print("feature rows/distinct/null",sec,q(f"select count(*),count(distinct mint),count(*)-count(mint) from {rd(f)}"),flush=True)
    tests=[f'count(*) filter(where a.{name} is distinct from b.{name}) "{name}"' for name in ("label","exclude","created_ts","outcome_ts")]
    for alias in ["cr","nm"]:
        for label,col in [("grad","g"),("drain","d"),("surv","s")]:
            tests.append(f"count(*) filter(where a.{alias}_prev_{label} is distinct from {alias}.{col}) {alias}_{label}")
    tests.append(f"""count(*) filter(where a.open_t is distinct from
        ((b.event is null or b.event>b.created_ts+{sec}) and (a.real_sol_max=0 or a.real_sol_now>0.01*a.real_sol_max))::int) open_mismatch""")
    tests.append("count(*) filter(where a.mint is null or b.mint is null) missing")
    csvout(f"features_check_{sec}",f"""select {','.join(tests)} from {rd(f)} a full join checkrows b on a.mint=b.mint
       left join cr on b.mint=cr.mint left join nm on b.mint=nm.mint""")
    csvout(f"open_{sec}",f"""select b.split,b.is_mayhem_mode,b.label,count(*) n,
       count(*) filter(where not b.exclude and a.open_t=1) open_kept
       from {rd(f)} a join checkrows b on a.mint=b.mint group by all order by 1,2,3""")
q("""create or replace temp view flags as select *,
computed_label=0 and al>=10 and alw>=5 strong_late_negative,
computed_label=0 and adrain and coalesce(late_peak>=0.1 and late_peak>0.10*apeak,false) recovered_negative,
computed_label=1 and alw<3 sparse_positive,
ag24 and (amax<0.1 or coalesce(creator_buy_share_pre_grad>=0.5,false) or (adrain and event>computed_drain_ts)) unusual_graduate,
al>=5 and topwallet*5>=4*al concentrated,
((amax between 0.08 and 0.12) or (al between 4 and 6) or (alw between 2 and 4)
 or coalesce((alast/nullif(apeak,0)) between 0.008 and 0.012,false) or (ag2 between 50 and 70)) near_threshold
from checkrows""")
cols="strong_late_negative recovered_negative sparse_positive unusual_graduate concentrated near_threshold".split()
cond="not exclude and "+scope
counts=",".join(f"count(*) filter(where {x}) {x},avg({x}::int) {x}_rate" for x in cols)
union=" or ".join(cols)
for key,group in [("total","label"),("split_day_mayhem","split,to_timestamp(created_ts)::date utc_day,is_mayhem_mode,label")]:
    csvout("anomalies_"+key,f"""select {group},count(*) n,{counts},
    count(*) filter(where {union}) any_flag,avg(({union})::int) any_flag_rate
    from flags where {cond} group by all order by all""")
grid={"floor":[0,.05,.1,.2,.5],"late":[3,5,10],"wallets":[2,3,5],"drain":[.005,.01,.02,.05],"gap":[30,60,120]}
defaults=dict(floor=.1,late=5,wallets=3,drain=.01,gap=60)
sql=[]
for name,levels in grid.items():
    for level in levels:
        x=defaults|{name:level}
        expr=f"""(ag24 or (not coalesce(an1>0 and apeak>0 and alast<={x['drain']}*apeak,false)
                and al>={x['late']} and alw>={x['wallets']} and ({x['floor']}=0 or amax>={x['floor']})))::int"""
        sql.append(f"""select '{name}' parameter,{level} as level,*
        from (select label old,exclude old_ex, ({expr}) lab,(quote_ex or fast or short or early_gap or ag2>={x['gap']}) exc,split
        from checkrows where {scope})""")
table=" union all ".join(sql)
csvout("sensitivity",f"""select parameter,level,coalesce(split,'ALL') split,
count(*) filter(where not old_ex) baseline_n,count(*) filter(where not exc) variant_n,
count(*) filter(where not old_ex and not exc) intersection_n,
count(*) filter(where not old_ex and exc) exits,count(*) filter(where old_ex and not exc) entrants,
count(*) filter(where not old_ex and not exc and old=0) intersection_old0,
count(*) filter(where not old_ex and not exc and old=1) intersection_old1,
count(*) filter(where not old_ex and not exc and old=0 and lab=1) up,
count(*) filter(where not old_ex and not exc and old=1 and lab=0) down,
avg((lab<>old)::int) filter(where not old_ex and not exc and old=0) old0_flip_rate,
avg((lab<>old)::int) filter(where not old_ex and not exc and old=1) old1_flip_rate,
avg(old) filter(where not old_ex) baseline_positive_rate,avg(lab) filter(where not exc) variant_positive_rate,
avg(old) filter(where not old_ex and not exc) intersection_old_positive,
avg(lab) filter(where not old_ex and not exc) intersection_new_positive
from ({table}) group by grouping sets ((parameter,level),(parameter,level,split)) order by 1,2,3""")
print("aggregate audit complete",flush=True)
