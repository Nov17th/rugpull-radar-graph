import csv,hashlib,json
from decimal import Decimal
from pathlib import Path

root=Path(__file__).resolve().parent.parent
manifest=json.loads((root/"AUDIT_MANIFEST.json").read_text(encoding="utf-8-sig"))
for path,expected in manifest["distributed_tables_sha256"].items():
    assert hashlib.sha256((root/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==expected,path
def read(name):
    with (root/"tables"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def sumkey(rows,key):
    return sum(int(r[key]) for r in rows)
parity=read("rule_parity")
assert len(parity)==21 and sumkey(parity,"mismatches")==0
pop=read("cohorts")
assert sumkey(pop,"n")==710921
eligible=[r for r in pop if r["split"] in {"train","val","test"}]
N=sumkey(eligible,"kept")
positives=sumkey([r for r in eligible if r["label"]=="1"],"kept")
assert (N,positives)==(446005,18159)
for s in (0,30,60,300):
    assert all(int(x)==0 for x in read(f"features_check_{s}")[0].values())
rows=[r for r in read("sensitivity") if r["split"]=="ALL"]
def case(name,value):
    return next(r for r in rows if r["parameter"]==name and Decimal(r["level"])==Decimal(value))
for name,value in {"floor":".1","late":"5","wallets":"3","drain":".01","gap":"60"}.items():
    assert all(int(case(name,value)[k])==0 for k in ["up","down","exits","entrants"])
assert max(int(r["up"])+int(r["down"]) for r in rows)==3265
assert int(case("drain",".05")["down"])==3265
assert int(case("late","10")["down"])==2786
g=case("gap","30")
assert tuple(int(g[k]) for k in ("exits","up","down"))==(39231,0,0)
q=read("old_quote_summary")
assert [tuple(int(x[k]) for k in ("before_exclude","after_exclude")) for x in q]==[(368,363),(268,264)]
for a,b,places,expected in [(3265,N,3,"0.732"),(3265,positives,2,"17.98"),(2786,positives,2,"15.34")]:
    assert f"{Decimal(a)*100/Decimal(b):.{places}f}"==expected
assert sumkey(read("anomalies_total"),"any_flag")==51834
print("PASS: 21 fields, 710921 mints, principal cohort 446005/18159, 3265/2786/39231, prior 363/264")
