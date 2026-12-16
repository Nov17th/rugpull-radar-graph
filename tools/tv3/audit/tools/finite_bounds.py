"""Exact one-sided finite-population bounds and blind review reconciliation."""
import argparse,csv,json
from pathlib import Path
from fractions import Fraction
from math import comb
from scipy.stats import hypergeom

def upper_count(N,n,k,alpha=0.025):
    if not 0<n<=N or not 0<=k<=n or not 0<alpha<1:
        raise ValueError("invalid finite-population count")
    lo,hi=k,N-n+k
    while lo<hi:
        mid=(lo+hi+1)//2
        cdf=hypergeom.cdf(k,N,mid,n)
        if abs(cdf-alpha)<1e-12:
            # Resolve equality without floating point rounding at the decision threshold.
            numerator=sum(comb(mid,x)*comb(N-mid,n-x)
                          for x in range(max(0,n-(N-mid)),min(k,n,mid)+1))
            acceptable=Fraction(numerator,comb(N,n))>=Fraction(str(alpha))
        else:
            acceptable=cdf>=alpha
        if acceptable:
            lo=mid
        else:
            hi=mid-1
    return lo

def summarize(data):
    if set(data)!={0,1}: raise ValueError("need strata 0 and 1")
    marks={}
    Nsum=sum(x[0] for x in data.values())
    for h,(N,n,e,u) in data.items():
        if min(e,u)<0 or e+u>n: raise ValueError("invalid error counts")
        K=upper_count(N,n,e+u)
        marks[h]=dict(N=N,n=n,e=e,u=u,K=K,lower_sample=e/n,upper_sample=(e+u)/n,upper_population=K/N)
    lo=sum(r["N"]*r["lower_sample"] for r in marks.values())/Nsum
    hi=sum(r["N"]*r["upper_sample"] for r in marks.values())/Nsum
    u=sum(r["K"] for r in marks.values())/Nsum
    return dict(strata=marks,weighted_sample_interval=[lo,hi],upper_95_simultaneous=u,under_5_percent=u<.05)

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def review(path,expected):
    rows=read(path)
    out={r["case_id"]:r for r in rows}
    if len(out)!=len(rows) or set(out)!=expected: raise ValueError(f"bad case IDs: {path.name}")
    for r in out.values():
        val=r["verdict"].strip().lower()
        if val not in {"","alive","dead","unclear"}: raise ValueError(f"bad verdict: {path.name}")
        if val and not r["reason"].strip(): raise ValueError("record a reason")
        if val in {"alive","dead"} and not r["evidence_ref"].strip(): raise ValueError("record independent evidence")
        r["verdict"]=val
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--review-dir",type=Path,required=True)
    p.add_argument("--reference-validated",action="store_true",help="confirm the frozen independent rubric and source were validated")
    a=p.parse_args()
    base=a.review_dir
    if not a.reference_validated: p.error("No estimate without an independently validated reference protocol")
    sample=read(base/"private-sample/sample_key.csv")
    expected={r["case_id"] for r in sample}
    if len(expected)!=len(sample): raise ValueError("duplicate sample ID")
    import hashlib
    frozen=json.loads((base/"sampling_manifest.json").read_text())
    if hashlib.sha256((base/"private-sample/sample_key.csv").read_bytes()).hexdigest()!=frozen["key_sha256"]:
        raise ValueError("sample differs from frozen key")
    r1=review(base/"reviewer_1.csv",expected)
    r2=review(base/"reviewer_2.csv",expected)
    arb=review(base/"adjudication.csv",expected)
    both=sum(bool(r1[k]["verdict"] and r2[k]["verdict"]) for k in expected)
    agree=sum(bool(r1[k]["verdict"]) and r1[k]["verdict"]==r2[k]["verdict"] for k in expected)
    if not both: p.error("No paired independent adjudication activity")
    counts={int(h):[z["N"],z["n"],0,0] for h,z in frozen["strata"].items()}
    for r in sample:
        k=r["case_id"]; h=int(r["original_label"])
        x,y=r1[k]["verdict"],r2[k]["verdict"]
        v=x if x and x==y else (arb[k]["verdict"] if x and y else "")
        if v not in {"alive","dead"}: counts[h][3]+=1
        elif (v=="alive")!=bool(h): counts[h][2]+=1
    result=summarize(counts)
    result.update(paired_reviews=both,reviewer_agreement=agree/both,disagreements=both-agree)
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
