"""Décompose le décodage entre deux retours de logits consécutifs (Qwen4)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import statistics

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("base",type=Path)
args=parser.parse_args()
db=sqlite3.connect(args.base)
def union(rows):
    merged=[]
    for a,b in sorted(rows):
        if merged and a<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:
            merged.append((a,b))
    return merged
def duration(rows):
    return sum(b-a for a,b in union(rows))
bounds=[r[0] for r in db.execute("select end from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=2 and bytes=993280 order by end")]
capture=json.loads((args.base.parent/"capture.json").read_text())
assert len(bounds)==capture["timings"]["predicted_n"]
lo,hi=bounds[0],bounds[-1]
n=len(bounds)-1
factor=1e6*n
def events(kind,expr,extra=""):
    return list(db.execute(f"select max(start,?),min(end,?),{expr} from CUPTI_ACTIVITY_KIND_{kind} {extra} where start<? and end>?",(lo,hi,hi,lo)))
kern=events("KERNEL","s.value","join StringIds s on s.id=shortName")
copy=events("MEMCPY","copyKind,bytes")
clear=events("MEMSET","0")
api=events("RUNTIME","s.value","join StringIds s on s.id=nameId")
krows=[x[:2] for x in kern]
crows=[x[:2] for x in copy+clear]
both=union(krows+crows)
kt=duration(krows)/factor
busy=duration(both)/factor
step=(hi-lo)/factor
def totals(rows):
    c=Counter()
    for a,b,key,*_ in rows:c[key]+=(b-a)/factor
    return dict(c.most_common(12))
idle=[(a[1],b[0]) for a,b in zip(both,both[1:]) if b[0]>a[1]]
gaps=Counter()
for a,b in idle:
    gaps["<0.1ms" if b-a<100000 else ("0.1-1ms" if b-a<1000000 else ">=1ms")]+=(b-a)/factor
def overlap(x,y):
    i=j=total=0
    while i<len(x) and j<len(y):
        a,b=x[i];c,d=y[j]
        total+=max(0,min(b,d)-max(a,c))
        if b<=d:i+=1
        else:j+=1
    return total
sync=union([(a,b) for a,b,key in api if "Synchronize" in key])
s={"steps":n,"step_ms":step,"median_step_ms":statistics.median((b-a)/1e6 for a,b in zip(bounds,bounds[1:])),
   "gpu_kernels_ms":kt,"gpu_copy_memset_only_ms":busy-kt,"gpu_no_recorded_activity_ms":step-busy,
   "kernels_per_step":len(kern)/n,"copies_per_step":len(copy)/n,"idle_by_gap_ms":gaps,
   "cuda_sync_wall_ms":duration(sync)/factor,"cuda_sync_during_gpu_activity_ms":overlap(sync,both)/factor,
   "kernel_summed_ms":totals(kern),"api_summed_ms":totals(api),"copy_summed_ms_by_kind":totals(copy)}
print(json.dumps(s,indent=2))
(args.base.parent/"decomposition.json").write_text(json.dumps(s,indent=2))
