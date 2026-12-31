"""Paired evidence for hidden LeWM control. Decisions concern original videos, not rows."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_control as run


def sign_test(delta: np.ndarray) -> float:
    """Exact two-sided source sign flip conditional on this set of fitted models."""
    check(delta.ndim==2 and delta.dtype.kind=="i" and np.isin(delta,[-1,0,1]).all(), "Invalid paired deltas")
    totals=delta.sum(0)
    target=abs(int(totals.sum()))
    ways=Counter({0:1})
    for size in totals[totals!=0].tolist():
        table=Counter()
        for j,count in ways.items():
            table[j+size]+=count
            table[j-size]+=count
        ways=table
    check(sum(ways.values())==2**int(np.count_nonzero(totals)), "Missing signs")
    return sum(c for k,c in ways.items() if abs(k)>=target)/sum(ways.values())


def holm(values: dict) -> dict:
    ans,cap={},0.
    for j,name in enumerate(sorted(values,key=values.get)):
        cap=min(1.,max(cap,(len(values)-j)*values[name]))
        ans[name]=cap
    return ans


def score(hits: dict, changed: dict, primary: tuple, mechanisms: tuple) -> dict:
    n=hits["ring"].shape[1]
    draws=np.random.default_rng(291927).integers(0,n,size=(10000,n))
    comparisons={}
    for name in primary+mechanisms:
        diff=hits["ring"]-hits[name]
        if name=="online":
            diff=-diff
        motor=changed[name]
        check(motor.shape==diff.shape and np.logical_or(motor,diff==0).all(), "Unexplained success")
        means=diff.mean(0)
        interval=np.quantile(means[draws].mean(1),[.025,.975])
        comparisons[name]=dict(contrast=("online-ring" if name=="online" else "ring-"+name),
               net=int(diff.sum()),saved=int((diff>0).sum()),lost=int((diff<0).sum()),
               weights=diff.sum(1).tolist(),rate=float(diff.mean()),ci=interval.tolist(),p=sign_test(diff),
               clusters=int(np.count_nonzero(diff.sum(0))),changed=int(motor.sum()))
    for family in (primary,mechanisms,primary+mechanisms):
        values=holm({k:comparisons[k]["p"] for k in family})
        for k,v in values.items():
            comparisons[k]["all_holm" if len(family)==len(comparisons) else "holm"]=v
    return comparisons


def main() -> None:
    args=run.options(aggregate=True)
    gpu=run.data.setup()
    cfg=run.design(args.pilot,gpu)
    folder,cache=run.folders(args.pilot)
    check(read(folder/"design.json")==cfg,"Changed control specification")
    weights=sorted(int(s) for s in cfg["models"])
    trials=[signed(folder/f"audit-{s}.json") for s in weights]
    sources=trials[0]["sources"]
    n=cfg["n"]
    check(len(sources)==n and len(set(e for e,t in sources))==n
          and all(row["sources"]==sources and row["seed"]==s and
                  row["design"]==sha(folder/"design.json") and set(row["rows"])==set(run.NAMES)
                  for row,s in zip(trials,weights,strict=True)),"Missing control sources")
    if n==200:
        check(digest(np.array(sources,np.int64))==cfg["partition"]["cases"]["dev"],"Unpaired sources")
    scores,hits,changed={},{},{}
    for name in run.NAMES:
        for row,s in zip(trials,weights,strict=True):
            check(len(row["rows"][name])==n and [v["slot"] for v in row["rows"][name]]==list(range(n))
                  and row["plans"][name]==sha(folder/"plans"/f"s{s}-{name}.json")
                  and run.complete(folder,cache,name,s,True),"Changed control evidence")
        y=np.array([[v["success"] for v in r["rows"][name]] for r in trials],np.int64)
        steps=np.array([[v["stop"] for v in r["rows"][name]] for r in trials])
        check(np.isin(y,(0,1)).all() and ((steps>0)&(steps<=50)&((steps==50)|(y>0))).all(),
              "Wrong physical termination")
        hits[name]=y
        changed[name]=np.array([[v["first"]>0 for v in r["effects"][name]] for r in trials])
        scores[name]=dict(success=int(y.sum()),total=int(y.size),first=int(np.sum((steps<=25)&(y>0))),
                          weights=y.sum(1).tolist(),steps=int(steps.sum()),replans=int((steps>25).sum()))
    contrasts=score(hits,changed,run.PRIMARY,run.MECHANISMS)
    advance=bool(not args.pilot and n==200 and len(weights)==3 and
                 all(contrasts[k]["holm"]<.05 and min(contrasts[k]["weights"])>0 for k in run.PRIMARY))
    result=dict(design=sha(folder/"design.json"),origins=sources,results=scores,
                contrasts=contrasts,qualified=advance,
                receipts={str(w):sha(folder/f"audit-{w}.json") for w in weights})
    run.fit.seal(folder/"effects.json",result,args.verify)
    print("Audited erased-control comparisons",len(weights),len(sources),flush=True)


if __name__=="__main__":
    main()
