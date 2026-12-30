"""Independent 2×2 memory by JEPA-motion audit for actor-controlled native PushT branches."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_contact_live as prior
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from analysis.mqr_jepa_predictor_confirmation import holm
from analysis.mqr_jepa_predictor_source_signs import flips
from experiments import mqr_jepa_contact_factors as run

linear,patch = prior.linear,prior.patch
live,base,fit,sha = run.live,run.base,run.fit,run.sha
obj = linear.obj


class Independent(linear.Operation):
    """Recompose each pose in NumPy, independently zeroing the difference or the hidden state."""

    def estimate(self, key: str, geometry: np.ndarray) -> np.ndarray:
        architecture,cell = key.rsplit("_",1)
        check(key in run.SPECS and cell in ("K","N","R","X"),"Wrong counterfactual")
        module = linear.moving if architecture.startswith("local_") else obj
        delta = self.dz if cell in ("K","R") else np.zeros_like(self.dz)
        method = "keep" if cell in ("K","N") else "reset"
        return module.forward(self.nets[architecture],architecture,geometry,delta,method)[0][:,-1]

    def linear(self, commands: np.ndarray, keys: list) -> dict:
        g = obj.inputs(self.current,self.prior[:,-1],commands,*self.coeff)
        return {k:np.where(self.valid[:,None],self.estimate(k,g),0.) for k in keys}


def verify(op: Independent, values: dict, limit: float) -> dict:
    check(set(values)==set(run.SPECS),"Missing contact intervention")
    prediction,numerical = op.numerical(list(values),limit)
    errors = {}
    for k,v in values.items():
        check(np.array_equal(v["valid"],op.valid) and v["valid"].dtype==np.bool_,"Changed validity")
        actual = obj.inputs(op.current,op.prior[:,-1],v["issued"],*op.coeff)
        report = dict(pose=linear.ref.close(v["pose"],prediction[k]),
                      target=linear.ref.close(v["desired"],np.where(op.valid[:,None],op.desired,0.)),
                      arrival=linear.ref.close(v["forecast"],op.estimate(k,actual)),
                      derivative=linear.physics.close(v["derivative"],numerical[k],1.e-5,"derivative"),
                      **linear.adjustment(v,op.u,op.a,limit))
        for field,gap in report.items():
            errors[field] = max(gap,errors.get(field,0.))
    return errors


def rows(results: dict, starts: list, weight: int) -> list:
    check(set(results)==set(run.ARMS) and weight in TRAIN,"Wrong arms or model")
    lines = [dict(source=e,start=t,weight=weight,arms={}) for e,t in starts]
    for key,arm in results.items():
        refs = ("direct","late") if key in ("direct","late") else (
            "direct","late",*(key.rsplit("_",1)[0]+"_"+j for j in run.CELLS))
        when = {k:prior.REPLAY.difference(arm,results[k])[0] for k in refs}
        for i,item in enumerate(lines):
            stop = int(arm["stops"][i])
            item["arms"][key] = dict(success=int(arm["success"][i]),stop=stop,
                issued=digest(arm["sent"][i,:stop]),first={k:int(v[i]) for k,v in when.items()})
    return lines


def audit_cell(c, archive, pool, key: str, folder: Path, data: dict, meta: dict, coeff: dict, nets: dict) -> tuple:
    row = base.physical.baseline(key,meta)
    rgb,goal,private,history = prior.REPLAY.reconstruct(archive,data["origins"])
    scale,limit = base.checked_input(row,c.scale,history)
    check(data["origins"]==row["starts"] and np.array_equal(scale,data["scale"]) and limit==data["limit"],
          "Different starts or normalization")
    first = fit.retrieve(folder/"initial.npz",data["initial"])
    u,vision = patch.vision.verify(c.model,c.processor,c.scale,rgb,goal,history,data["call"],first,
                                  c.sensor.readers,live.old.STAGES)
    check(np.array_equal(u,first["nominal"]),"Changed Direct proposal")
    budget,_ = patch.validate_plan(first,"late",history,u,first["adjusted"],coeff,{},limit)
    submitted = {k:fit.retrieve(folder/("proposal_"+k+".npz"),v) for k,v in data["proposals"].items()}
    op = Independent(first,history,coeff["boundary"],nets,{})
    errors = verify(op,submitted,limit)
    bins = {}
    for k in run.ARMS:
        plan = u if k in ("direct","late") else submitted[k]["issued"]
        check(plan.dtype==np.float32 and plan.shape==u.shape,"Invalid issued plan")
        bins.setdefault(digest(plan),[]).append(k)
    check({v[0]:v for v in bins.values()}=={k:v["members"] for k,v in data["groups"].items()},
          "Branches did not share identical full prefixes")
    results = {}
    common = None
    for name in data["groups"]:
        sent = u if name=="direct" else submitted[name]["issued"]
        start,_,_,diff,mask = prior.group(c,pool,folder,data,first,private,goal,meta["draw"],name,
                                         sent,coeff,results)
        if common is None:
            common = start
        check(np.array_equal(start,common),"Mismatched native reset")
        budget,vision = max(budget,diff),max(vision,mask)
    errors.update(vision=vision,budget=budget)
    return rows(results,row["starts"],c.w),errors


def effect(delta: np.ndarray) -> dict:
    """Keep the three observations on a source together in both statistical summaries."""
    check(delta.ndim==2 and delta.shape[0]==3 and np.issubdtype(delta.dtype,np.integer),
          "Matched integer effects required")
    return dict(net=int(delta.sum()),by_weight=delta.sum(1).tolist(),contrast=patch.contrast(delta),
                signs=flips(delta.sum(0).tolist()))


def factorial(grid: dict) -> dict:
    check(set(grid)==set(run.CELLS) and len({v.shape for v in grid.values()})==1 and
          all(np.isin(v,(0,1)).all() for v in grid.values()),"Incomplete factors")
    k,r,n,x = [grid[t].astype(int) for t in ("K","R","N","X")]
    patterns = np.stack([np.bincount(row,minlength=16) for row in 8*k+4*r+2*n+x])
    return dict(joint=effect(k-x),interaction=effect(k-r-n+x),
                patterns={f"{i:04b}":values.tolist() for i,values in enumerate(patterns.T)})

def summarize(records: list) -> dict:
    groups = [[r for r in records if r["weight"]==w] for w in TRAIN]
    origins = [[(r["source"],r["start"]) for r in g] for g in groups]
    check(len(records)==1800 and all(o==origins[0] and len(set(e for e,t in o))==600 for o in origins),
          "Unpaired origins")
    def stack(name, fn):
        return np.asarray([[fn(r["arms"][name]) for r in g] for g in groups],int)
    y = {k:stack(k,lambda a:a["success"]) for k in run.ARMS}
    counts = {}
    for k,v in y.items():
        stop = stack(k,lambda a:a["stop"])
        counts[k] = dict(success=int(v.sum()),weights=v.sum(1).tolist(),sent=int(stop.sum()),
                         early=int(((stop<=25)&(v==1)).sum()))
    def compare(i,j):
        when = stack(i,lambda a:a["first"][j])
        delta = y[i]-y[j]
        check(((when!=0)|(delta==0)).all(),"Outcome changed with identical actions")
        return dict(saved=int((delta==1).sum()),lost=int((delta==-1).sum()),
                    first=np.bincount(when.ravel(),minlength=51).tolist(),
                    changed=int(np.count_nonzero(when)),**effect(delta))
    comparisons = {"late_direct":compare("late","direct")}
    for name in run.MODELS:
        key = {j:name+"_"+j for j in run.CELLS}
        group = factorial({c:y[k] for c,k in key.items()})
        early = {c:y[k]*(stack(k,lambda a:a["stop"])<=25) for c,k in key.items()}
        group["early_patterns"] = factorial(early)["patterns"]
        if name.endswith("ring"):
            other = name.removesuffix("ring")+"gru"
            group["versus_gru"] = {j:effect(y[k]-y[other+"_"+j]) for j,k in key.items()}
        group["paired"] = {i+j:compare(key[i],key[j]) for i,j in ("KX","KR","KN","RX","NX")}
        group["late"] = {i:compare(k,"late") for i,k in key.items()}
        comparisons[name] = group
    return dict(counts=counts,comparisons=comparisons)


def audit(args) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    cache,out = run.locations(args.pilot)
    gpu = base.e1.bind_gpu()
    book = read(out/"receipts.json")
    config = run.design(gpu)
    check(book["design"]==sha(out/"design.json") and config==read(out/"design.json"),
          "Different grid or experiment code")
    table = live.old.observer.frames.groups()
    signatures = read(live.OUT/"receipts.json")["cells"]
    coeff = base.motion.inputs()["coefficients"]
    records = {k:[] for k in live.common.PANELS}
    checks = {}
    with h5py.File(run.clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        for c in live.batches(gpu,args.pilot,audit=True):
            nets = linear.models(c.w,gpu)
            for key in c.keys:
                path = out/"cells"/(key+".json")
                check(sha(path)==book["cells"][key] and key not in checks,"Invalid cell")
                data = read(path)
                run.match(key,data,signatures)
                lines,checks[key] = audit_cell(c,archive,pool,key,cache/key,data,table[key],coeff,nets)
                records[c.panel].extend(lines)
                print("Rebuilt contact factors",key,flush=True)
    check(set(checks)==set(book["cells"]) and len(checks)==(2 if args.pilot else 36)
          and run.design(gpu)==config and book==read(out/"receipts.json"),"Partial collection")
    if not args.pilot:
        scores = {k:summarize(v) for k,v in records.items()}
        p = {k+"_"+field:g["comparisons"]["local_ring"][field]["signs"]["p"]
             for k,g in scores.items() for field in ("joint","interaction")}
        run.clips.save(out/"outcomes.json",dict(receipts=sha(out/"receipts.json"),records=records,
                       summary=scores,holm=holm(p),checks=checks),args.verify)
    print("Verified contact factors independently",len(checks),flush=True)


if __name__=="__main__":
    audit(run.options())
