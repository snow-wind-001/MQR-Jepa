"""Independently replay native RGB commands with the same learned model and a numerical memory check."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_motion_control as motion
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from analysis.mqr_jepa_predictor_source_signs import flips
from analysis.mqr_jepa_rgb_content import MAIN
from experiments import mqr_jepa_rgb_control as run

fit,sha,replay = run.fit,run.sha,motion.replay
PRIMARY,BASE = run.PRIMARY,run.BASE


def temporal(traces: dict, reports: dict) -> None:
    """Interventions cannot affect actions issued before the modified memory becomes visible."""
    run.same_inputs(reports)
    check(set(traces)==set(reports),"Missing physical trajectory")
    for name,spec in run.SPECS.items():
        if name==spec.trained:
            continue
        a,b = traces[name],traces[spec.trained]
        n = dict(reset=2,swap=3,current=1,off=1)[spec.intervention]
        check(np.array_equal(a["first"][:,:n],b["first"][:,:n]) and
              np.array_equal(a["prefix"][:2+5*n],b["prefix"][:2+5*n]),"Premature intervention")
        sa,sb = [reports[k]["receipt"]["calls"] for k in (name,spec.trained)]
        if len(sa)==len(sb)==2 and np.array_equal(a["slots"],b["slots"]) and sa[1]["inputs"]==sb[1]["inputs"]:
            check(np.array_equal(a["second"][:,:n],b["second"][:,:n]),"Changed identical replan prefix")


def rows(w: int, draw: int, starts: list, traces: dict, errors: dict) -> list:
    check(set(traces)==set(run.SPECS)==set(errors) and w in TRAIN,"Missing actions")
    result = [dict(source=e,start=t,weight=w,draw=draw,slot=i,arms={}) for i,(e,t) in enumerate(starts)]
    for name,v in traces.items():
        first,peak,rms = replay.difference(v,traces[PRIMARY])
        changed,dist,_ = replay.difference(v,traces[BASE])
        for i,item in enumerate(result):
            n = int(v["stops"][i])
            item["arms"][name] = dict(success=int(v["success"][i]),stop=n,issued=digest(v["sent"][i,:n]),
                first=int(first[i]),peak=float(peak[i]),rms=float(rms[i]),first_to_base=int(changed[i]),
                peak_to_base=float(dist[i]),final_error=errors[name][i].tolist())
    return result


def compare(delta: np.ndarray, first: np.ndarray, magnitude: np.ndarray) -> dict:
    check(delta.ndim==2 and delta.shape[0]==3 and np.isin(delta,(-1,0,1)).all()
          and delta.shape==first.shape==magnitude.shape,"Mismatched executions")
    bins = motion.flips_by_action(delta,first,magnitude)
    return dict(net=int(delta.sum()),saved=int((delta==1).sum()),lost=int((delta==-1).sum()),
                weights=delta.sum(1).tolist(),first=np.bincount(first.ravel(),minlength=51).tolist(),
                changed=int((first>0).sum()),substantial=int((magnitude>1.e-4).sum()),sensitivity=bins,
                median_peak=float(np.median(magnitude)),paired=replay.contrast(delta),
                signs=flips(delta.sum(0).astype(int).tolist()))


def budget(name: str, n: int, replans: int) -> dict:
    spec = run.SPECS[name]
    kind = fit.RECIPES[spec.trained]
    key = kind if spec.intervention=="keep" else "ring_"+spec.intervention
    return motion.budget(key,n,replans)


def score(records: list) -> dict:
    ordered = sorted(records,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    coords = [(r["draw"],r["slot"],r["source"],r["start"]) for r in ordered]
    check(len(records)==1800 and coords==coords[:600]*3 and len(set(v[2] for v in coords))==600
          and [r["weight"] for r in ordered]==[w for w in TRAIN for _ in range(600)]
          and all(set(r["arms"])==set(run.SPECS) for r in ordered),"Mismatched RGB sources")
    def field(name,key):
        return np.array([r["arms"][name][key] for r in ordered]).reshape(3,-1)
    y = {k:field(k,"success") for k in run.SPECS}
    stats,versus,base = {},{},{}
    for k,v in y.items():
        stops = field(k,"stop")
        n = int((stops>25).sum())
        stats[k] = dict(success=int(v.sum()),weights=v.sum(1).tolist(),early=int(((stops<=25)&(v==1)).sum()),
                        replan=n,steps=int(stops.sum()),cost=budget(k,len(ordered),n),
                        final_error=np.mean([r["arms"][k]["final_error"] for r in ordered],axis=0).tolist())
        for ref,f,p in [(PRIMARY,"first","peak"),(BASE,"first_to_base","peak_to_base")]:
            first = field(k,f)
            check(np.array_equal(first>0,field(k,"issued")!=field(ref,"issued")),"Missing actual change")
            if ref==PRIMARY:
                versus[k] = compare(y[ref]-v,first,field(k,p))
            else:
                base[k] = compare(v-y[ref],first,field(k,p))
    diff = y[PRIMARY]-y["content"]-y["ring"]+y[BASE]
    return dict(counts=stats,primary_minus=versus,versus_base=base,
                interaction=dict(net=int(diff.sum()),weight=diff.sum(1).tolist(),contrast=replay.contrast(diff)))

@torch.inference_mode()
def audit(args) -> None:
    gpu = fit.bind()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cache,out = run.folders(args.pilot)
    book = run.forecast.trained(gpu)
    load_receipt = read if args.pilot else run.forecast.verified
    receipt = load_receipt(out/"receipts.json")
    table = run.motion.frames.groups()
    plan,_ = run.forecast.registered(gpu)
    config = run.design(gpu,table,plan)
    groups = run.groups(table,args.pilot)
    check(receipt["design"]==sha(out/"design.json") and read(out/"design.json")==config and
          set(receipt["cells"])=={k for keys in groups.values() for k in keys},"Changed control configuration")
    stats = run.scale_stats(config["training"])
    scale = run.motion.cached.restore(stats,digest(stats))
    _,processor = run.storage.tokens.preprocess()
    records = {k:[] for k in run.physical.PANELS}
    details = {}
    with h5py.File(fit.clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        for w,keys in groups.items():
            sources,arrays,errors = {},{},{}
            for key in keys:
                cell = receipt["cells"][key]
                check(cell["weight"]==w and cell["origins"]==run.physical.baseline(key,table[key])["starts"],
                      "Changed starting draw")
                view = run.restricted.selected(archive,cell["origins"])
                sources[key] = replay.reconstruct(view,cell["origins"])
                details[key],arrays[key],errors[key] = {},{},{}
            for name,model,net in run.models(w,book):
                for key in keys:
                    entry = receipt["cells"][key]["arms"][name]
                    trace = run.storage.retrieve(cache/key/(name+".npz"),entry["arrays"])
                    adapter = motion.Independent(net)
                    errors[key][name] = replay.replay(model,adapter,run.SPECS[name],sources[key],entry["receipt"],
                                                      trace,processor,scale,table[key]["draw"],pool)
                    check(len(adapter.checks)==1+bool(len(trace["slots"])),"Missed an autoregressive call")
                    details[key][name] = adapter.checks
                    arrays[key][name] = trace
                    del adapter
                    print("Rebuilt RGB control",key,name,flush=True)
                del model,net
            for key in keys:
                cell = receipt["cells"][key]
                temporal(arrays[key],cell["arms"])
                lines = rows(w,table[key]["draw"],cell["origins"],arrays[key],errors[key])
                records[table[key]["panel"]].extend(lines)
            del sources,arrays,errors
    check(receipt==load_receipt(out/"receipts.json") and config==run.design(gpu,run.motion.frames.groups(),plan)
          and book==run.forecast.trained(gpu),"Different replays")
    if not args.pilot:
        check(len({e["source"] for group in records.values() for e in group})==1200,"Repeated source")
        summary = {k:score(v) for k,v in records.items()}
        probabilities = {g+"/"+k:v["primary_minus"][k]["signs"]["p"] for g,v in summary.items() for k in MAIN}
        result = dict(records=records,summary=summary,checks=details,holm=motion.paired.holm(probabilities),
                      receipt=sha(out/"receipts.json"))
        run.forecast.seal(out/"outcomes.json",result,args.verify)
    print("Verified native RGB controls",len(details),len(run.SPECS),flush=True)


if __name__=="__main__":
    audit(run.motion.launch(__doc__))
