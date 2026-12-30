"""Reconstruct the nominal autoregression, independent writes and physical results for each policy."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_predictor_control as replay
from analysis import mqr_jepa_predictor_confirmation as paired
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from analysis.mqr_jepa_predictor_source_signs import flips
from experiments import mqr_jepa_motion_control as run

fit,forecast,sha = run.fit,run.forecast,run.sha
PRIMARY,ARMS,PANELS = run.PRIMARY,run.ARMS,run.PANELS
OUT = run.OUT/"outcomes.json"


class Independent:
    """Use the hook-free plan, then independently recompute every post-projection write."""
    projection = None

    def __init__(self,net):
        self.net = net
        self.parameters = fit.state(net)
        self.checks = []

    def plan(self, model, start, goal, previous, method):
        result = self.net.plan(model,start,goal,previous,method=method)
        gap = forecast.checked.correction(model,start,result.actions,result.prediction,
                                          self.parameters,self.net.kind,method)
        self.checks.append(gap)
        return result


def records(arrays: dict, errors: dict, meta: dict, origins: list) -> list:
    """Change measurements are restricted to the physical commands both arms have issued."""
    check(set(arrays)==set(errors)==set(ARMS),"Missing execution")
    rows = [dict(weight=meta["weight"],draw=meta["draw"],slot=i,source=s,start=t,arms={})
            for i,(s,t) in enumerate(origins)]
    for k,item in arrays.items():
        first,peak,rms = replay.difference(item,arrays["frozen"])
        when,magnitude,_ = replay.difference(item,arrays[PRIMARY])
        check(np.all((first==0)|(first>5)),"Changed before the first forecast")
        if k in ("ring_swap","ring_reset"):
            boundary = 15 if k=="ring_swap" else 10
            check(np.all((when==0)|(when>boundary)),"Early memory effect")
        for i,row in enumerate(rows):
            n = int(item["stops"][i])
            row["arms"][k] = dict(stop=n,success=int(item["success"][i]),first=int(first[i]),
                peak=float(peak[i]),rms=float(rms[i]),first_to_primary=int(when[i]),
                peak_to_primary=float(magnitude[i]),issued=digest(item["sent"][i,:n]),
                final_error=errors[k][i].tolist())
    return rows


def verify(model, nets: dict, processor, scaler, archive, pool, key: str, meta: dict,
           cell: dict, pilot: bool) -> tuple:
    selected = run.physical.baseline(key,meta)
    check(cell["origins"]==selected["starts"] and len(cell["origins"])==100
          and np.array_equal(cell["scale"],np.stack([scaler.mean_,scaler.scale_]))
          and set(cell["arms"])==set(ARMS),"Unpaired execution")
    source = replay.reconstruct(archive,cell["origins"])
    folder = run.CACHE/("pilot" if pilot else "native")
    traces,errors,detail = {},{},{}
    for name in ARMS:
        spec = forecast.VARIANTS[name]
        adapter = Independent(nets[spec.trained])
        item = cell["arms"][name]
        if not pilot:
            check(item==read(run.OUT/key/(name+".json")),"Changed receipt")
        live = fit.retrieve(folder/key/(name+".npz"),item["arrays"])
        traces[name] = live
        run.validate(name,live,item["receipt"],traces,cell["arms"])
        if name=="frozen":
            run.physical.check_baseline(selected,item["receipt"],live)
        errors[name] = replay.replay(model,adapter,spec,source,item["receipt"],live,processor,
                                     scaler,meta["draw"],pool)
        check(len(adapter.checks)==1+bool(len(live["slots"])),"Missed a replan")
        detail[name] = adapter.checks
    return records(traces,errors,meta,cell["origins"]),detail


def budget(name: str, n: int, survivors: int) -> dict:
    """Extra dense multiply-adds, parameters and persistent recurrent state. Excludes JEPA."""
    check(name in ARMS and 0<=survivors<=n,"Invalid physical denominator")
    solves = n+survivors
    linear = name=="linear"
    recurrent = name not in ("frozen","ring_off","linear")
    writes = (6 if name=="ring_swap" else 5) if recurrent else 0
    products = (5*(394+192)*54 if linear else
                (5*(394*32+64*192)+writes*2*32*96 if recurrent else 0))
    size = 31644 if linear else (0 if name=="frozen" else 31264)
    return dict(solves=solves,writes=writes*solves,per_solve_mac=products,extra_mac=products*solves,
                parameter_bytes=4*size,initial_bytes=128 if name not in ("linear","frozen") else 0,
                active_state_bytes=128*(3 if name=="ring_swap" else 1) if recurrent else 0)


def flips_by_action(delta: np.ndarray, first: np.ndarray, peak: np.ndarray) -> dict:
    """Separate wins from small floating-point changes or replan-only changes."""
    check(delta.shape==first.shape==peak.shape and (abs(delta)<=1).all()
          and not ((delta!=0)&(first<=0)).any()
          and np.array_equal(peak>0.,first>0),"Unmatched physical flip")
    return {label:dict(saved=int(((delta>0)&mask).sum()),lost=int(((delta<0)&mask).sum()))
            for label,mask in (("small",peak<=1.e-4),("large",peak>1.e-4),
                               ("initial",first<=25),("replan_only",first>25))}


def score(data: list) -> dict:
    ordered = sorted(data,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    check(len(ordered)==1800 and all(set(r["arms"])==set(ARMS) for r in ordered),"Incomplete comparison")
    vs_frozen = {k:replay.paired(ordered,k,"frozen") for k in ARMS}
    y = {k:np.array([r["arms"][k]["success"] for r in ordered],int).reshape(3,-1) for k in ARMS}
    comparisons = {}
    for k in ARMS:
        reverse = replay.paired(ordered,k,PRIMARY)
        diff = y[PRIMARY]-y[k]
        first,peak = (np.array([r["arms"][k][field] for r in ordered]).reshape(diff.shape)
                      for field in ("first_to_primary","peak_to_primary"))
        sign = flips(diff.sum(0).tolist())
        check(sign["net"]==int(diff.sum())==reverse["harmed"]-reverse["rescued"]
              and vs_frozen[k]["successes"]==int(y[k].sum()),"Paired sign mismatch")
        comparisons[k] = dict(saved=reverse["harmed"],lost=reverse["rescued"],net=sign["net"],
                              changed=reverse["changed"],first=reverse["first_step"],signs=sign,
                              sensitivity=flips_by_action(diff,first,peak),
                              above_1e_minus4=reverse["above_1e_minus4"],
                              weights=diff.sum(1).tolist(),draws=diff.reshape(3,6,100).sum(2).tolist(),
                              contrast=replay.contrast(diff))
    check(vs_frozen["ring_off"]["changed"]==0,"Disable changed execution")
    change = (y[PRIMARY]-y["plain_ring"])-(y["gru"]-y["plain_gru"])
    costs = {k:budget(k,len(ordered),v["replan"]) for k,v in vs_frozen.items()}
    return dict(vs_frozen=vs_frozen,primary_minus=comparisons,costs=costs,
                content_interaction=replay.contrast(change))


def complete(records_by_panel: dict) -> dict:
    check(set(records_by_panel)==set(PANELS),"Missing panel")
    sources = [{r["source"] for r in records_by_panel[p]} for p in PANELS]
    check(len(sources[0]|sources[1])==1200,"Development sources repeated")
    summary = {p:score(rows) for p,rows in records_by_panel.items()}
    contrasts = {p:s["primary_minus"] for p,s in summary.items()}
    family = {p+"/"+k:contrasts[p][k]["signs"]["p"] for p in PANELS for k in run.COMPARISONS}
    both = {k:all(contrasts[p][k]["net"]>0 for p in PANELS) for k in ARMS}
    return dict(summary=summary,holm=paired.holm(family),positive_both=both)


@torch.inference_mode()
def evaluate(args) -> None:
    gpu = run.e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    table = run.frames.groups()
    manifest = forecast.trained(gpu)
    inventory,_,windows = forecast.old.training()
    config = run.design(gpu,table,windows["windows"])
    folder = run.CACHE/"pilot" if args.pilot else run.OUT
    signature = sha(folder/"receipts.json")
    reports = read(folder/"receipts.json")
    keys = run.keys(table,args.pilot)
    check(config==read(folder/"design.json") and reports["design"]==sha(folder/"design.json")
          and set(reports["cells"])==set(keys),"Mismatched execution")
    _,processor = forecast.old.tokens.preprocess()
    rows,logs = {k:[] for k in PANELS},{}
    with h5py.File(run.clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        scalers = run.cached.scaling(None,table)
        for w in TRAIN:
            model = fit.checkpoint(w,inventory["weights"][str(w)])
            nets = forecast.nets(w,manifest)
            original = [fit.hashes(net) for net in (model,*nets.values())]
            for key in keys:
                meta = table[key]
                if meta["weight"]!=w:
                    continue
                rebuilt,logs[key] = verify(model,nets,processor,scalers[meta["panel"]],archive,pool,
                                           key,meta,reports["cells"][key],args.pilot)
                rows[meta["panel"]].extend(rebuilt)
                check(original==[fit.hashes(net) for net in (model,*nets.values())],"Changed parameters")
                print("Rebuilt motion execution",key,flush=True)
            del nets,model
            gc.collect()
            torch.cuda.empty_cache()
            if args.pilot:
                break
    check(signature==sha(folder/"receipts.json") and config==run.design(gpu,run.frames.groups(),windows["windows"]),
          "Changed inputs during replay")
    if not args.pilot:
        result = dict(design=reports["design"],source=signature,plans=logs,records=rows,**complete(rows))
        run.clips.save(OUT,result,args.verify)
    print("Verified motion control",len(logs),len(ARMS),flush=True)


if __name__=="__main__":
    evaluate(run.launch(__doc__))
