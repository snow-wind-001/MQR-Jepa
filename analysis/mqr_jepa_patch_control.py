"""Independent spatial JEPA planning, motion algebra and first-hit checks for PushT."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_observer_reference as manual
from analysis import mqr_jepa_predictor_control as replay
from analysis import mqr_jepa_spatial_input as vision
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from analysis.mqr_jepa_predictor_content import contrast
from experiments import mqr_jepa_patch_control as study

fit,sha,physical = study.fit,study.sha,study.physical
OUT = study.OUT/"outcomes.json"


def validate_plan(views: dict,mode: str,previous: np.ndarray,nominal: np.ndarray,saved: np.ndarray,
                  coeff: dict,basis: dict,limit: float) -> tuple:
    """Obtain the exact actuator ramp by solving the slope dot-product on the time axis."""
    n = len(nominal)
    check(nominal.shape==saved.shape==(n,25,2) and saved.dtype==nominal.dtype==np.float32
          and previous.shape==(n,5,2) and np.isfinite(saved).all(),"Bad plan dimensions")
    valid = np.ones(n,dtype=bool)
    inc = np.zeros_like(saved,dtype=float)
    if mode=="off":
        check(np.array_equal(nominal,saved),"Changed inactive command")
    elif mode=="joint":
        a = manual.encode(views["start"],views["cls"],basis)
        b = manual.encode(views["goal"],views["goal_cls"],basis)
        request = ((b-a)@basis["joint"])*basis["std"]-nominal.astype(float).sum(1)
        inc = request[:,None]*np.arange(1,26)[None,:,None]/325.
    else:
        name = "late" if mode in ("sum","reverse") else mode
        x,g = (views[k+name][:,0] for k in ("cls_","goal_cls_"))
        valid = (x[:,7]>0)&(g[:,7]>0)
        k,b = (coeff["total"][0],0.) if mode=="sum" else coeff["boundary"]
        jacobian = np.full(25,k)
        jacobian[-1] -= b
        position = np.einsum("i,nij->nj",jacobian,nominal.astype(float))+previous[:,-1].astype(float)*b
        gap = np.where(valid[:,None],g[:,:2]-x[:,:2]-position,0.)
        ramp = np.arange(1.,26.)
        inc = np.einsum("nj,i->nij",gap,ramp/(ramp@jacobian))
        if mode=="reverse":
            inc *= -1.
        check(np.array_equal(saved[~valid],nominal[~valid]),"Intervention without both views")
    length = np.linalg.norm(inc,axis=2)
    expected = nominal+inc/np.maximum(1.,length[:,:,None]/limit)
    # The physical command is rounded once to float32 after the double ramp.
    maximum = manual.match(expected,saved,2.e-4 if mode=="joint" else 1.e-6)
    rounding = np.abs(np.spacing(saved)).astype(float)
    if mode!="joint":
        check((abs(expected-saved)<=.5*rounding+1.e-12).all(), "Non-rounding plan change")
    delta = np.linalg.norm(saved.astype(float)-nominal,axis=2)
    check((delta<=limit+.5*np.linalg.norm(rounding,axis=2)+1.e-12).all(),"Limit violated")
    return maximum, dict(visible=valid, clipped=(length>limit), change=saved.astype(float)-nominal,
                         requested=np.linalg.norm(inc.sum(1),axis=-1),
                         revised=np.linalg.norm((saved.astype(float)-nominal).sum(1),axis=-1))


def delivered(stats: dict,j: int,length: int,mode: str) -> dict:
    """Separate clipped proposals from actual changes before success."""
    check(1 <= length <= 25, "Wrong live count")
    changed = stats["change"][j,:length]
    return dict(visible=None if mode in ("off","joint") else bool(stats["visible"][j]),
                requested=float(stats["requested"][j]), revised=float(stats["revised"][j]),
                clipped=bool(stats["clipped"][j].any()), live_clipped=bool(stats["clipped"][j,:length].any()),
                delivered=float(np.linalg.norm(changed.sum(0))), touched=bool((changed!=0.).any()))


def delivery(private: list,draw: int,pool,first: np.ndarray,after: dict,item: dict) -> tuple:
    """Re-simulate each original slot up to its last real command, including all-early batches."""
    sent,stops,won = (item[k] for k in ("sent","stops","success"))
    n = len(first)
    slots = np.flatnonzero(stops>25)
    check(np.array_equal(slots,after["slots"]) and stops.shape==won.shape==(n,) and won.dtype==np.bool_
          and sent.shape==(n,50,2) and sent.dtype==np.float32 and np.isfinite(sent).all()
          and item["plan"].shape==(len(slots),25,2) and len(private)==n and (stops>=1).all()
          and (stops<=50).all() and np.issubdtype(stops.dtype,np.integer),"Invalid censoring")
    planned = np.zeros_like(sent)
    planned[:,:25] = first
    planned[slots,25:] = item["plan"]
    planned[np.arange(50)[None]>=stops[:,None]] = 0
    check(np.array_equal(planned,sent),"Sent command differs from policy")
    tasks = [(a,b,draw+i,sent[i,:stops[i]],won[i]) for i,(a,b) in enumerate(private)]
    images,errors = [],[]
    for i,(traj,end,error,img) in enumerate(pool.map(replay.play,tasks,chunksize=3)):
        check(np.array_equal(after["prefix"][:,i],traj) and np.array_equal(item["final"][i],end)
              and (img is not None)==(stops[i]>25),"Drift in initial state, stop or command")
        errors.append(error)
        if img is not None:
            images.append(img)
    check(len(errors)==n and len(images)==len(slots),"Incomplete native simulation")
    return (np.stack(images) if images else np.empty((0,224,224,3),np.uint8)),np.stack(errors)


def observed(name: str,views: dict,after: dict,issued: np.ndarray,previous: np.ndarray,coeff: dict) -> np.ndarray:
    """First-plan error on the actual surviving set only. Missing or early slots remain NaN locally."""
    stage = name if name in ("early","random") else "late"
    slots = after["slots"]
    result = np.full(len(issued),np.nan)
    if len(slots):
        a = views["cls_"+stage][slots,0]
        b = after["cls_"+stage][:,0]
        valid = (a[:,7]>0)&(b[:,7]>0)
        k,lag = (coeff["total"][0],0.) if name=="sum" else coeff["boundary"]
        y = k*issued[slots].astype(float).sum(1)+lag*(previous[slots,-1].astype(float)-issued[slots,-1])
        dist = np.linalg.norm(b[:,:2]-a[:,:2]-y,axis=1)
        result[slots[valid]] = dist[valid]
    return result


def episode_rows(meta: dict,origins: list,values: dict,residuals: dict,exposure: dict) -> list:
    records = [dict(weight=meta["weight"],draw=meta["draw"],slot=i,source=s,start=t,arms={})
               for i,(s,t) in enumerate(origins)]
    for name,row in values.items():
        first,peak,rms = replay.difference(row,values["frozen"])
        when,size,_ = replay.difference(row,values[study.PRIMARY])
        one,two,miss = exposure[name]
        for i,r in enumerate(records):
            stop = int(row["stops"][i])
            a,b = study.BRANCHES[name]
            r["arms"][name] = dict(success=int(row["success"][i]),stop=stop,
                issued=study.digest(row["sent"][i,:stop]),first=int(first[i]),peak=float(peak[i]),
                rms=float(rms[i]),first_to_primary=int(when[i]),peak_to_primary=float(size[i]),
                final_error=residuals[name][i].tolist(),initial=delivered(one,i,min(stop,25),a),
                replan=delivered(two[1],two[0][i],stop-25,b) if stop>25 else None,
                image_error=float(miss[i]) if np.isfinite(miss[i]) else None)
    return records


def cell(model,processor,scale,nets,archive,pool,key: str,meta: dict,signed: str,coeff: dict) -> tuple:
    folder = study.CACHE/key
    path = study.OUT/"cells"/(key+".json")
    check(signed==sha(path),"Changed episode receipts")
    case = read(path)
    reference = physical.baseline(key,meta)
    x,goal,private,previous = replay.reconstruct(archive,reference["starts"])
    stats,limit = study.checked_input(reference,scale,previous)
    check(case["origins"]==reference["starts"] and np.array_equal(stats,case["scale"]) and limit==case["limit"]
          and set(case["groups"])==set(study.PREFIXES) and set(case["arms"])==set(study.BRANCHES),
          "Unpaired source, scale or arm")
    first = fit.retrieve(folder/"initial.npz",case["first"])
    nominal,mask_delta = vision.verify(model,processor,scale,x,goal,previous,case["call"],
                                      first,nets.readers,study.rp.STAGES)
    basis = fit.state(nets.coordinates)
    values,residuals,exposure = {},{},{}
    worst = 0.
    for prefix,signed_group in case["groups"].items():
        calls = signed_group["calls"]
        after = fit.retrieve(folder/("after_"+prefix+".npz"),signed_group["arrays"])
        slots = after["slots"]
        check(calls[0]==case["call"] and len(calls)==1+bool(len(slots)), "Extra observation")
        issued = first["plan_"+prefix]
        error,one = validate_plan(first,prefix,previous,nominal,issued,coeff,basis,limit)
        worst = max(worst,error)
        miss = observed(prefix,first,after,issued,previous,coeff)
        original = None
        for arm,(kind,mode) in study.BRANCHES.items():
            if kind!=prefix:
                continue
            item = values[arm] = fit.retrieve(folder/(arm+".npz"),case["arms"][arm])
            images,residuals[arm] = delivery(private,meta["draw"],pool,issued,after,item)
            if arm in ("frozen","bypass"):
                physical.check_baseline(reference,signed_group,dict(item,slots=slots,prefix=after["prefix"]))
            two = {}
            if len(slots):
                past = issued[slots,-5:].copy()
                if original is None:
                    original = images
                    second,agreement = vision.verify(model,processor,scale,images,goal[slots],past,calls[1],
                                                     after,nets.readers,study.rp.STAGES)
                    mask_delta = max(mask_delta,agreement)
                check(np.array_equal(images,original),"Common prefix produced different input")
                err,two = validate_plan(after,mode,past,second,item["plan"],coeff,basis,limit)
                worst = max(worst,err)
            exposure[arm] = one,({i:j for j,i in enumerate(slots)},two),miss
    check(case["arms"]["bypass"]==case["arms"]["frozen"],"Bypass mismatch")
    return episode_rows(meta,case["origins"],values,residuals,exposure),dict(plan=worst,moments=mask_delta)


def summarize(rows: list) -> dict:
    report = {ref:{m:replay.paired(rows,m,ref) for m in study.BRANCHES} for ref in ("frozen",study.PRIMARY)}
    data = sorted(rows,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    def hits(name):
        return np.array([r["arms"][name]["success"] for r in data]).reshape(3,600)
    report["interaction"] = contrast(hits("late_both")-hits("late_first")-hits("late_second")+hits("frozen"))
    report["early_history"] = sum(r["start"]<5 for r in rows)
    report["exposure"] = {}
    for name in study.BRANCHES:
        cases = [r["arms"][name] for r in rows]
        groups = report["exposure"][name] = {}
        for label in ("initial","replan"):
            a = [r[label] for r in cases if r[label] is not None]
            valid = [u["visible"] for u in a if u["visible"] is not None]
            groups[label] = dict(n=len(a),visible=int(sum(valid)) if valid else None,
                                 clipped=sum(u["clipped"] for u in a),
                                 issued_clipped=sum(u["live_clipped"] for u in a),
                                 touched=sum(u["touched"] for u in a),
                                 delivered=sum(u["delivered"] for u in a))
        a = [r["image_error"] for r in cases if r["image_error"] is not None]
        groups["measured"] = dict(n=len(a),mean=float(np.mean(a)) if a else None)
    return report


@torch.inference_mode()
def audit(verify: bool,workers: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = study.e1.bind_gpu()
    table = study.observer.frames.groups()
    spec = study.design(table,gpu)
    submissions = study.OUT/"receipts.json"
    book = read(submissions)
    expected = {k:m for k,m in table.items() if m["panel"] in physical.PANELS}
    check(len(expected)==36 and set(book["cells"])==set(expected) and book["design"]==sha(study.OUT/"design.json")
          and read(study.OUT/"design.json")==spec and 1<=workers<=8,"Unbalanced or changed controls")
    _,_,inventory = study.observer.study.inputs()
    coeff = study.motion.inputs()["coefficients"]
    _,processor = fit.tokens.preprocess()
    scales = study.observer.cached.scaling(None,table)
    scores,errors = {k:[] for k in physical.PANELS},{}
    with h5py.File(study.clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for w in TRAIN:
            trained = inventory["weights"][str(w)]
            model = fit.checkpoint(w,trained)
            nets = study.networks(w,gpu)
            before = study.fingerprints(model,nets)
            for k,m in sorted(expected.items()):
                if m["weight"]!=w:
                    continue
                panel = m["panel"]
                case,errors[k] = cell(model,processor,scales[panel],nets,archive,pool,k,m,book["cells"][k],coeff)
                scores[panel].extend(case)
                print("Rebuilt spatial controller",k,flush=True)
            check(study.fingerprints(model,nets)==before, "Parameters changed")
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
    check(read(submissions)==book and study.design(study.observer.frames.groups(),gpu)==spec,"Changed experiment")
    summary = {panel:summarize(entries) for panel,entries in scores.items()}
    study.clips.save(OUT,dict(submissions=sha(submissions),records=scores,checks=errors,summary=summary),verify)
    print("Verified native spatial outcomes",len(errors),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    audit(args.verify,args.workers)
