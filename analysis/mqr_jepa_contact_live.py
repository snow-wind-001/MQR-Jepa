"""Rebuild live contact plans, first hits, frozen comparisons and sequential feedback."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_contact_linearization as linear
from analysis import mqr_jepa_patch_control as patch
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_contact_live as run

ref,base,fit,sha = linear.ref,run.base,run.fit,run.sha
REPLAY = patch.replay
MAIN = ("grow","local_ring")
STABLE = ("direct","late","frozen",*run.READERS)


def partition(nominal: np.ndarray, proposals: dict, entries: dict) -> None:
    """Equal membership requires identical entire physical batches, including precision."""
    check(set(proposals)==set(run.NAMES)-{"direct","late"},"Incomplete submission")
    signatures = {}
    for key in run.NAMES:
        u = nominal if key in ("direct","late") else proposals[key]["issued"]
        check(u.dtype==np.float32 and u.shape==nominal.shape,"Invalid prefix")
        signatures.setdefault(digest(u),[]).append(key)
    expected = {v[0]:v for v in signatures.values()}
    check(expected=={k:s["members"] for k,s in entries.items()},"Changed execution grouping")


def group(c, pool, folder: Path, data: dict, first: dict, private: list, goal: np.ndarray,
          draw: int, name: str, issued: np.ndarray, coeff: dict, results: dict) -> tuple:
    entry = data["groups"][name]
    calls = entry["calls"]
    after = fit.retrieve(folder/("after_"+name+".npz"),entry["arrays"])
    slots = after["slots"]
    check(calls[0]==data["call"] and len(calls)==1+bool(len(slots)),"Missing late evidence")
    saved,late,vision = None,0.,0.
    for k in entry["members"]:
        result = results[k] = fit.retrieve(folder/("result_"+k+".npz"),data["arms"][k])
        images,_ = patch.delivery(private,draw,pool,issued,after,result)
        if not len(slots):
            continue
        past = issued[slots,-5:].copy()
        if saved is None:
            saved = images
            nominal,vision = patch.vision.verify(c.model,c.processor,c.scale,images,goal[slots],past,
                                               calls[1],after,c.sensor.readers,run.old.STAGES)
        check(np.array_equal(saved,images) and digest(past)==calls[1]["issued"],"Foreign late frame")
        diff,_ = patch.validate_plan(after,"off" if k=="direct" else "late",past,nominal,
                                    result["plan"],coeff,{},data["limit"])
        late = max(diff,late)
    current = first["cls_late"]
    truth,valid = ref.labels(current,slots,after.get("cls_late",current[:0]))
    check(("labels" in entry)==any(k in run.online.ARMS for k in entry["members"]),
          "Wrong feedback recipient")
    if "labels" in entry:
        labels = fit.retrieve(folder/("targets_"+name+".npz"),entry["labels"])
        ref.close(truth,labels["y"])
        check(np.array_equal(valid,labels["valid"]) and labels["valid"].dtype==np.bool_,
              "Invalid observation mask")
    return after["prefix"][:2],truth,valid,late,vision


def episode_rows(meta: dict, origins: list, results: dict) -> list:
    """Use only the common live interval and store one reference for each primary claim."""
    rows = [dict(weight=meta["weight"],draw=meta["draw"],slot=i,source=e,start=t,arms={})
            for i,(e,t) in enumerate(origins)]
    for k,arm in results.items():
        starts = {key:REPLAY.difference(arm,results[key])[0] for key in ("direct",*MAIN)}
        for i,row in enumerate(rows):
            stop = int(arm["stops"][i])
            row["arms"][k] = dict(stop=stop,success=int(arm["success"][i]),
                first={name:int(x[i]) for name,x in starts.items()},issued=digest(arm["sent"][i,:stop]))
    return rows


def cell(c, archive, pool, cache: Path, out: Path, key: str, meta: dict, signature: str, previous: dict,
         prior: dict, coeff: dict, nets: dict, auditors: dict) -> tuple:
    file = out/"cells"/(key+".json")
    check(sha(file)==signature,"Corrupt live receipt")
    data = read(file)
    run.references(key,data,previous,prior)
    folder = cache/key
    row = base.physical.baseline(key,meta)
    x,goal,private,history = REPLAY.reconstruct(archive,data["origins"])
    stats,limit = base.checked_input(row,c.scale,history)
    check(data["origins"]==row["starts"] and limit==data["limit"] and np.array_equal(stats,data["scale"]),
          "Different initial conditions")
    first = fit.retrieve(folder/"initial.npz",data["initial"])
    u,masks = patch.vision.verify(c.model,c.processor,c.scale,x,goal,history,data["call"],first,
                                  c.sensor.readers,run.old.STAGES)
    check(np.array_equal(u,first["nominal"]),"Different Direct proposal")
    initial,_ = patch.validate_plan(first,"late",history,u,first["adjusted"],coeff,{},limit)
    proposals = {k:fit.retrieve(folder/("proposal_"+k+".npz"),v) for k,v in data["proposals"].items()}
    partition(u,proposals,data["groups"])
    op = linear.Operation(first,history,coeff["boundary"],nets,linear.weights(auditors))
    features,errors = linear.verify(op,proposals,limit)
    results,targets = {},{}
    reset = None
    for name,entry in data["groups"].items():
        issued = u if name=="direct" else proposals[name]["issued"]
        start,y,ok,amount,mask = group(c,pool,folder,data,first,private,goal,meta["draw"],name,
                                       issued,coeff,results)
        if reset is None:
            reset = start
        check(np.array_equal(reset,start),"Different physical resets")
        initial,masks = max(initial,amount),max(masks,mask)
        for arm in entry["members"]:
            targets[arm] = y,ok
    errors.update(image=masks,actuator=initial,online=0.)
    diagnostics = {}
    check(set(results)==set(run.NAMES) and set(auditors)==set(data["stats"]),"Incomplete replay")
    # No row from this batch can influence a submitted command or its numerical checks.
    for k,reader in auditors.items():
        y,ok = targets[k]
        log = data["stats"][k]
        arrays = {t:v for t,v in proposals[k].items() if t in linear.EXTRA}
        gap = reader.step(features[k],y,ok,log,arrays)
        errors["online"] = max(errors["online"],gap)
    for k,arr in proposals.items():
        y,ok = targets[k]
        diagnostics[k] = dict(n=int(ok.sum()),sse=float(np.sum((y[ok]-arr["forecast"][ok])**2)))
    batch = dict(key=key,weight=meta["weight"],draw=meta["draw"],stats=data["stats"],errors=errors,
                 diagnostics=diagnostics,groups=len(data["groups"]))
    return episode_rows(meta,data["origins"],results),batch


def compare(x: np.ndarray, y: np.ndarray, when: np.ndarray, independent: bool) -> dict:
    """Three weights by matched origins. No episode bootstrap for dependent streams."""
    check(x.shape==y.shape==when.shape and x.ndim==2 and x.shape[0]==3 and
          np.isin(x,(0,1)).all() and np.isin(y,(0,1)).all() and ((x==y)|(when>0)).all(),
          "Wrong attribution or pairing")
    delta = x.astype(int)-y.astype(int)
    out = dict(saved=int((delta>0).sum()),lost=int((delta<0).sum()),net=int(delta.sum()),
               weights=delta.sum(1).tolist(),changed=int(np.count_nonzero(when)),
               first=np.bincount(when.ravel(),minlength=51).tolist())
    if independent:
        out["fixed_weight_contrast"] = patch.contrast(delta)
    return out


def summary(rows: list) -> dict:
    """No sorting by outcome or survivor status. Match the same origin across weights explicitly."""
    groups = [[r for r in rows if r["weight"]==w] for w in TRAIN]
    starts = [[(v["source"],v["start"]) for v in g] for g in groups]
    check(all(g==starts[0] and len(g)==len(set(g))==600 for g in starts),"Unpaired source grid")
    def stack(name, fn):
        return np.array([[fn(r["arms"][name]) for r in g] for g in groups],dtype=int)
    hits = {k:stack(k,lambda a:a["success"]) for k in run.NAMES}
    stats = {}
    for k,v in hits.items():
        stops = stack(k,lambda a:a["stop"])
        early = (stops<=25)&(v>0)
        stats[k] = dict(n=v.size,success=int(v.sum()),weights=v.sum(1).tolist(),
                        batches=v.reshape(3,6,100).sum(2).tolist(),early=int(early.sum()),
                        early_weights=early.sum(1).tolist(),sent=int(stops.sum()),
                        sent_weights=stops.sum(1).tolist(),first_changed_by_batch=(
                            stack(k,lambda a:a["first"]["direct"])>0).reshape(3,6,100).sum(2).tolist())
    differences = {}
    for arm in MAIN:
        differences[arm] = {k:compare(hits[arm],v,stack(k,lambda a:a["first"][arm]),
                                     arm in STABLE and k in STABLE) for k,v in hits.items()}
    return dict(counts=stats,primary_minus=differences)


def growth(logs: list) -> dict:
    check(len(logs)==6,"Incomplete online stream")
    result = {}
    for key in run.online.ARMS:
        path = [r["stats"][key] for r in logs]
        feedback = [r["diagnostics"][key] for r in logs]
        n = sum(r["n"] for r in feedback)
        check([r["batch"] for r in path]==list(range(1,7)) and
              [r["valid"] for r in path]==[r["n"] for r in feedback],"Misordered feedback")
        result[key] = dict(created=[r["batch"] for r in path if r["created"]],
                           active=[r["batch"] for r in path if r["active"]],
                           bytes_after=[r["bytes"] for r in path],valid=n,
                           survivor_mse=sum(r["sse"] for r in feedback)/(4*n) if n else None)
    return result


def audit(verify: bool, pilot: bool, workers: int) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1<=workers<=8 and not (pilot and verify),"Invalid audit choice")
    gpu = base.e1.bind_gpu()
    cv2.setNumThreads(1)
    cache,out = run.locations(pilot)
    source = out/"receipts.json"
    signed = read(source)
    previous = read(run.common.FACTS)["cells"]
    prior = read(base.OUT/"receipts.json")["cells"]
    table = run.old.observer.frames.groups()
    check(signed["gpu"]==gpu and signed["methods"]==list(run.NAMES)
          and signed["code"]==({} if pilot else run.versions()),"Changed protocol")
    coeff = base.motion.inputs()["coefficients"]
    rows = {k:[] for k in run.common.PANELS}
    batches,streams = {},{}
    with h5py.File(run.clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for c in run.batches(gpu,pilot,audit=True):
            nets = linear.models(c.w,gpu)
            auditors = {name:ref.Auditor(name) for name in run.online.ARMS}
            stream = []
            for key in c.keys:
                check(key not in batches,"Repeated control batch")
                episodes,log = cell(c,archive,pool,cache,out,key,table[key],signed["cells"][key],
                                    previous,prior,coeff,nets,auditors)
                rows[c.panel].extend(episodes)
                batches[key] = log
                stream.append(log)
                print("Rebuilt live contact",c.panel,key,flush=True)
            if not pilot:
                streams[f"{c.w}-{c.panel}"] = growth(stream)
    check(set(batches)==set(signed["cells"]) and len(batches)==(2 if pilot else 36)
          and signed==read(source) and (pilot or signed["code"]==run.versions()),"Changed audit inputs")
    if not pilot:
        report = dict(receipts=sha(source),records=rows,batches=batches,streams=streams,
                      summary={k:summary(v) for k,v in rows.items()})
        run.clips.save(out/"outcomes.json",report,verify)
    print("Verified live contact independently",len(batches),len(run.NAMES),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    options = parser.parse_args()
    audit(options.verify,options.pilot,options.workers)
