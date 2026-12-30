"""Rebuild staged policy proposals, contact observations and native first hits."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_adjoint_control as adjoint
from analysis import mqr_jepa_patch_control as patch
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_staged_control as run

sha,fit,base,replay = run.sha,run.fit,run.base,patch.replay
PRIMARY = run.PRIMARY
OUT = run.OUT/"outcomes.json"


def cross_check(data: dict, spatial: dict) -> None:
    check(data["origins"]==spatial["origins"] and data["scale"]==spatial["scale"]
          and data["limit"]==spatial["limit"] and set(data["arms"])==set(run.METHODS)
          and set(data["prefixes"])==set(run.PREFIXES), "Changed grid")
    check(all(v==spatial["first"][k] for k,v in data["initial"].items())
          and all(v==spatial["groups"]["off"]["arrays"][k]
                  for k,v in data["prefixes"]["frozen"]["after"].items())
          and data["arms"]["frozen"]==spatial["arms"]["frozen"]
          and data["arms"]["frozen_late"]==spatial["arms"]["late_second"],
          "Changed paired Direct or late correction")


def episode_rows(meta: dict, origins: list, results: dict, residuals: dict) -> list:
    rows = [dict(weight=meta["weight"],draw=meta["draw"],slot=i,source=s,start=t,arms={})
            for i,(s,t) in enumerate(origins)]
    for key,arm in results.items():
        first,peak,rms = replay.difference(arm,results["frozen"])
        when,magnitude,_ = replay.difference(arm,results[PRIMARY])
        late,_,_ = replay.difference(arm,results[run.METHODS[key][0]])
        check(((late==0)|(late>25)).all(),"Late correction changed a prefix")
        for i,row in enumerate(rows):
            n = int(arm["stops"][i])
            row["arms"][key] = dict(stop=n,success=int(arm["success"][i]),first=int(first[i]),
                issued=digest(arm["sent"][i,:n]),rms=float(rms[i]),peak=float(peak[i]),
                first_to_primary=int(when[i]),peak_to_primary=float(magnitude[i]),
                final_error=residuals[key][i].tolist(),late_change=int(late[i]))
    return rows


def cell(model, processor, scale, nets, archive, pool, key: str, meta: dict,
         old: dict, signature: str, spatial: dict, coeff: dict) -> tuple:
    folder = run.CACHE/key
    file = run.OUT/"cells"/(key+".json")
    check(sha(file)==signature,"Changed trajectory file")
    data = read(file)
    cross_check(data,spatial)
    reference = run.physical.baseline(key,meta)
    check(data["origins"]==old["origins"]==reference["starts"],"Mismatched previous observations")
    x,goal,private,history = replay.reconstruct(archive,data["origins"])
    stats,limit = base.checked_input(reference,scale,history)
    check(np.array_equal(stats,data["scale"]) and limit==data["limit"],"Physical unit mismatch")
    models,_,readers = nets
    inputs = fit.retrieve(folder/"initial.npz",data["initial"])
    direct,masks = patch.vision.verify(model,processor,scale,x,goal,history,data["call"],inputs,
                                       readers.readers,run.STAGES)
    results,residuals = {},{}
    command = slope = 0.
    for prefix in run.PREFIXES:
        receipt = data["prefixes"][prefix]
        after = fit.retrieve(folder/("after_"+prefix+".npz"),receipt["after"])
        proposal = fit.retrieve(folder/("first_"+prefix+".npz"),receipt["first"])
        prior = old["arms"][prefix]
        run.prefix_check(inputs,data["call"],proposal,after,prior)
        signed = prior["receipt"]
        checker = adjoint.Checker(prefix,models,proposal,signed)
        issued = replay.verify_plan(model,checker,SimpleNamespace(projector=False,intervention=prefix),
                                    processor,scale,x,goal,history,signed["calls"][0],proposal["first"])
        check(len(checker.diagnostics)==1,"Missing derivative record")
        slope = max(slope,checker.diagnostics[0].get("derivative_error",0.))
        if prefix=="frozen":
            check(np.array_equal(direct,issued),"Incorrect first Direct")
        calls,slots = receipt["calls"],after["slots"]
        check(calls[0]==data["call"] and len(calls)==1+bool(len(slots)),"Unexpected second observation")
        common = None
        for key_arm,(kind,enabled) in run.METHODS.items():
            if kind!=prefix:
                continue
            item = results[key_arm] = fit.retrieve(folder/(key_arm+".npz"),data["arms"][key_arm])
            images,residuals[key_arm] = patch.delivery(private,meta["draw"],pool,issued,after,item)
            if key_arm=="frozen":
                run.physical.check_baseline(reference,dict(calls=calls),dict(item,slots=slots,prefix=after["prefix"]))
            if len(slots):
                past = issued[slots,-5:].copy()
                if common is None:
                    nominal,err = patch.vision.verify(model,processor,scale,images,goal[slots],past,
                                                      calls[1],after,readers.readers,run.STAGES)
                    masks = max(masks,err)
                    common = images
                check(np.array_equal(images,common),"Nonidentical second images after same first plan")
                gap,_ = patch.validate_plan(after,"late" if enabled else "off",past,nominal,
                                            item["plan"],coeff,{},limit)
                command = max(command,gap)
    return episode_rows(meta,data["origins"],results,residuals),dict(slope=slope,plan=command,moments=masks)


def paired(x: np.ndarray, y: np.ndarray) -> dict:
    check(x.shape==y.shape and x.ndim==2 and x.shape[0]==3 and x.shape[1]>0
          and np.isin(x,(0,1)).all() and np.isin(y,(0,1)).all(),"Invalid paired hits")
    delta = x.astype(int)-y.astype(int)
    return dict(saved=int((delta>0).sum()),lost=int((delta<0).sum()),net=int(delta.sum()),
                weights=delta.sum(1).tolist(),effect=replay.contrast(delta))


def summary(rows: list) -> dict:
    table = {ref:{k:replay.paired(rows,k,ref) for k in run.METHODS} for ref in ("frozen",PRIMARY)}
    ordered = sorted(rows,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    def outcomes(key):
        return np.array([r["arms"][key]["success"] for r in ordered],dtype=int).reshape(3,600)
    values = {k:outcomes(k) for k in run.METHODS}
    table["primary_minus"] = {k:paired(values[PRIMARY],v) for k,v in values.items()}
    table["late_minus_unchanged"] = {k:dict(**paired(values[k+"_late"],values[k]),
        changed=sum(r["arms"][k+"_late"]["late_change"]>0 for r in rows)) for k in run.PREFIXES}
    table["interaction"] = replay.contrast(values[PRIMARY]-values["adjoint_ring"]
                                            -values["frozen_late"]+values["frozen"])
    return table


def goals(scores: dict) -> dict:
    check(set(scores)==set(run.physical.PANELS),"Missing comparison")
    def positive(names):
        return all(panel["primary_minus"][k]["net"]>0 for k in names for panel in scores.values())
    return dict(combined=positive(("frozen","frozen_late","adjoint_ring")),
                ordered=positive(("adjoint_frozen_late","adjoint_reset_late","adjoint_swap_late",
                                  "adjoint_commuting_late")),
                alternatives=positive(("adjoint_gru_late","adjoint_last_late","adjoint_linear_late")))


@torch.no_grad()
def audit(verify: bool,workers: int) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = run.e1.bind_gpu()
    cv2.setNumThreads(1)
    table = base.observer.frames.groups()
    spec = run.design(table,gpu)
    file = run.OUT/"receipts.json"
    receipts = read(file)
    prior = read(run.previous.OUT/"receipts.json")
    spatial = read(base.OUT/"receipts.json")
    check(receipts["design"]==sha(run.OUT/"design.json") and read(run.OUT/"design.json")==spec
          and 1<=workers<=8 and len(receipts["cells"])==36
          and set(receipts["cells"])==set(prior["cells"])==set(spatial["cells"]), "Invalid submissions")
    inventory,_,_ = run.previous.forecast.training()
    scales = base.observer.cached.scaling(None,table)
    _,processor = fit.tokens.preprocess()
    coeff = base.motion.inputs()["coefficients"]
    cases,checks = {k:[] for k in run.physical.PANELS},{}
    with h5py.File(run.clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for w in TRAIN:
            model = fit.checkpoint(w,inventory["weights"][str(w)])
            nets = run.controllers(w,gpu)
            frozen = run.fingerprints(model,nets)
            for key in sorted(receipts["cells"]):
                m = table[key]
                if m["weight"]!=w:
                    continue
                panel = m["panel"]
                path = base.OUT/"cells"/(key+".json")
                check(sha(path)==spatial["cells"][key],"Changed spatial calibration")
                entries,checks[key] = cell(model,processor,scales[panel],nets,archive,pool,key,m,
                    prior["cells"][key],receipts["cells"][key],read(path),coeff)
                cases[panel].extend(entries)
                print("Rebuilt staged controls",key,flush=True)
            check(run.fingerprints(model,nets)==frozen,"Changed frozen weights")
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
    check(spec==run.design(base.observer.frames.groups(),gpu) and read(file)==receipts,"Changed experiment")
    report = {k:summary(v) for k,v in cases.items()}
    run.clips.save(OUT,dict(receipts=sha(file),primary=PRIMARY,records=cases,checks=checks,
                           summary=report,goals=goals(report)),verify)
    print("Verified staged controls independently",len(checks),len(run.METHODS),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    audit(args.verify,args.workers)
