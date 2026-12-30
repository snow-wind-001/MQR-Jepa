"""Run native PushT plans with or without learned object and pusher corrections.

A changes the estimated pusher endpoint. B moves the approach path with the
same terminal pusher prediction, keeping the nominal JEPA trajectory fixed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_gradient as gradient
from analysis.mqr_jepa_intact_audit import TRAIN,check,read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_patch_control as base
from mqr.jepa import contact_path as cp

study,sha,fit = gradient.study,base.sha,base.fit
scene,physical,observer = base.scene,base.physical,base.observer
OUT,CACHE = study.OUT/"control",study.CACHE/"control"
MODES = gradient.METHODS
PRIMARY = "ring"
STAGES = ("late",)
# Tuple of first- and second-solve rules. Only identical first plans share an observation.
BRANCHES = {"frozen":("off","off"),"actuator":("a","a"),"object":("b","b"),
            **{k:(k,k) for k in MODES},"opposite":("opposite","opposite"),
            "reverse":("reverse","reverse"),"first":("ring","a"),"second":("a","ring")}
PREFIXES = tuple(dict.fromkeys(a for a,_ in BRANCHES.values()))
PROTOCOL = ROOT/"analysis/mqr_jepa_object_control_protocol.md"


@dataclass(frozen=True)
class Networks:
    actuator: base.Models
    readers: dict[str,cp.od.ObjectDynamics]


def design(table: dict,gpu: str) -> dict:
    config = base.design(table,gpu)
    files = (Path(__file__),PROTOCOL,gradient.OUT,ROOT/"analysis/mqr_jepa_object_control.py",
             ROOT/"test_mqr_jepa_object_control.py",ROOT/"test_mqr_jepa_object_control_audit.py",
             ROOT/"analysis/mqr_jepa_patch_cross.py",base.OUT/"paired_observer.json")
    config.update(primary=PRIMARY,arms=list(BRANCHES),methods={k:list(v) for k,v in BRANCHES.items()},
                  estimators={k:list(v) for k,v in MODES.items()},stages=list(STAGES),
                  controls=["actuator","frozen"],precision={**config["precision"],"derivative":"float64"},
                  code={**config["code"],**study.design()["code"],**gradient.version(),
                        **{str(p.relative_to(ROOT)):sha(p) for p in files}})
    return config


def networks(w: int,gpu: str) -> Networks:
    check(read(gradient.OUT)["design"]==gradient.version(),"Contact derivative not verified")
    book = study.records(gpu)
    return Networks(base.networks(w,gpu),{k:study.restore(w,k,book).double() for k in cp.od.MODES})


def hashes(model,nets: Networks) -> list:
    return base.fingerprints(model,nets.actuator)+[fit.hashes(v) for v in nets.readers.values()]


def estimator(branch: str) -> str | None:
    if branch in ("off","a"):
        return None
    if branch in ("b","opposite","reverse"):
        return "ring"
    check(branch in MODES,"Unknown object proposal")
    return branch


def proposal(nets: Networks,fields: dict,previous: np.ndarray,nominal: np.ndarray,calibrated: np.ndarray,
             scale: float,name: str,device: str) -> tuple:
    """Return the constrained physical B and an auditable local linearization."""
    mode,intervention = MODES[name]
    def tensor(a):
        return torch.as_tensor(a,device=device)
    z,path = tensor(fields["start"]),tensor(fields["path"])
    dz = cp.od.increments(z,path)
    u = tensor(nominal)
    info = cp.linearize(nets.readers[mode],tensor(fields["cls_late"]),tensor(fields["goal_cls_late"]),
                        tensor(previous[:,-1]),u,z,dz,nets.actuator.pair,scale,intervention)
    step = cp.adjust(info,u,tensor(calibrated),scale)
    log = {k:v.cpu().numpy() for k,v in {**info._asdict(),**step._asdict()}.items()}
    check(all(np.isfinite(x).all() for x in log.values()),"Nonfinite contact proposal")
    return step.command,log


@torch.inference_mode()
def plans(nets: Networks,fields: dict,previous: np.ndarray,nominal: np.ndarray,limit: float,
          choices: tuple,device: str) -> tuple:
    """All alternatives start from one upstream plan and use an identical residual budget."""
    check(len(previous)==len(nominal)>0 and len(set(choices))==len(choices)>0,
          "Empty control or repeated mode")
    a = base.commands(nets.actuator,fields,previous,nominal,"late",limit,device)
    prepared,record,results = {},dict(nominal=nominal,adjusted=a),{}
    for key in choices:
        name = estimator(key)
        if name is None:
            results[key] = nominal if key=="off" else a
        else:
            if name not in prepared:
                prepared[name],raw = proposal(nets,fields,previous,nominal,a,limit,name,device)
                record.update({name+"_"+k:v for k,v in raw.items()})
            direction = key if key in ("opposite","reverse") else "keep"
            original = torch.as_tensor(nominal if key=="b" else a,device=device)
            results[key] = cp.combine(original,prepared[name],direction).cpu().numpy()
        record["plan_"+key] = results[key]
    return results,record


def persist(key: str,tag: str,data: dict,pilot: bool,verify: bool) -> dict:
    return {} if pilot else fit.retain(CACHE/key/(tag+".npz"),data,verify)


def cell(model,processor,scale,nets: Networks,archive,pool,key: str,meta: dict,
         pilot: bool,verify: bool) -> dict:
    row = physical.baseline(key,meta)
    x,goal,private,previous = physical.camera.inputs(archive,row["starts"])
    stats,limit = base.checked_input(row,scale,previous)
    first,call = scene.observe(model,processor,scale,x,goal,previous,nets.actuator.readers,STAGES)
    nominal = inverse_transform(first["commands"],stats)
    initial,steps = plans(nets,first,previous,nominal,limit,PREFIXES,fit.DEVICE)
    receipt = dict(origins=row["starts"],scale=stats.tolist(),limit=limit,call=call,groups={},arms={},
                   first=persist(key,"initial",{**first,**steps},pilot,verify))
    for name,issued in initial.items():
        branches = {k:y for k,(x0,y) in BRANCHES.items() if x0==name}
        stage,slots,prefix = base.active(private,meta["draw"],issued,pool)
        after = dict(slots=slots,prefix=prefix)
        calls = [call]
        if len(slots):
            y = np.stack([stage[i][3] for i in slots])
            history = issued[slots,-5:].copy()
            second,current = scene.observe(model,processor,scale,y,goal[slots],history,nets.actuator.readers,STAGES)
            calls.append(current)
            prior = inverse_transform(second["commands"],stats)
            choices = tuple(dict.fromkeys(branches.values()))
            future,diagnostic = plans(nets,second,history,prior,limit,choices,fit.DEVICE)
            after.update(second)
            after.update(diagnostic)
        receipt["groups"][name] = dict(calls=calls,arrays=persist(key,"after_"+name,after,pilot,verify))
        for arm,mode in branches.items():
            plan = future[mode] if len(slots) else np.empty_like(issued[:0])
            branch = observer.continue_from(private,meta["draw"],issued,plan,stage,slots,pool)
            if arm=="frozen":
                physical.check_baseline(row,dict(calls=calls),dict(branch,slots=slots,prefix=prefix))
            receipt["arms"][arm] = persist(key,arm,branch,pilot,verify)
    check(set(receipt["arms"])==set(BRANCHES) and receipt["arms"]["dream"]==receipt["arms"]["actuator"],
          "Missing arm or zero-gradient intervention")
    if not pilot:
        study.clips.save(OUT/"cells"/(key+".json"),receipt,verify)
    return receipt


@torch.inference_mode()
def run(verify: bool,pilot: bool,workers: int) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    check(1<=workers<=8,"Invalid worker count")
    gpu = base.e1.bind_gpu()
    table = observer.frames.groups()
    spec = design(table,gpu)
    _,_,inventory = observer.study.inputs()
    _,processor = fit.tokens.preprocess()
    scales = observer.cached.scaling(None,table)
    if not pilot:
        study.clips.save(OUT/"design.json",spec,verify)
    entries = {}
    with h5py.File(study.clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for w in TRAIN:
            trained = inventory["weights"][str(w)]
            model = fit.checkpoint(w,trained)
            nets = networks(w,gpu)
            initial = hashes(model,nets)
            for key,meta in sorted(table.items()):
                if meta["panel"] not in physical.PANELS or meta["weight"]!=w:
                    continue
                check(physical.baseline(key,meta)["checkpoint"]["sha256"]==trained["weights"],"Wrong encoder")
                case = cell(model,processor,scales[meta["panel"]],nets,archive,pool,key,meta,pilot,verify)
                if pilot:
                    print("Verified contact control pilot",len(case["origins"]),len(BRANCHES),flush=True)
                    return
                entries[key] = sha(OUT/"cells"/(key+".json"))
                print("Checked contact controller",key,flush=True)
            check(hashes(model,nets)==initial,"Altered contact network")
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
    check(len(entries)==36 and spec==design(observer.frames.groups(),gpu),"Incomplete contact controls")
    study.clips.save(OUT/"receipts.json",dict(design=sha(OUT/"design.json"),cells=entries),verify)
    print("Verified contact controls",len(entries),len(BRANCHES),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--verify",action="store_true")
    action.add_argument("--pilot",action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot,args.workers)
