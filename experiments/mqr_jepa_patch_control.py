"""Paired native PushT rollouts with a camera-plane actuator correction."""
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
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_patch_motion as motion
from experiments import mqr_jepa_spatial_input as scene

observer,fit,rp = scene.observer,scene.fit,scene.rp
physical,clips,e1,sha = observer.physical,observer.clips,observer.e1,motion.sha
OUT,CACHE = motion.OUT/"control",motion.CACHE/"control"
PRIMARY = "late_both"
# Each key in the first position denotes a separately executed 25-step prefix.
BRANCHES = dict(frozen=("off","off"), bypass=("off","off"),
                late_both=("late","late"), late_first=("late","off"),
                late_second=("off","late"), early_both=("early","early"),
                random_both=("random","random"), late_sum=("sum","sum"),
                late_reverse=("reverse","reverse"), fixed_joint=("off","joint"))
PREFIXES = tuple(dict.fromkeys(x for x,_ in BRANCHES.values()))


@dataclass(frozen=True)
class Models:
    pair: motion.pm.Motion
    total: motion.pm.Motion
    readers: scene.Heads
    coordinates: observer.ao.Coordinates


def design(table: dict,gpu: str) -> dict:
    common = physical.design(table,read(clips.OUT/"clips.json")["windows"],gpu)
    files = (Path(__file__),ROOT/"analysis/mqr_jepa_patch_control.py",ROOT/"test_mqr_jepa_patch_control.py",
             Path(scene.__file__),ROOT/"analysis/mqr_jepa_spatial_input.py",Path(scene.trained.__file__),
             ROOT/"test_mqr_jepa_spatial_input.py",Path(observer.__file__),ROOT/"analysis/mqr_jepa_observer_control.py",
             motion.OUT/"fit.json",scene.trained.OUT/"decoders.json",observer.study.OUT/"training.json",
             ROOT/"analysis/mqr_jepa_predictor_control.py",Path(scene.region_masks.__file__))
    common.update(primary=PRIMARY,arms=list(BRANCHES),methods={k:list(v) for k,v in BRANCHES.items()},
                  precision=dict(matmul=bool(torch.backends.cuda.matmul.allow_tf32),
                                 cudnn=bool(torch.backends.cudnn.allow_tf32)),
                  code={**common["code"],**motion.version(),**observer.cached.provenance(),
                        **observer.study.versions(),**{str(p.relative_to(ROOT)):sha(p) for p in files}})
    return common


def networks(w: int,gpu: str) -> Models:
    readout = motion.inputs()
    coeff = readout["coefficients"]
    study = observer.study.records()
    check(readout["gpu"]==gpu==study["gpu"], "Unexpected fit location")
    c = observer.study.restore(w,"basis",study["weights"][str(w)]["basis"])
    return Models(motion.pm.Motion(*coeff["boundary"]), motion.pm.Motion(coeff["total"][0],0.),
                  scene.heads(w,scene.trained.records(gpu)),c)


def translate(views: dict,stage: str) -> tuple:
    """Camera displacement and visible pair. No object pose, color or reward input."""
    check(stage in rp.STAGES,"Unknown patch view")
    p = views["cls_"+stage][:,0]
    q = views["goal_cls_"+stage][:,0]
    check(p.shape==q.shape and p.shape[1:]==(9,), "Malformed local visual features")
    return q[:,:2]-p[:,:2],(p[:,7]>0)&(q[:,7]>0)


@torch.inference_mode()
def commands(nets: Models,views: dict,previous: np.ndarray,nominal: np.ndarray,
             mode: str,limit: float,device: str) -> np.ndarray:
    check(nominal.shape==(len(previous),25,2) and previous.shape[1:]==(5,2)
          and previous.dtype==nominal.dtype==np.float32 and np.isfinite(nominal).all(),"Bad action history")
    if mode=="off":
        return nominal.copy()
    def tensor(x):
        return torch.as_tensor(x,device=device)
    if mode=="joint":
        c = nets.coordinates
        x = c.represent(tensor(views["start"]),tensor(views["cls"]))
        g = c.represent(tensor(views["goal"]),tensor(views["goal_cls"]))
        return observer.ao.revise(tensor(nominal),(g-x)@c.joint,c.std,limit).cpu().numpy()
    stage = "late" if mode in ("sum","reverse") else mode
    diff,valid = translate(views,stage)
    response = nets.total if mode=="sum" else nets.pair
    x,_,_ = response.revise(tensor(previous[:,-1]).double(),tensor(nominal).double(),
                            tensor(diff).double(),tensor(valid),limit,reverse=mode=="reverse")
    return x.float().cpu().numpy()


def active(private: list,draw: int,first: np.ndarray,pool) -> tuple:
    work = [(s,draw+i,first[i]) for i,s in enumerate(private)]
    stage = list(pool.map(physical.simulate,work,chunksize=3))
    check(len(stage)==len(first) and all((r[3] is None)==r[1] for r in stage),"Spurious replan image")
    slots = np.array([i for i,r in enumerate(stage) if not r[1]],dtype=np.int64)
    prefix = np.stack([r[2] for r in stage],axis=1)
    return stage,slots,prefix


def persistence(key: str,name: str,items: dict,pilot: bool,verify: bool) -> dict:
    return {} if pilot else fit.retain(CACHE/key/(name+".npz"),items,verify)


def checked_input(original: dict,scaler,history: np.ndarray) -> tuple[np.ndarray,float]:
    stats = np.stack([scaler.mean_,scaler.scale_])
    check(digest(history)==original["trace"]["initial_history_sha256"]
          and digest(stats)==original["trace"]["action_statistics_sha256"], "Changed source or normalizer")
    return stats,float(np.sqrt(np.square(stats[1]).mean()))


def cell(model,processor,scaler,nets: Models,archive,pool,key: str,meta: dict,pilot: bool,verify: bool) -> dict:
    """Cache only identical native inputs. Each distinct prefix receives its own live RGB."""
    row = physical.baseline(key,meta)
    x,goal,private,previous = physical.camera.inputs(archive,row["starts"])
    stats,limit = checked_input(row,scaler,previous)
    first,call = scene.observe(model,processor,scaler,x,goal,previous,nets.readers,rp.STAGES)
    nominal = inverse_transform(first["commands"],stats)
    plans = {k:commands(nets,first,previous,nominal,k,limit,fit.DEVICE) for k in PREFIXES}
    before = dict(first,**{"plan_"+k:v for k,v in plans.items()})
    record = dict(origins=row["starts"],scale=stats.tolist(),limit=limit,call=call,groups={},arms={},
                  first=persistence(key,"initial",before,pilot,verify))
    for name,issued in plans.items():
        methods = {a:r for a,(k,r) in BRANCHES.items() if k==name}
        stage,slots,prefix = active(private,meta["draw"],issued,pool)
        group = dict(slots=slots,prefix=prefix)
        calls = [call]
        if len(slots):
            observed = np.stack([stage[i][3] for i in slots])
            past = issued[slots,-5:].copy()
            second,next_call = scene.observe(model,processor,scaler,observed,goal[slots],past,nets.readers,rp.STAGES)
            calls.append(next_call)
            group.update(second)
            base = inverse_transform(second["commands"],stats)
        record["groups"][name] = dict(calls=calls,arrays=persistence(key,"after_"+name,group,pilot,verify))
        for arm,mode in methods.items():
            plan = (commands(nets,second,past,base,mode,limit,fit.DEVICE) if len(slots)
                    else np.empty_like(issued[:0]))
            result = observer.continue_from(private,meta["draw"],issued,plan,stage,slots,pool)
            if arm in ("frozen","bypass"):
                physical.check_baseline(row,dict(calls=calls),dict(result,slots=slots,prefix=prefix))
            record["arms"][arm] = persistence(key,arm,result,pilot,verify)
    check(set(record["arms"])==set(BRANCHES) and record["arms"]["frozen"]==record["arms"]["bypass"],
          "Missing or changed baseline")
    if not pilot:
        clips.save(OUT/"cells"/(key+".json"),record,verify)
    return record


def fingerprints(model,net: Models) -> list:
    return [fit.hashes(x) for x in (model,net.coordinates,*net.readers.networks.values())]


@torch.inference_mode()
def run(verify: bool,pilot: bool,workers: int) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    check(1<=workers<=8,"Invalid worker count")
    gpu = e1.bind_gpu()
    table = observer.frames.groups()
    spec = design(table,gpu)
    _,_,inventory = observer.study.inputs()
    _,processor = fit.tokens.preprocess()
    scales = observer.cached.scaling(None,table)
    if not pilot:
        clips.save(OUT/"design.json",spec,verify)
    entries = {}
    with h5py.File(clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for w in TRAIN:
            trained = inventory["weights"][str(w)]
            model = fit.checkpoint(w,trained)
            nets = networks(w,gpu)
            initial = fingerprints(model,nets)
            for k,m in sorted(table.items()):
                if m["panel"] not in physical.PANELS or m["weight"]!=w:
                    continue
                check(physical.baseline(k,m)["checkpoint"]["sha256"]==trained["weights"],"Wrong encoder")
                result = cell(model,processor,scales[m["panel"]],nets,archive,pool,k,m,pilot,verify)
                if pilot:
                    print("Verified spatial controller pilot",len(result["origins"]),len(BRANCHES),flush=True)
                    return
                entries[k] = sha(OUT/"cells"/(k+".json"))
                print("Checked spatial controller",k,flush=True)
            check(fingerprints(model,nets)==initial,"Changed parameters during inference")
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
    check(len(entries)==36 and spec==design(observer.frames.groups(),gpu),"Incomplete spatial controls")
    clips.save(OUT/"receipts.json",dict(design=sha(OUT/"design.json"),cells=entries),verify)
    print("Verified spatial controls",len(entries),len(BRANCHES),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--verify",action="store_true")
    group.add_argument("--pilot",action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot,args.workers)
