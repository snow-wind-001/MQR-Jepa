"""Submit all five relative forecasts before scoring the held-out image moments."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN,check,read
from analysis import mqr_jepa_patch_teacher as masks
from experiments import mqr_jepa_patch_measure as decoded
from experiments import mqr_jepa_object_fit as trained

tape,od,fit = trained.tape,trained.od,trained.fit
OUT,CACHE,sha,clips = trained.OUT,trained.CACHE,trained.sha,trained.clips
BRANCHES = {**{m:(m,"keep") for m in od.MODES},**{"ring_"+k:("ring",k) for k in od.METHODS[1:]},
            "wrong":("ring","keep"),"idle":("ring","keep")}


def design() -> dict:
    files = (Path(__file__),OUT/"training.json",OUT/"training_check.json",decoded.OUT,Path(decoded.__file__),
             ROOT/"analysis/mqr_jepa_object_reference.py",ROOT/"analysis/mqr_jepa_object_predictions.py",
             ROOT/"test_mqr_jepa_object_reference.py",ROOT/"test_mqr_jepa_object_predictions.py",
             ROOT/"analysis/mqr_jepa_patch_measure.py",ROOT/"analysis/mqr_jepa_predictor_content.py",
             ROOT/"analysis/mqr_jepa_object_fit.py",ROOT/"analysis/mqr_jepa_observer_reference.py",
             ROOT/"experiments/mqr_jepa_spatial_input.py",ROOT/"mqr/jepa/region_masks.py")
    return dict(arms={k:list(v) for k,v in BRANCHES.items()},training=trained.design(),
                code={str(p.relative_to(ROOT)):sha(p) for p in files})


def decoded_initial(w: int,receipt: dict) -> np.ndarray:
    """Re-extract local features from the saved binary masks. No pose-probe predictions."""
    from experiments.mqr_jepa_spatial_input import extract

    values = []
    for k in tape.keys("evaluation"):
        tag = "late_union_own"
        signed = receipt["records"][str(w)][k][tag]
        bits = clips.load(decoded.filename(w,k,tag),signed)
        for row in bits:
            data = masks.decode(row[1:6])
            values.append(np.stack([extract(x) for x in data]))
    result = np.stack(values)
    check(result.shape==(371,5,2,9) and np.isfinite(result).all(),"Incorrect initial views")
    return result


def causal_arrays(moments: torch.Tensor,u: torch.Tensor,z: torch.Tensor,imagined: torch.Tensor,
                  motion: od.Motion) -> tuple:
    """Use only the five initial measurements with their corresponding 25 issued commands."""
    n = len(u)
    check(moments.shape==(n,5,2,9) and u.shape==(n,50,2) and imagined.shape==(n,5,5,192)
          and z.shape==(n,5,192),"Different window time stamps")
    a = moments.flatten(0,1)
    action = u.unfold(1,25,5).transpose(2,3)[:,1:6].reshape(-1,25,2)
    prev = u[:,4:25:5].reshape(-1,2)
    geometry = od.geometry(od.trajectory(a,prev,action,motion))
    ok = od.observed(a)
    start = z.flatten(0,1)
    hidden = od.increments(start,imagined.flatten(0,1))
    return torch.where(ok[:,None,None],geometry,0.).float(),start,hidden,ok


def mismatched(hidden: torch.Tensor) -> torch.Tensor:
    """Transfer only the imagined differences to the next origin, retaining window time."""
    check(hidden.shape[1:]==(5,192) and len(hidden)%5==0 and len(hidden)>=10,"Expected five windows per origin")
    return hidden.reshape(-1,5,5,192).roll(1,0).reshape_as(hidden)


@torch.inference_mode()
def propose(networks: dict,features: tuple,idle: torch.Tensor) -> dict:
    geom,z,dz,ok = features
    check(idle.shape==dz.shape and ok.shape==(len(dz),),"Incorrect intervention size")
    values = {"valid":ok.cpu().numpy()}
    for name,(m,k) in BRANCHES.items():
        source = idle if name=="idle" else mismatched(dz) if name=="wrong" else dz
        pred = networks[m](geom,source,k,z)
        for field,v in (("pose",pred.pose),("states",pred.state),("code",pred.q)):
            check(torch.isfinite(v).all(),"Nonfinite object forecast")
            values[name+"_"+field] = v.cpu().numpy()
    return values


def path(w: int,view: str) -> Path:
    check(view in ("teacher","decoded"),"Unknown initial input")
    return CACHE/f"{w}-{view}.npz"


def run(verify: bool,pilot: bool) -> None:
    import cv2
    from analysis import mqr_jepa_patch_measure as scored

    cv2.setNumThreads(1)
    gpu = fit.bind()
    book = trained.records(gpu)
    source = tape.inventory()
    raw = scored.inventory()
    check(raw["gpu"]==source["gpu"]==gpu,"Different GPU")
    spec = design()
    report = dict(design=spec,gpu=gpu,records={})
    for w in TRAIN:
        models = {name:trained.restore(w,name,book) for name in od.MODES}
        before = [fit.hashes(x) for x in models.values()]
        part = "fit" if pilot else "evaluation"
        images,u,z,forecast = trained.episode_arrays(w,part,source,pilot)
        inp = {"teacher":images[:,1:6]}
        if not pilot:
            inp["decoded"] = decoded_initial(w,raw)
            zero = np.concatenate([tape.counterfactual(w,k,source) for k in tape.keys(part)])
        else:
            zero = forecast.copy()
        row = report["records"][str(w)] = {}
        for view,xy in inp.items():
            geo,z0,dz,ok = causal_arrays(*(torch.as_tensor(a,device=fit.DEVICE)
                                          for a in (xy,u,z,forecast)),trained.response())
            idle = od.increments(z0,torch.as_tensor(zero,device=fit.DEVICE).flatten(0,1))
            terms = propose(models,(geo,z0,dz,ok),idle)
            if pilot:
                print("Verified relative submission pilot",w,len(BRANCHES),flush=True)
                return
            row[view] = fit.retain(path(w,view),terms,verify)
            print("Submitted relative forecasts",w,view,flush=True)
        check(before==[fit.hashes(x) for x in models.values()],"Changed object model")
    check(design()==spec,"Changed prediction design")
    clips.save(OUT/"predictions.json",report,verify)
    print("Verified object submissions",len(TRAIN),len(BRANCHES),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot)
