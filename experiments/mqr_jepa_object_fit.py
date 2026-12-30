"""Fit object displacement readers on the declared image/action sources only."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_object_windows as tape
from experiments import mqr_jepa_patch_motion as motion
from mqr.jepa import object_dynamics as od

OUT,CACHE,fit,clips,sha = tape.OUT,tape.CACHE,tape.fit,tape.clips,tape.sha
BATCH,EPOCHS,SEED,SHUFFLE = 256,12,232049,73229


class Samples(NamedTuple):
    path: torch.Tensor
    dz: torch.Tensor
    target: torch.Tensor
    valid: torch.Tensor
    initial: torch.Tensor
    z0: torch.Tensor

    def select(self,indices: torch.Tensor) -> Samples:
        return Samples(*(v.index_select(0,indices) for v in self))


def design() -> dict:
    files = (Path(__file__),Path(od.__file__),ROOT/"mqr/jepa/zero_fusion.py",tape.PROTOCOL,
             OUT/"windows.json",motion.OUT/"fit.json",ROOT/"test_mqr_jepa_object_dynamics.py",
             ROOT/"test_mqr_jepa_object_fit.py")
    return dict(modes=list(od.MODES),epochs=EPOCHS,batch=BATCH,seed=SEED,shuffle=SHUFFLE,
                lr=.002,decay=.001,clip=1.,beta=.25,
                code={**tape.version(),**motion.version(),**{str(p.relative_to(ROOT)):sha(p) for p in files}})


def response() -> od.Motion:
    return od.Motion(*motion.inputs()["coefficients"]["boundary"])


def windows(moments: torch.Tensor,commands: torch.Tensor,start: torch.Tensor,rollouts: torch.Tensor,
            actuator: od.Motion) -> Samples:
    """Source-major index j denotes t=5+5*j, j in [0,4]. Only y uses later measured images."""
    n = len(moments)
    check(moments.shape==(n,11,2,9) and commands.shape==(n,50,2) and start.shape==(n,5,192)
          and rollouts.shape==(n,5,5,192),"Window input shape mismatch")
    x = moments[:,1:6].reshape(-1,2,9)
    future = torch.stack([moments[:,i+1:i+6] for i in range(1,6)],1).reshape(-1,5,2,9)
    before = commands[:,4:25:5].reshape(-1,2)
    current = torch.stack([commands[:,i:i+25] for i in range(5,26,5)],1).reshape(-1,25,2)
    p = od.geometry(od.trajectory(x,before,current,actuator))
    truth,valid = od.target(x,future)
    initial = od.observed(x)
    hidden = od.increments(start.reshape(-1,192),rollouts.reshape(-1,5,192))
    return Samples(torch.where(initial[:,None,None],p,0.).float(),hidden.float(),truth.float(),valid,initial,
                   start.reshape(-1,192).float())


def episode_arrays(w: int,part: str,book: dict,pilot: bool=False) -> tuple:
    cfg,raw,tokens = tape.old.inputs()
    teacher = read(motion.rgb.OUT/"measurements.json")
    check(part in tape.PARTS and (not pilot or part=="fit")
          and teacher["source"]==sha(motion.rgb.OUT/"design.json"), "Unsupported input group")
    mean,std = (np.asarray(cfg["normalization"][k]) for k in ("mean","std"))
    rows = []
    for key in tape.keys(part):
        z,u = tape.source(w,key,raw,tokens["weights"][str(w)])
        x = clips.load(motion.rgb.CACHE/(key+".npy"),teacher["samples"][key])
        imagined = tape.restore(w,key,book,z,u)
        rows.append((x[:,:,:2],u.reshape(-1,50,2).astype(float)*std+mean,z[:,1:6],imagined))
        if pilot and len(rows)==2:
            break
    arrays = tuple(np.concatenate(records) for records in zip(*rows,strict=True))
    n = 128 if pilot else tape.data.PARTS[part]
    check(all(len(a)==n and np.isfinite(a).all() for a in arrays), "Incomplete episode tensor")
    return arrays


def samples(w: int,part: str,book: dict,pilot: bool=False) -> Samples:
    arrays = episode_arrays(w,part,book,pilot)
    return windows(*(torch.from_numpy(v).to(fit.DEVICE) for v in arrays),response())


def create(weight: int,mode: str,rms: float,device: str) -> od.ObjectDynamics:
    torch.manual_seed(SEED+weight)
    return od.ObjectDynamics(mode,rms).to(device)


def batches(initial: torch.Tensor,valid: torch.Tensor,w: int,pilot: bool) -> list[torch.Tensor]:
    """The same visible windows in the same order for all fitted modes."""
    active = torch.nonzero(initial.cpu()&valid.cpu().any(1)).flatten()
    check(len(active)>0 and len(valid)==len(initial),"No targets")
    rand = torch.Generator().manual_seed(SHUFFLE+w)
    plan = [a for _ in range(1 if pilot else EPOCHS)
            for a in active[torch.randperm(len(active),generator=rand)].split(BATCH)]
    return plan


def update(model: od.ObjectDynamics,batch: Samples,optimizer,first: bool) -> dict:
    optimizer.zero_grad(set_to_none=True)
    y = model(batch.path,batch.dz,start=batch.z0).pose
    before = digest(y.detach().cpu().numpy())
    if first:
        check(not y.any(),"Initial moving output")
    loss = od.objective(y,batch.target,batch.valid)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    optimizer.step()
    return dict(submitted=before,loss=float(loss.detach()),norm=float(norm))


def name(w: int,mode: str) -> str:
    check(w in TRAIN and mode in od.MODES,"Unknown trained reader")
    return f"{w}-{mode}"


def train(mode: str,w: int,group: Samples,rms: float,steps: list,verify: bool,pilot: bool) -> dict:
    model = create(w,mode,rms,fit.DEVICE)
    start = fit.hashes(model)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001,foreach=False)
    records = []
    for i,idx in enumerate(steps):
        b = group.select(idx.to(fit.DEVICE))
        records.append(update(model,b,optimizer,i==0))
    final = fit.hashes(model)
    if not pilot:
        check(fit.retain(CACHE/"weights"/(name(w,mode)+".npz"),fit.state(model),verify)==final,
              "Changed object reader checkpoint")
    check(final["output.weight"]!=start["output.weight"] and final["initial"]==start["initial"]
          and final["rms"]==start["rms"] and final["angle.weight"]!=start["angle.weight"],
          "No object learning or changed constants")
    return dict(mode=mode,weight=w,rms=rms,initial=start,final=final,trace=records,
                parameters=sum(t.numel() for t in model.parameters()))


def records(gpu: str) -> dict:
    book = read(OUT/"training.json")
    check(book["gpu"]==gpu and book["design"]==design() and set(book["panels"])==set(map(str,TRAIN))
          and all(set(p["fits"])==set(od.MODES) for p in book["panels"].values()),
          "Missing or altered object predictor")
    return book


def parameters(w: int,mode: str,book: dict) -> tuple:
    receipt = OUT/"fits"/(name(w,mode)+".json")
    check(sha(receipt)==book["panels"][str(w)]["fits"][mode],"Changed fit record")
    item = read(receipt)
    check(item["weight"]==w and item["mode"]==mode,"Wrong model record")
    return item,fit.retrieve(CACHE/"weights"/(name(w,mode)+".npz"),item["final"])


def restore(w: int,mode: str,book: dict) -> od.ObjectDynamics:
    item,arrays = parameters(w,mode,book)
    result = create(w,mode,item["rms"],fit.DEVICE)
    result.load_state_dict({k:torch.from_numpy(v) for k,v in arrays.items()})
    check(fit.hashes(result)==item["final"],"Wrong frozen parameters")
    return result.eval().requires_grad_(False)


def run(verify: bool,pilot: bool) -> None:
    gpu = fit.bind()
    source = tape.inventory()
    check(gpu==source["gpu"]==motion.inputs()["gpu"],"Train on physical GPU 0")
    report = dict(design=design(),gpu=gpu,panels={})
    for w in TRAIN:
        x = samples(w,"fit",source,pilot)
        steps = batches(x.initial,x.valid,w,pilot)
        ok = x.initial & x.valid.any(1)
        # Accumulate one chunk at a time to avoid a second full double-precision tape on GPU.
        sums = [a.double().square().sum() for a in x.dz[ok].split(1024)]
        rms = float((torch.stack(sums).sum()/(int(ok.sum())*5*192)).sqrt())
        static = float(x.z0[ok].double().square().mean().sqrt())
        row = report["panels"][str(w)] = dict(rms=rms,static=static,sources=len(ok)//5,visible=int(ok.sum()),
            mask=digest(ok.cpu().numpy()),batch=digest(torch.cat(steps).numpy()),fits={})
        previous = None
        for mode in od.MODES:
            record = train(mode,w,x,static if mode=="static" else rms,steps,verify,pilot)
            shared = {k:v for k,v in record["initial"].items() if k not in ("initial","rms")
                      and not k.startswith("cell.")}
            check(previous is None or previous==shared, "Mismatched initial layers")
            previous = shared
            if not pilot:
                path = OUT/"fits"/(name(w,mode)+".json")
                clips.save(path,record,verify)
                row["fits"][mode] = sha(path)
            print("Checked relative object fit",w,mode,flush=True)
        if pilot:
            print("Verified object learning pilot",w,len(od.MODES),flush=True)
            return
        del x
        gc.collect()
        torch.cuda.empty_cache()
    check(report["design"]==design(),"Training inputs changed")
    clips.save(OUT/"training.json",report,verify)
    print("Verified object training",len(TRAIN),len(od.MODES),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--pilot",action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot)
