"""Matched native TwoRoom closed-loop plans for the two-frame residual observers."""
from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_control as ctl
from experiments import mqr_jepa_window_dev as dev

archive, seal, mem = dev.archive, dev.seal, dev.mem
PRIMARY = ("base","frozen_roll","window_native")
MECHANISM = ("gru","sum","parallel","last","off","reset","swap","no_update","mix_ring","mix_gru")
NAMES = ("ring",)+PRIMARY+MECHANISM


def paths(pilot: int) -> tuple:
    return dev.source.paths(pilot,"control")


def design(pilot: int, gpu: str) -> dict:
    trial = int(bool(pilot))
    props, _, _ = dev.dependencies(trial,gpu)
    p, _ = dev.paths(trial)
    record, result = signed(p/"submitted.json"),signed(p/"audit.json")
    check(read(p/"design.json")==props and record["design"]==sha(p/"design.json")
          and result["submission"]==sha(p/"submitted.json") and (trial or result["advance"])
          and result["rows"]==(32 if trial else 200),"Forecast check did not pass")
    old = ctl.design(trial,gpu)
    refs = (Path(__file__), Path(ctl.__file__), Path(dev.__file__), ROOT/"analysis/mqr_jepa_window_control.py",
            ROOT/"analysis/mqr_jepa_window_control_protocol.md", ROOT/"analysis/mqr_jepa_erasure_effects.py",
            ROOT/"test_mqr_jepa_window_control.py", ROOT/"analysis/mqr_jepa_erasure_control.py",
            ROOT/"analysis/mqr_jepa_window_residual.py")
    return dict(pilot=pilot, gpu=gpu, split=props["split"], n=2 if pilot else 200,
                weights=props["seeds"], names=list(NAMES), planning=old["solver"],
                seed=ctl.SEED, forecast=sha(p/"audit.json"), partition=old["partition"],
                code={str(p.relative_to(ROOT)):sha(p) for p in refs})


def lineage(name: str) -> tuple[str,str]:
    if name not in NAMES:
        raise ValueError("Unregistered planning arm")
    return ("base","window") if name=="window_native" else (name,"frozen")


def extend(history: mem.Prefix, slots: np.ndarray, measured: np.ndarray, pixels: torch.Tensor,
           erased: torch.Tensor) -> mem.Prefix:
    if (not len(slots) or not np.array_equal(slots,np.unique(slots)) or slots.dtype.kind not in "iu"
            or slots[0]<0 or slots[-1]>=len(history.images) or measured.shape!=(len(slots),5,5,2)
            or pixels.shape!=(len(slots),5,192) or not torch.equal(pixels,erased.expand_as(pixels))
            or not np.isfinite(measured).all()):
        raise ValueError("Only executed and still blinded histories may be advanced")
    indices = torch.as_tensor(slots,device=pixels.device)
    u = torch.as_tensor(measured,device=pixels.device)
    return mem.Prefix(torch.cat((history.images[indices],pixels),1),
                      torch.cat((history.blocks[indices],u),1))


def context(cfg: dict, seed: int) -> tuple:
    spec,hidden,views,obs,_ = ctl.load(cfg,seed)
    trial = int(bool(cfg["pilot"]))
    nets = {k:dev.train.restore(seed,trial,k) for k in dev.wm.ARMS}
    p,c = dev.paths(trial)
    key = f"s{seed}-l10"
    item = signed(p/"submitted.json")["items"][key]
    pre = archive.retrieve(c/(key+".npz"),item["arrays"])
    view = views[False]
    check(item["inputs"]==[digest(x.cpu().numpy()) for x in view.past], "Different initial prefix")
    return spec, hidden, view, obs, nets, item["weights"], pre


def estimate(name: str, obs, nets: dict, weights: dict, history: mem.Prefix) -> torch.Tensor:
    """Do not give the observer the goal, subsequent controls or physical provenance."""
    kind,_ = lineage(name)
    if kind=="frozen_roll":
        return obs(kind,history)
    if kind=="base":
        return obs("window_roll",history)
    if kind.startswith("mix_"):
        old = kind[4:]
        base = obs("window_roll",history)
        return base+weights[old]*(obs(old,history)-base)
    tr = dev.trajectory(obs.window,history)
    return (nets[kind](tr) if kind in nets else nets["ring"](tr,kind))[:,-1].contiguous()


def cell(name: str, seed: int, cfg: dict, inputs: tuple, planner, env, f) -> dict:
    spec,hidden,view,obs,nets,weights,expected = inputs
    n = cfg["n"]
    scale = np.asarray(spec["scale"])
    current = estimate(name,obs,nets,weights,view.past)
    check(np.array_equal(current.cpu().numpy(),expected[lineage(name)[0]]),"Changed signed estimate")
    first = ctl.solve(planner,seed,np.arange(n),0,current[:n],view.goal[:n],scale)
    slots,blank = ctl.observe(env,f,spec["origins"][:n],first.request,False,obs.frozen,obs.empty,hidden)
    applied = ctl.measured(first.request[slots],scale)
    if len(slots):
        live = extend(view.past,slots,applied,blank,obs.empty)
        updated = estimate(name,obs,nets,weights,live)
    else:
        updated = current[:0]
    goals = view.goal[torch.as_tensor(slots,device=view.goal.device)]
    second = ctl.solve(planner,seed,slots,1,updated,goals,scale)
    return dict(**first.pack("first"),**second.pack("second"),slots=slots,applied=applied,
                observed=blank.cpu().numpy(),goal=view.goal[:n].cpu().numpy())


@torch.inference_mode()
def main() -> None:
    args,gpu = ctl.options(),ctl.data.setup()
    cfg = design(args.pilot,gpu)
    folder,cache = paths(args.pilot)
    seal(folder/"design.json",cfg,False)
    inputs = context(cfg,args.seed)
    planners = {}
    with h5py.File(ctl.data.DB,"r",swmr=True) as f, ctl.native.simulator("tworoom") as env:
        for name in NAMES:
            if args.resume and ctl.complete(folder,cache,name,args.seed,args.verify):
                continue
            key = f"s{args.seed}-{name}"
            cost = lineage(name)[1]
            if cost not in planners:
                planners[cost] = ctl.cem.Planner(getattr(inputs[3],cost))
            start = perf_counter()
            x = cell(name,args.seed,cfg,inputs,planners[cost],env,f)
            sig = archive.retain(cache/(key+".npz"),x,args.verify)
            check(cfg==design(args.pilot,gpu), "Changed observer registration")
            seal(folder/"plans"/(key+".json"),dict(name=name,seed=args.seed,design=sha(folder/"design.json"),
                 arrays=sig),args.verify)
            print("Submitted control",key,round(perf_counter()-start,1),"s",flush=True)


if __name__=="__main__":
    main()
