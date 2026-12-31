"""Frozen LeWM CEM in native TwoRoom with paired erased observation histories."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_lewm_cem as reference
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_forecast as er
from mqr.jepa import erasure_inference as infer
from mqr.jepa import erasure_memory as mem
from mqr.jepa import lewm_cem as cem

data, fit, native = er.data, er.fit, er.data.room.native
OUT, CACHE = data.OUT/"control", data.CACHE/"control"
NAMES = ("ring","integral","add","parallel","gru","uncoupled","reverse","sum","online",
         "last","blank","frozen_roll","visible","window_common","window_short","window_roll")
PRIMARY = ("frozen_roll","window_roll")
MECHANISMS = tuple(k for k in NAMES if k not in PRIMARY+("ring","visible"))
SEED = 730411


def options(aggregate: bool = False) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    if not aggregate:
        p.add_argument("--seed", type=int, choices=fit.SEEDS, required=True)
        p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    if args.pilot<0 or (args.pilot and not aggregate and args.seed!=0):
        p.error("Invalid wiring trial")
    return args


def folders(pilot: int) -> tuple:
    if pilot:
        root = CACHE/f"pilot{pilot}"
        return root,root/"arrays"
    return OUT,CACHE


def policy(name: str) -> tuple[str,str]:
    """Sensor and imagined-dynamics assignments are separate interventions."""
    check(name in NAMES,"Unknown policy")
    return ("window_roll" if name=="window_common" else name,
            "window" if name in ("window_short","window_roll") else "frozen")


def design(pilot: int, gpu: str) -> dict:
    trial = int(bool(pilot))
    forecast = er.folders(trial)[0]
    evidence = signed(forecast/"audit.json")
    spec = er.manifest(trial,gpu)
    check(evidence["submission"]==sha(forecast/"submitted.json") and
          signed(forecast/"submitted.json")["design"]==sha(forecast/"design.json") and
          read(forecast/"design.json")==spec, "Unverified forecasts")
    n = 2 if pilot else (200 if evidence["advance"] else 40)
    check(evidence["rows"]>=n and (pilot or evidence["rows"]==200), "Undersized forecast panel")
    solver = data.CACHE/"planner1"
    receipt = signed(solver/"audit.json")
    cfg = read(solver/"design.json")
    check(receipt["design"]==sha(solver/"design.json") and len(receipt["items"])==12
          and cfg["releases"]==reference.libs() and cfg["gpu"]==gpu
          and all(sha(ROOT/k)==h for k,h in cfg["src"].items()), "Unverified CEM")
    refs = [Path(__file__),ROOT/"analysis/mqr_jepa_erasure_control.py",
            ROOT/"analysis/mqr_jepa_erasure_effects.py",ROOT/"analysis/mqr_jepa_erasure_control_protocol.md",
            ROOT/"test_mqr_jepa_erasure_control.py",Path(native.__file__),ROOT/"analysis/mqr_jepa_intact_guarded.py"]
    return dict(pilot=pilot, gpu=gpu, n=n, names=list(NAMES), primary=list(PRIMARY), span=10,
                seed=SEED, split=spec["split"], models=spec["models"], partition=spec["sources"],
                forecast=sha(forecast/"audit.json"), solver=sha(solver/"audit.json"),
                code={str(p.relative_to(ROOT)):sha(p) for p in refs})


def noise_seed(weight: int, slot: int, stage: int) -> int:
    check(weight in fit.SEEDS and 0<=slot<200 and stage in (0,1), "Invalid noise request")
    return SEED + 1000*weight + 2*int(slot) + stage


def initial_input(sensors: infer.Observers, name: str, view: mem.PlannerView) -> torch.Tensor:
    """At the first solve the goal is used only by CEM, never by the observer."""
    sensor,_ = policy(name)
    if sensor=="visible":
        return view.past.images[:,-1].clone()
    return sensors(sensor,view.past)


def measured(first: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Represent executed, per-axis saturated requests using the same scaler as the archive."""
    check(first.shape[1:]==(25,2) and first.dtype==np.float32 and np.isfinite(first).all()
          and scale.shape==(2,2) and (scale[1]>0).all(),"Invalid actuator record")
    u = np.clip(first,-1.,1.)
    u -= scale[0]
    u /= scale[1]
    return u.reshape(len(u),5,5,2)


def advance(sensors: infer.Observers, name: str, past: mem.Prefix, slots: np.ndarray,
            history: np.ndarray, observations: torch.Tensor) -> torch.Tensor:
    """No second observation on stopped slots. No future requests in the extended prefix."""
    check(observations.shape==(len(slots),5,192) and history.shape==(len(slots),5,5,2)
          and np.array_equal(slots,np.unique(slots)) and len(slots)>0
          and min(slots)>=0 and max(slots)<len(past.images),"Unmatched second observations")
    if name=="visible":
        return observations[:,-1].clone()
    u = torch.as_tensor(history,device=past.blocks.device)
    rows = torch.as_tensor(slots,device=past.images.device)
    live = mem.Prefix(torch.cat((past.images[rows],observations),1),torch.cat((past.blocks[rows],u),1))
    return sensors(policy(name)[0],live)


@dataclass(frozen=True)
class Issued:
    """Archive of both the normalized CEM result and the request sent to the simulator."""
    current: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    cost: np.ndarray
    request: np.ndarray

    def pack(self, key: str) -> dict:
        return {key+"_"+k:v for k,v in vars(self).items()}


def solve(planner: cem.Planner, weight: int, slots: np.ndarray, stage: int,
          current: torch.Tensor, goals: torch.Tensor, scale: np.ndarray) -> Issued:
    check(current.shape==goals.shape==(len(slots),192), "Missing observation or goal")
    plans = [planner.solve(z,g,noise_seed(weight,i,stage))
             for i,z,g in zip(slots,current,goals,strict=True)]
    if plans:
        mean,std,cost = [torch.stack(group).cpu().numpy() for group in zip(*plans)]
    else:
        mean = np.empty((0,5,10),np.float32)
        std, cost = mean.copy(),np.empty((0,),np.float32)
    check(np.isfinite(mean).all() and np.isfinite(cost).all() and np.isfinite(std).all()
          and (std>=0).all(), "Nonfinite CEM plans")
    commands = inverse_transform(mean,scale) if plans else np.empty((0,25,2),np.float32)
    return Issued(current.cpu().numpy(),mean,std,cost,commands)


def observe(env, f, origins: list, requests: np.ndarray, visible: bool,
            model, blank: torch.Tensor, blank_hash: str) -> tuple:
    """Run the first 25 commands. Return only live slots and their actual camera histories."""
    slots,raw = [],[]
    for i,(pair,action) in enumerate(zip(origins,requests,strict=True)):
        native.reset(env,"tworoom",native.initial("tworoom",f,pair),11,i)
        frames = []
        for step,u in enumerate(action,1):
            _,_,hit,timeout,_ = env.step(u.copy())
            check(not timeout,"Native truncation in first stage")
            if hit:
                break
            if step%5==0:
                rgb = env.render().copy() if visible else data.erased(env)
                if not visible:
                    check(digest(rgb)==blank_hash,"State visible in an erased replan")
                frames.append(rgb)
        else:
            check(len(frames)==5,"Missing in-view motion")
            slots.append(i)
            if visible:
                raw.extend(frames)
    if raw:
        result = np.concatenate([data.encode(model,np.stack(raw[j:j+data.BATCH]))
                                 for j in range(0,len(raw),data.BATCH)])
        obs = torch.from_numpy(result).to(blank.device).view(len(slots),5,192)
    else:
        obs = blank.expand(len(slots),5,-1).clone()
    return np.array(slots,np.int64),obs


def run_cell(name: str, seed: int, view: mem.PlannerView, expected: np.ndarray|None, n: int,
             sensors: infer.Observers, planner: cem.Planner, env, f, spec: dict, hidden: str) -> dict:
    scale = np.asarray(spec["scale"])
    current = initial_input(sensors,name,view)
    if expected is not None:
        check(np.array_equal(current.cpu().numpy(),expected),"Changed pre-submitted decision code")
    first = solve(planner, seed, np.arange(n), 0,current[:n],view.goal[:n],scale)
    slots,obs = observe(env,f,spec["origins"][:n],first.request,name=="visible",
                        sensors.frozen,sensors.empty,hidden)
    live = measured(first.request[slots],scale)
    after = advance(sensors,name,view.past,slots,live,obs) if len(slots) else current[:0]
    goals = view.goal[torch.as_tensor(slots,device=view.goal.device)]
    second = solve(planner,seed,slots,1,after,goals,scale)
    return {**first.pack("first"), **second.pack("second"),"slots":slots,
            "observed":obs.cpu().numpy(),"applied":live,"goal":view.goal[:n].cpu().numpy()}


def load(cfg: dict, seed: int) -> tuple:
    trial = int(bool(cfg["pilot"]))
    spec,a = fit.source(cfg["split"],cfg["gpu"])
    data_folder = data.folders(cfg["split"],3 if trial else 0)[0]
    hidden = signed(data_folder/"audit.json")["hidden"]
    z,u,empty,stats = er.inputs(a,spec)
    views = {v:mem.planner_view(z,u,empty,10,visible=v) for v in (True,False)}
    models = er.observers(seed,trial,stats,empty)
    folder,cache = er.folders(trial)
    key = f"s{seed}-l10"
    evidence = signed(folder/"submitted.json")["items"][key]
    expected = fit.archive.retrieve(cache/(key+".npz"),evidence["arrays"])
    return spec,hidden,views,models,expected


def complete(folder: Path, cache: Path, name: str, seed: int, verify: bool) -> bool:
    key = f"s{seed}-{name}"
    path = folder/"plans"/(key+".json")
    if verify and not path.with_suffix(".verified.json").is_file():
        return False
    if not path.is_file():
        return False
    item = signed(path) if verify else read(path)
    check(item["design"]==sha(folder/"design.json") and item["name"]==name and item["seed"]==seed,
          "Invalid partial plan")
    fit.archive.retrieve(cache/(key+".npz"),item["arrays"])
    return True


@torch.inference_mode()
def main() -> None:
    args = options()
    gpu = data.setup()
    cfg = design(args.pilot,gpu)
    folder,cache = folders(args.pilot)
    fit.seal(folder/"design.json",cfg,False)
    spec,hidden,views,models,expected = load(cfg,args.seed)
    planners = {}
    with h5py.File(data.DB,"r",swmr=True) as f,native.simulator("tworoom") as env:
        for name in NAMES:
            key = f"s{args.seed}-{name}"
            if args.resume and complete(folder,cache,name,args.seed,args.verify):
                continue
            start = perf_counter()
            sensor,cost = policy(name)
            if cost not in planners:
                planners[cost] = cem.Planner(getattr(models,cost))
            calls = run_cell(name,args.seed,views[name=="visible"],expected.get(sensor),cfg["n"],
                             models,planners[cost],env,f,spec,hidden)
            sig = fit.archive.retain(cache/(key+".npz"),calls,args.verify)
            check(cfg==design(args.pilot,gpu),"Control study changed")
            fit.seal(folder/"plans"/(key+".json"),dict(design=sha(folder/"design.json"),
                     name=name,seed=args.seed,arrays=sig),args.verify)
            print("Submitted erased control",key,round(perf_counter()-start,1),"s",flush=True)


if __name__=="__main__":
    main()
