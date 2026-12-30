"""Execute the committed 50-step branches, reproducing the actual live prefix before each suffix."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_secant_completion as plan

sim, src, sha = plan.sim, plan.src, plan.sha
native = sim.native
FRAMES = (30, 40, 50)
FIELDS = ("position", "raw", "effective", "clipped", "inner", "sent")
PILOT = 3


def roots(args) -> tuple[Path, Path]:
    if args.pilot:
        root = src.CACHE/f"finish{args.pilot}"/args.task/("nvidia" if args.nvidia else "mesa")
        return root, root/"cache"
    folder, cache = sim.roots(args)
    return folder/"finish", cache/"finish"


def context(args) -> tuple:
    """Authenticate both committed stages, without depending on any learned decision."""
    opts = argparse.Namespace(**vars(args))
    opts.pilot = PILOT if args.pilot else 0
    folder, cache = plan.roots(opts)
    spec = plan.design(opts)
    record = read(folder/"submitted.json")
    audit = read(folder/"audit.json")
    check(read(folder/"design.json")==spec and record["design"]==sha(folder/"design.json")
          and audit["submitted"]==sha(folder/"submitted.json")
          and spec["keys"].keys()==record["batches"].keys()==audit["batches"].keys(),
          "Unverified second plan")
    if not args.pilot:
        for label in ("submitted", "audit"):
            check(read(folder/(label+".verified.json"))==dict(record=sha(folder/(label+".json"))),
                  "Single-pass replan")
    cfg, _, _, _, first, book = plan.context(opts)
    return cfg, first, book, folder, cache, record


def design(args) -> dict:
    cfg, _, _, folder, _, _ = context(args)
    parent = argparse.Namespace(**vars(args))
    parent.pilot = int(bool(args.pilot))
    check(sim.design(parent)==read(sim.roots(parent)[0]/"design.json"),"Runtime differs from prefix")
    files = [Path(__file__), Path(plan.__file__), Path(sim.__file__), ROOT/"analysis/mqr_jepa_secant_finish.py",
             ROOT/"analysis/mqr_jepa_secant_physics.py", ROOT/"test_mqr_jepa_secant_finish.py",
             ROOT/"analysis/mqr_jepa_secant_completion_protocol.md"]
    return dict(task=args.task, nvidia=args.nvidia, pilot=args.pilot, frames=list(FRAMES),
                arms=list(plan.ARMS), prefix=list(plan.PREFIX), weights=cfg["weights"],
                code={str(f.relative_to(ROOT)):sha(f) for f in files},
                plans={k:sha(folder/(k+".json")) for k in ("design","submitted","audit")})


def allocate(first: dict, commands: np.ndarray) -> dict:
    """Pre-fill prefix hits. Inactive tail positions and images are never sampled."""
    n = len(commands)
    live = plan.active(first["success"],first["stop"])
    check(commands.shape==(n,10,25,first["sent"].shape[-1]) and live.shape==commands.shape[:2]
          and commands.dtype==np.float32 and np.isfinite(commands).all() and not commands[~live].any(),
          "Invalid live plans")
    out = {k:np.zeros((n,10,*first[k].shape[2:]),first[k].dtype) for k in FIELDS}
    live_stop = np.where(live,50,first["stop"][:,plan.PREFIX])
    out.update(success=~live, active=live, stop=live_stop.astype(np.int16),
               replay=np.full(live.shape,-1,np.int8),
               frames=np.zeros((n,10,len(FRAMES),224,224,3),np.uint8))
    return out


def execute_step(env, task: str, command: np.ndarray) -> tuple[bool, dict]:
    clipped = sim.constrained(env, command) if task=="cube" else np.zeros(4,bool)
    if task=="reacher":
        time = env.env.physics.data.time
    obs, _, hit, truncated, _ = env.step(command.copy())
    check(not truncated, "Unexpected timeout before native first hit")
    raw, act = sim.effective(env, task, command)
    inner = 1
    if task=="reacher":
        inner = round((env.env.physics.data.time-time)/env.env.control_timestep())
        check(inner==2 or (inner==1 and hit), "Non-native action repeat")
    return bool(hit), dict(position=native.coordinates(env,task,obs), sent=command, clipped=clipped,
                           raw=raw, effective=act, inner=inner)


def run_one(env, task: str, pair: tuple, source: int, first: dict, commands: np.ndarray,
            out: dict, row: int, arm: int) -> None:
    """Re-establish the recorded trajectory rather than transplanting a t25 position."""
    j = plan.PREFIX[arm]
    native.reset(env,task,pair,97471+source-source%100,source%100)
    check(np.array_equal(sim.snapshot(env,task),first["restored"][row])
          and first["stop"][row,j]==25 and not first["success"][row,j], "Wrong prefix origin")
    for t,u in enumerate(first["sent"][row,j]):
        hit, state = execute_step(env,task,u)
        check(not hit and all(np.array_equal(first[k][row,j,t],v) for k,v in state.items()),
              "Replayed different prefix dynamics")
    check(np.array_equal(sim.color(env),first["frames"][row,j,-1]),"Different replan image")
    for t,u in enumerate(commands[row,arm],26):
        hit, state = execute_step(env,task,u)
        for k,v in state.items():
            out[k][row,arm,t-26] = v
        if t in FRAMES:
            out["frames"][row,arm,FRAMES.index(t)] = sim.color(env)
        if hit:
            out["success"][row,arm] = True
            out["stop"][row,arm] = t
            break


def unique(first: dict, commands: np.ndarray, live: np.ndarray, row: int) -> np.ndarray:
    """Deduplicate only bitwise identical 50-command plans from the same restored origin."""
    seen, mapping = {}, np.full(10,-1,np.int8)
    for a in np.flatnonzero(live[row]):
        key = (first["sent"][row,plan.PREFIX[a]].tobytes(), commands[row,a].tobytes())
        mapping[a] = seen.setdefault(key,a)
    return mapping


def simulate(env, task: str, archive, offset: int, starts: list, first: dict,
             commands: np.ndarray) -> dict:
    out = allocate(first,commands)
    for i,origin in enumerate(starts):
        pair = native.initial(task, archive, origin)
        replay = unique(first,commands,out["active"],i)
        out["replay"][i] = replay
        for a,b in enumerate(replay):
            if b<0:
                continue
            if b==a:
                run_one(env,task,pair,offset+i,first,commands,out,i,a)
            else:
                for k in (*FIELDS,"success","stop","frames"):
                    out[k][i,a] = out[k][i,b]
    out["present"] = out["stop"][...,None]>=np.asarray(FRAMES)
    return out


def batches(args, worker: int):
    """Use signed plans and per-branch sent commands, never the unissued part of the prior."""
    cfg, first_cache, book, _, cache, record = context(args)
    for j,(key,_,sl) in enumerate(src.batches(bool(args.pilot))):
        if j%args.workers!=worker:
            continue
        sig = book["batches"][key]["arrays"]
        first = plan.get(first_cache/(key+".npz"),sig,tuple(sig))
        solved = plan.get(cache/(key+".npz"),record["batches"][key]["arrays"],("commands","active"))
        check(np.array_equal(plan.active(first["success"],first["stop"]),solved["active"]),
              "Plan tried to resume a stopped actor")
        yield key, sl.start, cfg["origins"][sl], first, solved["commands"]


def producer(item: tuple) -> dict:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401

    cv2.setNumThreads(1)
    args, worker = item
    _, target = roots(args)
    result = {}
    with native.simulator(args.task) as env, sim.paired(env) if args.task=="cube" else nullcontext(), \
            h5py.File(src.HOME/"datasets"/(TASKS[args.task]+".h5"),"r",swmr=True) as f:
        for key,offset,starts,first,commands in batches(args,worker):
            rows = simulate(env,args.task,f,offset,starts,first,commands)
            arrays = sim.store(target/(key+".npz"),rows,args.verify)
            result[key] = dict(prefix=digest(first["sent"]),commands=digest(commands),arrays=arrays)
            print("Submitted continuation",args.task,key,flush=True)
    return result


def collect(args) -> None:
    root,_ = roots(args)
    spec = design(args)
    sim.save(root/"design.json",spec,args.verify)
    records = sim.parallel(args,producer)
    check(records.keys()==spec["weights"].keys() and spec==design(args),"Missing native tails")
    sim.write(root/"submitted.json",dict(design=sha(root/"design.json"),batches=records),args.verify)
    print("Verified native continuation",args.task,len(records),flush=True)


if __name__=="__main__":
    collect(sim.options(__doc__))
