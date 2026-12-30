"""Execute each distinct no-search suffix, preserving the actual raw-camera Direct prefix."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_marker_response as validated
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_marker_response as policy

fit,src,sim,sha = policy.fit,policy.src,policy.sim,policy.sha
inputs = policy.inputs
physical,finish,plan = inputs.physical,inputs.finish,inputs.plan
NAMES = policy.NAMES
FIELDS = ("success","stop",*finish.FIELDS)


def roots(args) -> tuple[Path,Path]:
    check(not args.nvidia,"This study has only the registered Mesa input and execution panel")
    if args.pilot:
        folder = src.CACHE/f"marker_control{args.pilot}"/args.task
        return folder,folder/"cache"
    folder,cache = policy.roots(args)
    return folder/"control",cache/"control"


def upstream(args) -> tuple:
    opts = inputs.upstream(args)
    path,cache,requests = validated.source(opts)
    verified = read(path/"audit.json")
    check(verified["source"]==sha(path/"requests.json")
          and verified["batches"].keys()==requests["batches"].keys()
          and (args.pilot or read(path/"audit.verified.json")==dict(record=sha(path/"audit.json"))),
          "Unverified command stream")
    return cache,requests,sha(path/"audit.json"),inputs.parent.parents(opts)


def design(args) -> dict:
    _,requests,sign,data = upstream(args)
    files = (Path(__file__),Path(validated.__file__),Path(policy.__file__),Path(physical.__file__),
             Path(finish.__file__),ROOT/"analysis/mqr_jepa_raw_camera.py",
             ROOT/"analysis/mqr_jepa_marker_control.py",ROOT/"test_mqr_jepa_marker_control.py",
             ROOT/"analysis/mqr_jepa_marker_response_protocol.md",ROOT/"analysis/mqr_jepa_marker_diagnostics.md")
    return dict(task=args.task,pilot=args.pilot,proposals=requests["design"],audit=sign,reference=data.refs,
                origins={k:data.cfg["origins"][s] for k,w,s in physical.batches(args.pilot)},
                names=list(NAMES),code={str(p.relative_to(ROOT)):sha(p) for p in files})


def samples(args, index: int):
    cache,requests,_,data = upstream(args)
    opts = inputs.upstream(args)
    opts.workers = args.workers
    for key,start,origins,early,plans,scale in physical.samples(opts,index):
        record = fit.retrieve(cache/(key+".npz"),requests["batches"][key])
        active = plans["active"][:,0]
        cmd = np.zeros((len(active),len(NAMES),25,scale.shape[1]),np.float32)
        cmd[:,0] = plans["commands"][:,0]
        check(np.array_equal(record["live"],active) and not cmd[~active].any(),"Changed live set")
        if active.any():
            check(np.array_equal(record["nominal"],cmd[active,0]),"Different release proposal")
            cmd[active,1:] = record["command"]
        base = plan.get(data.cache/(key+".npz"),data.physical["batches"][key]["arrays"],(*FIELDS,"frames"))
        yield key,start,origins,early,cmd,record,{k:x[:,0] for k,x in base.items()}


def mapping(commands: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Index the earliest identical complete request within each row, excluding inactive rows."""
    if (active.shape!=(len(commands),) or active.dtype!=np.bool_ or commands.ndim!=4
            or commands.shape[1:3]!=(len(NAMES),25) or commands.dtype!=np.float32
            or not np.isfinite(commands).all() or commands[~active].any()):
        raise ValueError("Misaligned no-search commands")
    result = np.full(commands.shape[:2],-1,np.int16)
    for i in np.flatnonzero(active):
        groups = {}
        for j,cmd in enumerate(commands[i]):
            result[i,j] = groups.setdefault(cmd.tobytes(),j)
    return result


def replay(env,task: str,f,start: int,origins: list,early: dict,cmd: np.ndarray,base: dict) -> dict:
    active = ~early["success"][:,0]
    ids = mapping(cmd,active)
    check(np.all((base["stop"]>25)==active) and np.all(base["success"][~active])
          and np.array_equal(base["stop"][~active],early["stop"][~active,0]),"Inconsistent stopping")
    result = {k:np.repeat(base[k][:,None],len(NAMES),1) for k in FIELDS}
    result["mapping"] = ids
    for i in np.flatnonzero(active):
        pair = finish.native.initial(task,f,origins[i])
        slot = start+int(i)
        for j in range(1,len(NAMES)):
            parent = ids[i,j]
            if parent!=j:
                for k in FIELDS:
                    result[k][i,j] = result[k][i,parent]
                continue
            finish.native.reset(env,task,pair,97471+slot-slot%100,slot%100)
            check(np.array_equal(sim.snapshot(env,task),early["restored"][i]),"Different restored system")
            for t,u in enumerate(early["sent"][i,0]):
                win,detail = finish.execute_step(env,task,u)
                check(not win and all(np.array_equal(early[k][i,0,t],v) for k,v in detail.items()),
                      "Prefix re-execution mismatch")
            check(np.array_equal(sim.color(env),early["frames"][i,0,-1]),"Different replan frame")
            for k in finish.FIELDS:
                result[k][i,j].fill(0)
            for t,u in enumerate(cmd[i,j]):
                win,detail = finish.execute_step(env,task,u)
                for k,v in detail.items():
                    result[k][i,j,t] = v
                if win:
                    break
            result["success"][i,j],result["stop"][i,j] = win,26+t
    return result


def worker(item: tuple) -> dict:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401

    cv2.setNumThreads(1)
    args,index = item
    _,cache = roots(args)
    rows = {}
    with finish.native.simulator(args.task) as env, \
            sim.paired(env) if args.task=="cube" else nullcontext(), \
            h5py.File(src.HOME/"datasets"/(TASKS[args.task]+".h5"),"r",swmr=True) as f:
        for key,start,origins,early,cmd,record,base in samples(args,index):
            output = replay(env,args.task,f,start,origins,early,cmd,base)
            rows[key] = dict(commands=digest(cmd),prefix=digest(early["sent"][:,0]),
                             arrays=sim.store(cache/(key+".npz"),output,args.verify))
            print("Submitted calibrated actuation",args.task,key,flush=True)
    return rows


def collect(args) -> None:
    folder,_ = roots(args)
    spec = design(args)
    sim.save(folder/"design.json",spec,args.verify)
    entries = sim.parallel(args,worker)
    check(entries.keys()==spec["origins"].keys() and spec==design(args),"Altered physical panel")
    sim.write(folder/"submitted.json",dict(design=sha(folder/"design.json"),batches=entries),args.verify)
    print("Verified calibrated continuations",args.task,len(entries),flush=True)


if __name__=="__main__":
    collect(sim.options(__doc__))
