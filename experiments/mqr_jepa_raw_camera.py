"""Replay raw-camera E1 choices, starting from exactly the same executed Direct prefix."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_secant_finish as finish

plan, src, sim, sha = finish.plan, finish.src, finish.sim, finish.sha
NAMES = ("direct","mean_plus","mean_minus","time_plus","time_minus")


def roots(args) -> tuple[Path,Path]:
    if args.pilot:
        folder = src.CACHE/f"raw_camera{args.pilot}"/args.task
        return folder, folder/"cache"
    folder,cache = sim.roots(args)
    return folder/"raw_camera",cache/"raw_camera"


def context(args) -> tuple:
    check(not args.nvidia, "Only the registered Mesa development panel is supported")
    parent = argparse.Namespace(task=args.task,pilot=int(bool(args.pilot)),nvidia=False)
    return finish.context(parent)


def batches(pilot: int) -> list:
    return [b for b in src.batches(bool(pilot)) if pilot or b[0].startswith("diagnostic-")]


def design(args) -> dict:
    cfg,_,_,folder,_,_ = context(args)
    parent = argparse.Namespace(task=args.task,pilot=int(bool(args.pilot)),nvidia=False)
    check(sim.design(parent)==read(sim.roots(parent)[0]/"design.json"),"Changed physical runtime")
    files = (Path(__file__),Path(finish.__file__),Path(plan.__file__),Path(sim.__file__),
             ROOT/"analysis/mqr_jepa_raw_camera.py",ROOT/"analysis/mqr_jepa_secant_completion.py",
             ROOT/"analysis/mqr_jepa_secant_physics.py",ROOT/"analysis/mqr_jepa_raw_feedback_protocol.md",
             ROOT/"test_mqr_jepa_raw_camera.py")
    return dict(task=args.task,pilot=args.pilot,methods=list(NAMES),scale=cfg["scale"],
                origins={k:cfg["origins"][s] for k,_,s in batches(args.pilot)},
                code={str(p.relative_to(ROOT)):sha(p) for p in files},
                plans={name:sha(folder/(name+".json")) for name in ("design","submitted","audit")})


def samples(args, worker: int):
    cfg, first_cache, first, _, cache, book = context(args)
    scale = np.asarray(cfg["scale"])
    for i,(key,w,s) in enumerate(batches(args.pilot)):
        if i%args.workers!=worker:
            continue
        check(cfg["weights"][key]==w,"Initial weight changed")
        fields = (*finish.FIELDS,"restored","frames","stop","success")
        early = plan.get(first_cache/(key+".npz"),first["batches"][key]["arrays"],fields)
        log = book["batches"][key]
        model = plan.get(cache/(key+".npz"),log["arrays"],("requests","commands","active"))
        live = ~early["success"][:,0]
        check(np.array_equal(live,model["active"][:,0]) and
              log["logs"][0]["slots"]==np.flatnonzero(live).tolist() and
              (not live.any() or log["logs"][0]["observed"]==digest(early["frames"][live,0,-1])),
              "Wrong active slots or sensor")
        yield key,s.start,cfg["origins"][s],early,model,scale


def proposals(model: dict, scale: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Form five standardized and physical requests. No future observations are used."""
    live = model["active"][:,0]
    raw = model["requests"][:,0]
    commands = np.zeros((len(raw),5,25,scale.shape[1]),np.float32)
    requests = np.zeros((len(raw),5,*raw.shape[1:]),np.float32)
    if live.any():
        requests[live] = plan.variants(raw[live])
        for i in range(5):
            commands[live,i] = src.inverse_transform(requests[live,i],scale)
    check(np.array_equal(commands[:,0],model["commands"][:,0]) and
          np.array_equal(requests[:,0],raw),"Direct normalization has changed")
    return requests,commands


def replay(env, task: str, f, start: int, origins: list, early: dict, commands: np.ndarray) -> dict:
    """Restore and verify the entire first leg separately before running each live continuation."""
    check(commands.shape==(len(origins),5,25,early["sent"].shape[-1]) and commands.dtype==np.float32
          and np.isfinite(commands).all(), "Invalid continuations")
    output = {k:np.zeros_like(early[k]) for k in finish.FIELDS}
    done = np.repeat(early["success"][:,:1],5,1)
    output.update(success=done.copy(),stop=np.where(done,early["stop"][:,:1],50).astype(np.int16))
    check(not commands[done].any(),"Resuming completed plans")
    for i in np.flatnonzero(~done[:,0]):
        source = int(start+i)
        pair = finish.native.initial(task,f,origins[i])
        for a in range(5):
            finish.native.reset(env,task,pair,97471+source-source%100,source%100)
            check(np.array_equal(sim.snapshot(env,task),early["restored"][i])
                  and early["stop"][i,0]==25,"Invalid physical reset")
            for t,u in enumerate(early["sent"][i,0]):
                success,actual = finish.execute_step(env,task,u)
                check(not success and all(np.array_equal(early[k][i,0,t],v) for k,v in actual.items()),
                      "Common trajectory changed")
            check(np.array_equal(sim.color(env),early["frames"][i,0,-1]),"Invalid raw sensor")
            for t,u in enumerate(commands[i,a]):
                success,actual = finish.execute_step(env,task,u)
                for k,v in actual.items():
                    output[k][i,a,t] = v
                if success:
                    output["success"][i,a] = True
                    output["stop"][i,a] = t+26
                    break
    return output


def worker(item: tuple) -> dict:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401

    cv2.setNumThreads(1)
    args,index = item
    _,cache = roots(args)
    records = {}
    with finish.native.simulator(args.task) as env, \
            sim.paired(env) if args.task=="cube" else nullcontext(), \
            h5py.File(src.HOME/"datasets"/(TASKS[args.task]+".h5"),"r",swmr=True) as f:
        for key,offset,origins,early,model,scale in samples(args,index):
            requests,commands = proposals(model,scale)
            output = replay(env,args.task,f,offset,origins,early,commands)
            arrays = sim.store(cache/(key+".npz"),output,args.verify)
            records[key] = dict(prefix=digest(early["sent"][:,0]),requests=digest(requests),
                                commands=digest(commands),arrays=arrays)
            print("Submitted unmodified-camera candidates",args.task,key,flush=True)
    return records


def collect(args) -> None:
    root,_ = roots(args)
    spec = design(args)
    sim.save(root/"design.json",spec,args.verify)
    entries = sim.parallel(args,worker)
    check(entries.keys()==spec["origins"].keys() and spec==design(args),"Changed phase inputs")
    sim.write(root/"submitted.json",dict(design=sha(root/"design.json"),batches=entries),args.verify)
    print("Verified raw camera controls",args.task,len(entries),flush=True)


if __name__=="__main__":
    collect(sim.options(__doc__))
