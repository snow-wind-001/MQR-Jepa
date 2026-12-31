"""Measure and cross-check compact live memory with the unchanged registered decision."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_marker_cost as cost
from mqr.jepa import marker_state as state

policy, sha, store, sim = cost.policy, cost.sha, cost.policy.fit, cost.policy.sim
OUT = policy.src.OUT/"marker_state"
ORDER = [(mode,implementation) for mode in ("ring","uniform") for implementation in ("original","compact")]


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=("timing",*TASKS),required=True)
    p.add_argument("--verify",action="store_true")
    cfg = p.parse_args()
    return argparse.Namespace(**vars(cfg),pilot=0,nvidia=False)


def sources(args) -> tuple:
    folder, cache, book = cost.control.validated.source(args)
    sample = read(folder/"audit.json")
    check(read(folder/"audit.verified.json")==dict(record=sha(folder/"audit.json"))
          and sample["source"]==sha(folder/"requests.json") and sample["batches"].keys()==book["batches"].keys()
          and len(book["batches"])==48, "Incomplete reference proposals")
    return folder,cache,book


def design(args) -> dict:
    code = (Path(__file__),Path(state.__file__),Path(cost.__file__),Path(cost.control.validated.__file__),
            ROOT/"analysis/mqr_jepa_marker_state.py",ROOT/"test_mqr_jepa_marker_state.py",
            ROOT/"analysis/mqr_jepa_marker_state_protocol.md")
    upstream = cost.design()
    if args.task!="timing":
        folder,_,_ = sources(args)
        upstream = {k:sha(folder/(k+".json")) for k in ("design","requests","audit")}
    return dict(task=args.task, original=upstream, modes=list(state.MarkerState.MODES),
                code={str(k.relative_to(ROOT)):sha(k) for k in code})


def trajectory(z: np.ndarray, y: np.ndarray, u: np.ndarray) -> state.Path:
    return state.Path(*(torch.as_tensor(x,device="cuda:0") for x in (z,y,u)))


def elapsed(start: int) -> int:
    torch.cuda.synchronize()
    return perf_counter_ns()-start


@torch.inference_mode()
def time_group(batch: tuple) -> dict:
    n, sample, history, scale, expected, eligible = batch
    slots = list(range(n))
    paths = [trajectory(sample.start[:,j],sample.predictions[:,j],sample.actions[:,j]) for j in (0,1)]
    raw = policy.src.inverse_transform(sample.actions,scale)
    x,g,y = sample.pixels.transpose(1,0,2,3,4)
    rows = {}
    for turn in range(-cost.WARMUP,cost.RUNS):
        keep = {}
        for mode, tag in (ORDER if turn%2==0 else reversed(ORDER)):
            cls = cost.live.MarkerRuntime if tag=="original" else state.MarkerState
            torch.cuda.synchronize()
            t = perf_counter_ns()
            app = cls(scale,n,mode)
            app.plan(slots,paths[0],history,x,g)
            first = elapsed(t)
            a = app.storage()
            t = perf_counter_ns()
            prefix = [app.send(v,slots) for v in raw[:,0].transpose(1,0,2)]
            fifo = perf_counter_ns()-t
            torch.cuda.synchronize()
            t = perf_counter_ns()
            value = app.plan(slots,paths[1],raw[:,0,-5:],y,g)
            second = elapsed(t)
            t = perf_counter_ns()
            issued = [app.send(v,slots) for v in raw[:,1].transpose(1,0,2)]
            fifo += perf_counter_ns()-t
            out = np.stack(issued,axis=1)
            index = policy.net.MODES.index(mode)
            check(np.array_equal(np.stack(prefix,1),raw[:,0]) and np.array_equal(out,expected[:,index])
                  and np.array_equal(value.eligible.cpu().numpy(),eligible[:,index]), "A queue changed")
            checks = {k:digest(tensor.cpu().numpy()) for k,tensor in value._asdict().items()}
            check(checks==keep.setdefault(mode,checks), "Compact policy differs from retained prefix")
            info = dict(first=a,second=app.storage(),history=digest(history),pixels=digest(sample.pixels),
                        sent=digest(out),diagnostics=checks)
            entry = rows.setdefault(tag+"_"+mode,dict(info=info,ns=[]))
            check(entry["info"]==info, "Nondeterministic compact adapter")
            if turn>=0:
                entry["ns"].append([first,second,fifo])
    return rows


def fields(args):
    """Read the 16-row input plan. Stopped rows are included in the memory budget."""
    import h5py
    import hdf5plugin  # noqa: F401
    src, inputs = policy.src,policy.inputs
    _,cache,reference = sources(args)
    cfg,earlier,book = sim.inputs(args)
    _,images,trace,_,_,_ = inputs.finish.context(args)
    with h5py.File(src.HOME/"datasets"/(TASKS[args.task]+".h5"), "r", swmr=True) as archive:
        batches = inputs.physical.batches(0)
        for (key,_,sl),(item,active,values,_,scale) in zip(batches,policy.cases(args),strict=True):
            record = book["batches"][key]
            first = src.load(earlier,key,record)
            original,target,history = src.visible(archive,cfg["origins"][sl],len(scale[0]))
            check(key==item and digest(original)==record["log"]["pixels"]
                  and digest(target)==record["log"]["target"]
                  and np.array_equal(history,first["history"]), "Changed history or initial images")
            prior = inputs.plan.get(images/(key+".npz"),trace["batches"][key]["arrays"],("stop","success"))
            before = store.retrieve(cache/(key+".npz"),reference["batches"][key])
            check(np.array_equal(before["live"],active) and np.array_equal(active,~prior["success"][:,0])
                  and len(active)==16 and np.all(prior["stop"][active,0]==25), "Changed eligibility")
            yield key, first, original,target,prior["stop"][:,0],before,values,scale


@torch.inference_mode()
def compare(first: dict, x: np.ndarray, g: np.ndarray, stop: np.ndarray, reference: dict,
            values, scale: np.ndarray) -> dict:
    n, width = len(x), scale.shape[1]
    alive = np.flatnonzero(reference["live"]).tolist()
    path = trajectory(first["start"],first["paths"][:,0],first["requests"][:,0])
    u = first["commands"][:,0]
    if alive:
        query = trajectory(values.start[:,1],values.predictions[:,1],values.actions[:,1])
    tests = {}
    for mode in state.MarkerState.MODES:
        app = state.MarkerState(scale,n,mode)
        app.plan(list(range(n)),path,first["history"],x,g)
        result = dict(bytes=app.storage(), first=digest(u))
        for t in range(25):
            slots = np.flatnonzero(stop>t).tolist()
            actual = app.send(u[:,t],slots)
            check(np.array_equal(actual[slots],u[slots,t]), "Changed primary action")
        if alive:
            current = app.plan(alive,query,u[alive,-5:],values.pixels[:,2],g[alive])
            k = policy.net.MODES.index(mode)
            for name, v in current._asdict().items():
                check(np.array_equal(v.cpu().numpy(),reference[name][:,k]), "Different compact field "+name)
            sent = np.full((n,25,width),np.nan,np.float32)
            sent[alive] = reference["nominal"]
            out = np.stack([app.send(sent[:,i],alive)[alive] for i in range(25)],1)
            check(np.array_equal(out,reference["command"][:,k]), "Different second FIFO")
            result.update(second=digest(out), eligible=digest(current.eligible.cpu().numpy()), end=app.storage())
        tests[mode] = result
    return dict(slots=alive, stops=digest(stop), outputs=tests)


def run(args) -> None:
    gpu = store.bind()
    cfg,folder = design(args), OUT/args.task
    sim.save(folder/"design.json",cfg,args.verify)
    if args.task=="timing":
        name = folder/("repeat.json" if args.verify else "first.json")
        check(not name.exists(), "Keep earlier timing data")
        entries = {}
        for task in TASKS:
            entries[task] = {str(b[0]):time_group(b) for b in cost.batches(task)}
            print("Checked live queue timing",task,len(entries[task]),flush=True)
        check(cfg==design(args),"Changed timing inputs")
        sim.save(name,dict(gpu=gpu,source=sha(folder/"design.json"),rows=entries,load=os.getloadavg()),False)
    else:
        groups = {}
        for k,*item in fields(args):
            groups[k] = compare(*item)
            print("Checked compact queue",args.task,k,flush=True)
        check(len(groups)==48 and cfg==design(args),"Incomplete compact panel")
        sim.write(folder/"submitted.json",dict(gpu=gpu,source=sha(folder/"design.json"),rows=groups),args.verify)
    print("Verified compact adapter",args.task,flush=True)


if __name__=="__main__":
    run(options())
