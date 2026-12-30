"""Commit 25-step continuations for the actual active slots of each native first plan."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_secant_images as visual
from mqr.jepa import reacher_control as sensor

src, sim, sha = visual.initial, visual.physics, visual.sha
ARMS = (*src.ARMS, "local", "local_mean_plus", "local_mean_minus", "local_path_plus", "local_path_minus")
PREFIX = (0, 1, 2, 3, 4, 0, 0, 0, 0, 0)
SOLVES = (0, 1, 2, 3, 4, 5, 5, 5, 5, 5)
STAGES = (5, 15, 25)


def roots(args) -> tuple[Path, Path]:
    if args.pilot:
        p = src.CACHE/f"completion{args.pilot}"/args.task/("nvidia" if args.nvidia else "mesa")
        return p, p/"cache"
    folder, cache = sim.roots(args)
    return folder/"completion", cache/"completion"


def context(args) -> tuple:
    opts = argparse.Namespace(**vars(args))
    opts.pilot = int(bool(args.pilot))
    return visual.context(opts)


def design(args) -> dict:
    cfg,_,_,folder,_,_ = context(args)
    files = [Path(__file__), Path(src.__file__), Path(sim.__file__), Path(sensor.__file__),
             Path(visual.__file__), ROOT/"analysis/mqr_jepa_secant_completion_protocol.md",
             ROOT/"analysis/mqr_jepa_secant_completion.py", ROOT/"test_mqr_jepa_secant_completion.py",
             ROOT/"analysis/mqr_jepa_secant_inputs.py", ROOT/"analysis/mqr_jepa_temporal_replan.py"]
    return dict(task=args.task, nvidia=args.nvidia, pilot=args.pilot, device="cpu", torch=str(torch.__version__),
                keys=cfg["weights"], code={str(f.relative_to(ROOT)):sha(f) for f in files},
                parents={k:sha(folder/(k+".json")) for k in ("design", "submitted", "audit")},
                arms=list(ARMS), prefix=list(PREFIX), solve=list(SOLVES), steps=list(STAGES))


def get(path: Path, signatures: dict, fields: tuple) -> dict:
    with np.load(path, allow_pickle=False) as f:
        values = {k:f[k] for k in fields}
    check(all(digest(v)==signatures[k] for k,v in values.items()), "Changed phase input")
    return values


def variants(blocks: np.ndarray) -> np.ndarray:
    """Create symmetric mean and zero-sum changes of at most .12 per standardized primitive."""
    check(blocks.ndim == 3 and blocks.shape[1:] in ((5,10),(5,25)) and len(blocks)>0
          and blocks.dtype==np.float32 and np.isfinite(blocks).all(), "Expected [N,5,5*D] finite requests")
    u = blocks.astype(float).reshape(len(blocks),25,-1)
    mean = np.broadcast_to(u.mean(1,keepdims=True),u.shape)
    result = [blocks]
    for component in (mean,u-mean):
        peak = np.linalg.norm(component,axis=-1).max(1)
        du = component*np.minimum(.2,.12/np.maximum(peak,1.e-12))[:,None,None]
        result.extend((u+i*du).astype(np.float32).reshape(blocks.shape) for i in (1,-1))
    return np.stack(result,1)


def active(success: np.ndarray, stops: np.ndarray) -> np.ndarray:
    if (success.ndim!=2 or success.shape[1]!=5 or not len(success) or success.shape!=stops.shape
            or success.dtype!=np.bool_ or not np.issubdtype(stops.dtype,np.integer)
            or np.any((stops<1)|(stops>25)|((stops<25)&~success))):
        raise ValueError("Each first plan must have a valid first-hit record")
    return ~success[:,PREFIX]


def solve(net, pre, x: np.ndarray, goal: np.ndarray, first: dict, stats: np.ndarray) -> tuple:
    """Keep an independent live set for each prefix, with raw and corrected Direct on prefix zero."""
    use = active(first["success"],first["stop"])
    n,d = len(use),stats.shape[1]
    requests = np.zeros((n,len(PREFIX),5,5*d), np.float32)
    outputs = dict(active=use, requests=requests, commands=np.zeros((n,len(PREFIX),25,d), np.float32),
                   start=np.zeros((n,6,192),np.float32), target=np.zeros((n,6,192),np.float32),
                   paths=np.zeros((n,len(PREFIX),5,192),np.float32))
    logs = []
    for i in range(6):
        j = PREFIX[i]
        slots = np.flatnonzero(use[:,i])
        entry = dict(slots=slots.tolist())
        logs.append(entry)
        if not len(slots):
            continue
        camera = first["frames"][slots,j,-1]
        if i==5:
            camera, _ = sensor.local_frame(x[slots], camera)
        previous = first["sent"][slots,j,-5:]
        info = src.prior.input_batch(pre,camera,goal[slots],previous)
        base,log,*_ = src.prior.observed(net,info,False)
        entry.update(log,observed=digest(camera),history=digest(previous))
        seen = base["seen"]
        outputs["start"][slots,i],outputs["target"][slots,i] = seen[:,0],seen[:,1]
        condition = variants(base["nominal"]) if i==5 else base["nominal"][:,None]
        for k, blocks in enumerate(condition.transpose(1,0,2,3),i):
            requests[slots,k] = blocks
            outputs["commands"][slots,k] = src.inverse_transform(blocks,stats)
            outputs["paths"][slots,k] = src.forecast(net,seen[:,0],blocks) if k!=i else seen[:,2:]
    check(all(np.isfinite(x).all() for x in outputs.values()), "Nonfinite second plan")
    return logs,outputs


def visit(item: tuple, callback) -> dict:
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    args,worker = item
    cfg,_,book,_,native,record = context(args)
    stats = np.asarray(cfg["scale"])
    pre = src.prior.processor(evaluator,stats)
    results = {}
    selected = [(k,w,s) for i,(k,w,s) in enumerate(src.batches(bool(args.pilot))) if i%args.workers==worker]
    with sdpa_kernel_context("math"), h5py.File(src.HOME/"datasets"/(src.TASKS[args.task]+".h5"),
            "r",swmr=True,rdcc_nbytes=64*2**20) as f:
        for w in sorted({j for k,j,s in selected}):
            with src.network(args.task,w) as net:
                for k,j,s in selected:
                    if j!=w:
                        continue
                    a = record["batches"][k]["arrays"]
                    values = get(native/(k+".npz"),a,("success","stop","frames","sent"))
                    x,goal,_ = src.visible(f,cfg["origins"][s],stats.shape[1])
                    log = book["batches"][k]["log"]
                    check(digest(x)==log["pixels"] and digest(goal)==log["target"], "Replaced task images")
                    results[k] = callback(k,net,pre,x,goal,values,stats)
    return results


def collect_worker(item: tuple) -> dict:
    args,_ = item
    _,cache = roots(args)

    def submit(k,*inputs):
        logs,values = solve(*inputs)
        signed = sim.store(cache/(k+".npz"),values,args.verify)
        print("Submitted replan",args.task,k,flush=True)
        return dict(logs=logs,arrays=signed)

    return visit(item,submit)


def collect(args) -> None:
    folder,_ = roots(args)
    cfg = design(args)
    sim.save(folder/"design.json",cfg,args.verify)
    data = sim.parallel(args,collect_worker)
    check(cfg==design(args) and set(data)==set(cfg["keys"]), "Incomplete continuation")
    sim.write(folder/"submitted.json",dict(design=sha(folder/"design.json"),batches=data),args.verify)
    print("Verified replans",args.task,len(data),flush=True)


if __name__=="__main__":
    collect(sim.options(__doc__))
