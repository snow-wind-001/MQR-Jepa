"""Verify model-free adapter time, resident buffers and all compact decision byte signatures."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_marker_state as run

cost, sha = run.cost, run.sha


def timing(ns: np.ndarray) -> np.ndarray:
    check(ns.shape==(2,24,3) and ns.dtype.kind=="i" and (ns>0).all(),"Invalid timing")
    measures = ns.reshape(48,3)*1.e-6
    return np.column_stack((measures,measures.sum(1)))


def bytes_used(impl: str, mode: str, n: int, survivors: int, scale: np.ndarray) -> tuple:
    d = scale.shape[1]
    fixed = scale.nbytes+9*n
    if impl=="original":
        key = 4*(6*192+25*d)
    else:
        dims = {"uniform":0,"vision":193,"command":d+1,"lag":5*(192+d)+1}
        key = 8*dims.get(mode,193+d)
    return fixed+n*(160+4*26*d+key), fixed+survivors*200*d


def timed(folder: Path) -> dict:
    paths = [folder/(name+".json") for name in ("first","repeat")]
    runs = [read(p) for p in paths]
    check(runs[0]["gpu"]==runs[1]["gpu"] and all(r["source"]==sha(folder/"design.json") and
          set(r["rows"])==set(TASKS) for r in runs), "Unknown time series")
    result = {}
    for task in TASKS:
        data = result[task] = {}
        for n, sample, history, scale, expected, eligible in cost.batches(task):
            summary = data[str(n)] = {}
            for mode in cost.MODES:
                comparisons, raw = {}, []
                for impl in ("original","compact"):
                    field = impl+"_"+mode
                    rows = [v["rows"][task][str(n)][field] for v in runs]
                    meta = rows[0]["info"]
                    j = cost.policy.net.MODES.index(mode)
                    check(meta==rows[1]["info"] and meta["pixels"]==digest(sample.pixels)
                          and meta["history"]==digest(history) and meta["sent"]==digest(expected[:,j])
                          and meta["diagnostics"]["command"]==meta["sent"]
                          and meta["diagnostics"]["eligible"]==digest(eligible[:,j])
                          and comparisons.setdefault("bytes", meta["diagnostics"])==meta["diagnostics"],
                          "Replanned actions or measurements changed")
                    size = tuple(sum(meta[k].values()) for k in ("first","second"))
                    check(size==bytes_used(impl,mode,n,n,scale), "Different persistent memory")
                    ms = timing(np.asarray([r["ns"] for r in rows]))
                    raw.append(ms)
                    summary[field] = dict(bytes=list(size), p50=np.median(ms,0).tolist(),
                                          p95=np.quantile(ms,.95,axis=0).tolist())
                delta = raw[1]-raw[0]
                summary[mode+"_difference"] = dict(p50=np.median(delta,0).tolist(),
                                                     faster=(delta<0).sum(0).tolist())
        check(all(set(r["rows"][task])==set(data) for r in runs),"Missing active batches")
    return dict(records=[sha(p) for p in paths],timing=result,order=["first","second","queue","total"],
                load=[r["load"] for r in runs])


def observations(args,folder: Path) -> dict:
    src = run.policy.src
    path = folder/"submitted.json"
    record = read(path)
    check(record["source"]==sha(folder/"design.json")
          and read(path.with_suffix(".verified.json"))==dict(record=sha(path)), "Missing compact second pass")
    _,cache,proposals = run.sources(args)
    cfg,initial,book = run.sim.inputs(args)
    _,pictures,first,_,_,_ = run.policy.inputs.finish.context(args)
    scale = np.asarray(cfg["scale"])
    count = sent = 0
    for k,_,_ in run.policy.inputs.physical.batches(0):
        info = record["rows"][k]
        a = src.load(initial,k,book["batches"][k])
        raw = run.policy.inputs.plan.get(pictures/(k+".npz"),first["batches"][k]["arrays"],("stop","success"))
        old = run.store.retrieve(cache/(k+".npz"),proposals["batches"][k])
        slots = np.flatnonzero(~raw["success"][:,0])
        m = len(slots)
        check(info["slots"]==slots.tolist() and np.array_equal(slots,np.flatnonzero(old["live"]))
              and digest(raw["stop"][:,0])==info["stops"]
              and set(info["outputs"])==set(run.state.MarkerState.MODES), "Different prefix")
        for name,x in info["outputs"].items():
            j = run.policy.net.MODES.index(name)
            start,end = bytes_used("compact",name,16,m,scale)
            check(x["first"]==digest(a["commands"][:,0]) and sum(x["bytes"].values())==start
                  and x["bytes"]["first_path"]==0, "Kept full trajectory")
            if m:
                check(x["second"]==digest(old["command"][:,j]) and x["eligible"]==digest(old["eligible"][:,j])
                      and sum(x["end"].values())==end and x["end"]["key"]==0,
                      "Changed compact outcome")
            else:
                check(set(x)=={"bytes","first"}, "Nonexistent replan")
        count += m
        sent += int(raw["stop"][:,0].sum())
    check(set(record["rows"])==set(proposals["batches"]), "Missing batches")
    return dict(input=sha(path),starts=768,observed=count,first_actions=sent,
                commands_per_mode=25*count,profiles=len(run.state.MarkerState.MODES))


def audit(args) -> None:
    folder = run.OUT/args.task
    cfg = run.design(args)
    check(cfg==read(folder/"design.json"),"Changed compact adapter")
    info = timed(folder) if args.task=="timing" else observations(args,folder)
    check(cfg==run.design(args),"Compact reference changed")
    run.sim.write(folder/"audit.json",dict(design=sha(folder/"design.json"),**info),args.verify)
    print("Verified compact adapter evidence",args.task,flush=True)


if __name__=="__main__":
    audit(run.options())
