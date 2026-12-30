"""Audit per-slot corrected plans and actual terminal states with independent recurrences."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_motion_control as prior
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_credit_control as run

train,fit,replay = run.train,run.fit,prior.replay
ARMS,sha = run.ARMS,run.sha


def rows(traces: dict, errors: dict, origins: list, meta: dict) -> list:
    result = [dict(weight=meta["weight"],draw=meta["draw"],source=e,start=t,slot=i,arms={})
              for i,(e,t) in enumerate(origins)]
    for name,x in traces.items():
        first,peak,rms = replay.difference(x,traces["frozen"])
        when,impact,_ = replay.difference(x,traces["ring"])
        check(np.all((first == 0) | (first > 5)), "Memory influenced the first command")
        if name in ("ring_reset","ring_swap"):
            check(np.all((when == 0) | (when > (10 if name == "ring_reset" else 15))), "Effect too early")
        for i,r in enumerate(result):
            n = int(x["stops"][i])
            r["arms"][name] = dict(stop=n,success=int(x["success"][i]),issued=digest(x["sent"][i,:n]),
                             first=int(first[i]),peak=float(peak[i]),rms=float(rms[i]),
                             first_to_primary=int(when[i]),peak_to_primary=float(impact[i]),
                             final_error=errors[name][i].tolist())
    return result


def score(records: list) -> dict:
    ordered = sorted(records,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    check(len(ordered) == 1800 and all(set(x["arms"]) == set(ARMS) for x in ordered), "Missing control arm")
    y = {k:np.asarray([r["arms"][k]["success"] for r in ordered],int).reshape(3,600) for k in ARMS}
    base = {k:replay.paired(ordered,k,"frozen") for k in ARMS}
    effects, costs = {},{}
    for k in ARMS:
        diff = y["ring"]-y[k]
        reverse = replay.paired(ordered,k,"ring")
        sign = prior.flips(diff.sum(0).tolist())
        check(sign["net"] == reverse["harmed"]-reverse["rescued"] == diff.sum(), "Net difference drift")
        effects[k] = dict(net=int(diff.sum()),weights=diff.sum(1).tolist(),saved=reverse["harmed"],
                          lost=reverse["rescued"],changed=reverse["changed"],contrast=replay.contrast(diff),
                          above=reverse["above_1e_minus4"],first=reverse["first_step"],signs=sign)
        # The same 31,264-parameter implementation is used for all active conditions.
        costs[k] = prior.budget(k.removeprefix("stop_") if k.startswith("stop_") else
                                (k if k in prior.ARMS else "ring"),1800,base[k]["replan"])
    paired = {k:replay.contrast((y["ring"]-y["stop_ring"])-(y[k]-y["stop_"+k])) for k in ("gru","instant")}
    direct = y["mean_only"]-y["teacher_mean"]
    teacher = dict(net=int(direct.sum()), saved=int((direct > 0).sum()), lost=int((direct < 0).sum()),
                   weights=direct.sum(1).tolist(), contrast=replay.contrast(direct))
    check(base["ring_off"]["changed"] == 0, "Disabled memory changed commands")
    return dict(vs_frozen=base,primary_minus=effects,interactions=paired,budget=costs,
                mean_minus_teacher=teacher)


def complete(groups: dict) -> dict:
    check(set(groups) == set(run.PANELS) and len({x["source"] for v in groups.values() for x in v}) == 1200,
          "Mixed source groups")
    panels = {k:score(v) for k,v in groups.items()}
    p = {k+"/"+ref:v["primary_minus"][ref]["signs"]["p"] for k,v in panels.items() for ref in run.FAMILY}
    check(len(p) == 12, "Incorrect comparison family")
    proceed = all(v["primary_minus"][ref]["net"] > 0 for v in panels.values() for ref in ("frozen","stop_ring"))
    return dict(panels=panels,holm=prior.paired.holm(p),repeat=proceed)


@torch.inference_mode()
def verify(args) -> None:
    gpu = run.original.e1.bind_gpu()
    table = run.original.frames.groups()
    inventory,_,plan,_ = train.inputs(gpu)
    book = run.forecast.trained(gpu)
    spec = run.design(gpu,table,plan)
    folder,cache = run.folders(args.pilot)
    file = folder/"receipts.json"
    source = read(file) if args.pilot else train.verified.verified(file)
    expected = read(run.original.OUT/"receipts.json")["cells"]
    keys = run.original.keys(table,args.pilot)
    check(spec == read(folder/"design.json") and source["design"] == sha(folder/"design.json")
          and set(keys) == set(source["cells"]), "Control commitment mismatch")
    logs,groups = {},{k:[] for k in run.PANELS}
    _,pre = fit.tokens.preprocess()
    scale = run.original.cached.scaling(None,table)
    with run.environment(args.workers) as (archive,pool):
        for w in TRAIN:
            model = fit.checkpoint(w,inventory["weights"][str(w)])
            nets = run.forecast.nets(w,book)
            hashes = [fit.hashes(n) for n in (model,*nets.values())]
            for key in keys:
                meta = table[key]
                if meta["weight"] != w:
                    continue
                base = run.physical.baseline(key,meta)
                cell = source["cells"][key]
                run.validate_baselines(cell,expected[key])
                scaler = scale[meta["panel"]]
                check(np.array_equal(cell["scale"],np.stack([scaler.mean_,scaler.scale_]))
                      and cell["origins"] == base["starts"], "Switched control group")
                view = run.restricted.selected(archive,base["starts"])
                actual = replay.reconstruct(view,base["starts"])
                traces,errors,detail = {},{},{}
                for name, variant in run.SPECS.items():
                    item = cell["arms"][name]
                    trace = fit.retrieve(cache/key/(name+".npz"),item["arrays"])
                    traces[name] = trace
                    run.prefix(name,traces,cell["arms"])
                    if name == "frozen":
                        run.physical.check_baseline(base,item["receipt"],trace)
                    adapter = prior.Independent(nets[variant.trained])
                    errors[name] = replay.replay(model,adapter,variant,actual,item["receipt"],trace,pre,
                                                 scaler,meta["draw"],pool)
                    check(len(adapter.checks) == 1+bool(len(trace["slots"])), "Wrong replan count")
                    detail[name] = adapter.checks
                    print("Rebuilt actor credit plan",key,name,flush=True)
                check(hashes == [fit.hashes(n) for n in (model,*nets.values())], "Different frozen weights")
                logs[key] = detail
                groups[meta["panel"]].extend(rows(traces,errors,base["starts"],meta))
            del model,nets
            torch.cuda.empty_cache()
            if args.pilot:
                break
    check(spec == run.design(gpu,run.original.frames.groups(),plan) and source == read(file)
          and book == run.forecast.trained(gpu), "Changed control inputs")
    if not args.pilot:
        result = dict(receipts=sha(file),checks=logs,records=groups,**complete(groups))
        train.verified.seal(folder/"outcomes.json",result,args.verify)
    print("Verified actor credit rollouts",len(keys),len(ARMS),flush=True)


if __name__ == "__main__":
    verify(run.original.launch(__doc__))
