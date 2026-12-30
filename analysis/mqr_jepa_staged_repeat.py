"""Independent audit of the PushT staged combination on published and reused sources."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_adjoint_control as derivative
from analysis import mqr_jepa_contact_repeat as matched
from analysis import mqr_jepa_patch_control as spatial
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_staged_repeat as run
from experiments import mqr_jepa_staged_world as world

PRIMARY, fit, sha = run.PRIMARY, run.fit, run.sha
OUT = run.OUT/"outcomes.json"
REFERENCES = (*run.CONTRASTS,PRIMARY)


def check_first(name: str, inputs: tuple, b: run.Batch, scale, receipt: dict, first: dict) -> tuple:
    x,goal,_,prior = inputs
    raw = receipt["calls"][0]
    check(raw["issued"] == raw["preceding"] and raw["terms"] ==
          {k[6:]:digest(v) for k,v in first.items() if k.startswith("first_")}, "Changed derivative terms")
    terms = {k:first["first_"+k] for k in raw["terms"]}
    run.stage.previous.check_step(terms,first["first"],run.stage.previous.setting(name,0)[1])
    inspector = derivative.Checker(name,b.controllers[0],first,receipt)
    rule = SimpleNamespace(projector=False,intervention=name)
    issued = spatial.replay.verify_plan(b.model,inspector,rule,b.processor,scale,x,goal,prior,raw,first["first"])
    check(len(inspector.diagnostics) == 1,"Missing or extra first solve")
    return issued, inspector.diagnostics[0]


def outcomes(b: run.Batch, values: dict, final: dict) -> list:
    rows = [dict(weight=b.weight,draw=b.draw,source=e,start=t,slot=i,arms={})
            for i,(e,t) in enumerate(b.fact["starts"])]
    for name,item in values.items():
        differences = {k:spatial.replay.difference(item,values[k]) for k in REFERENCES}
        for i,row in enumerate(rows):
            stop = int(item["stops"][i])
            row["arms"][name] = dict(success=int(item["success"][i]), stop=stop,
                issued=digest(item["sent"][i,:stop]),error=final[name][i].tolist(),
                first={k:int(d[0][i]) for k,d in differences.items()},
                peak={k:float(d[1][i]) for k,d in differences.items()})
    return rows


def cell(b: run.Batch, archive, pool, case: dict, coeff: dict) -> tuple:
    inputs = spatial.replay.reconstruct(archive,b.fact["starts"])
    scale = run.old.scaler(b.fact,b.original)
    check(digest(inputs[-1]) == b.fact["initial_history_sha256"],"Mismatched previous actions")
    _,goal,private,_ = inputs
    values,final,logs = {},{},{}
    origin = None
    for name in run.stage.PREFIXES:
        rec = case["prefixes"][name]
        first = fit.retrieve(b.folder/("first_"+name+".npz"),rec["first"])
        after = fit.retrieve(b.folder/("after_"+name+".npz"),rec["after"])
        issued,details = check_first(name,inputs,b,scale,rec,first)
        slots = after["slots"]
        check(len(rec["calls"]) == 1+bool(len(slots)) and (origin is None or
              np.array_equal(origin,after["prefix"][:2])), "Changed reset or replan count")
        origin = after["prefix"][:2].copy()
        common = None
        for arm,enabled in run.branch_names(name).items():
            value = values[arm] = fit.retrieve(b.folder/(arm+".npz"),case["arms"][arm])
            images,final[arm] = spatial.delivery(private,b.draw,pool,issued,after,value)
            if arm == "frozen":
                run.old.check_direct(b.group,b.weight,b.draw,b.original,rec["calls"],
                                     dict(commands=first["first"]),after,value)
            if len(slots):
                past = issued[slots,-5:].copy()
                if common is None:
                    nominal,error = spatial.vision.verify(b.model,b.processor,scale,images,goal[slots],past,
                        rec["calls"][1],after,b.controllers[2].readers,run.stage.STAGES)
                    details["camera"] = error
                    common = images
                check(np.array_equal(common,images),"Unequal images after identical trajectories")
                difference,_ = spatial.validate_plan(after,"late" if enabled else "off",past,nominal,
                                                      value["plan"],coeff,{},case["limit"])
                details[arm+"_error"] = difference
        logs[name] = details
    check(set(values) == set(run.ARMS),"Missing physical arms")
    return outcomes(b,values,final),logs


def public(b: run.Batch, case: dict, signed: dict) -> None:
    direct = read(run.old.prior.E1/run.old.prior.public_name(b.weight,b.draw))
    for arm in run.WORLD:
        file = run.OUT/"upstream"/(b.key+"-"+arm+".json")
        check(sha(file) == signed[file.name],"Altered World record")
        record = read(file)
        check(record["arm"] == arm and record["model"] == b.spec["checkpoints"][str(b.weight)],
              "Wrong World model or branch")
        world.verify(record,case,direct)


def changes(rows: list, name: str, ref: str) -> dict:
    """Validate that all changes in decisions occur while both matched instances are alive."""
    a = [r["arms"][name] for r in rows]
    b = [r["arms"][ref] for r in rows]
    step = np.asarray([v["first"][ref] for v in a])
    same = run.ARMS[name][0] == run.ARMS[ref][0]
    check(np.array_equal(step>0,[x["issued"] != y["issued"] for x,y in zip(a,b)])
          and all(0 <= n <= min(x["stop"],y["stop"]) and (not same or n==0 or n>25) and
                  (n or (x["stop"],x["success"]) == (y["stop"],y["success"]))
                  for x,y,n in zip(a,b,step)), "Premature or missing action change")
    return {str(k):int((step==k).sum()) for k in np.unique(step)}


def score(rows: list, spec: dict) -> dict:
    rows = sorted(rows,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    grid = [(r["weight"],r["draw"],r["slot"],r["source"],r["start"]) for r in rows]
    expected = [(w,d,i,e,t) for w in TRAIN for d in sorted(spec["draws"])
                for i,(e,t) in enumerate(spec["inputs"][str(d)]["starts"])]
    check(grid == expected and all(set(r["arms"]) == set(run.ARMS) for r in rows),
          "Mismatched origin or arm")
    ids = np.asarray([r["source"] for r in rows[:len(rows)//3]])
    check(len(np.unique(ids)) == spec["origins"],"Source partition mismatch")
    y,methods = {},{}
    for k in run.ARMS:
        result = y[k] = np.asarray([r["arms"][k]["success"] for r in rows],int).reshape(3,-1)
        steps = np.asarray([r["arms"][k]["stop"] for r in rows],int)
        check(np.isin(result,(0,1)).all() and ((steps>0)&(steps<=50)).all(),"Ineligible record")
        methods[k] = dict(successes=int(result.sum()),by_weight=result.sum(1).tolist(),
                          steps=int(steps.sum()),early=int((steps<=25).sum()),
                          first={ref:changes(rows,k,ref) for ref in REFERENCES})
    compare = {k:matched.comparison(y[PRIMARY],v,ids,spec["n"]) for k,v in y.items()}
    joint = matched.paired.clustered(y[PRIMARY]-y[run.FIRST]-y[run.LATE]+y["frozen"],ids)
    interaction = matched.paired.clustered(y[PRIMARY]-y[run.NO_RING]-y["multi_ring_late"]+y[run.LATE],ids)
    return dict(methods=methods,primary_minus=compare,combined_late=joint,memory_gradient_at_late=interaction,
                short_history=sum(r["start"]<5 for r in rows))

def decision(scores: dict) -> dict:
    check(set(scores) == {"published","novel"},"Omitted source group")
    p,criteria = {},{}
    for name in run.ARMS:
        public,other = [scores[g]["primary_minus"][name] for g in ("published","novel")]
        if name in run.CONTRASTS:
            p["published_"+name] = public["signs"]["p"]
            p["novel_"+name] = other["signs"]["p"]
        def strict(v):
            return min(v["effects"]["net"])>0 and v["effects"]["interval"][0]>0.
        criteria[name] = dict(repeat=public["net"]>0 and other["net"]>0 and strict(other)
                              and min(other["halves"])>0, published_strict=strict(public))
    def passed(names):
        return all(criteria[k]["repeat"] for k in names)
    joint = passed(("frozen",run.LATE,run.FIRST))
    history = passed((run.NO_RING,"multi_ring_late","adjoint_reset_late","adjoint_swap_late",
                      "cut_late","adjoint_last_late"))
    structure = passed(("adjoint_commuting_late","adjoint_gru_late","adjoint_linear_late"))
    return dict(comparisons=criteria, holm=matched.paired.holm(p), combined=joint,
                history=joint and history, structure=joint and history and structure)


@torch.no_grad()
def audit(selection: str, workers: int, pilot: bool, verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1<=workers<=8 and not (pilot and verify),"Invalid parameters")
    files = [run.OUT/(k+".json") for k in ("receipts","world")]
    if pilot:
        origins = {}
    else:
        sources = [sha(f) for f in files]
        native,reported = [read(f) for f in files]
        check(native["selection"] == selection == reported["selection"] and len(reported["cells"]) == 36
              and set(native["cells"]) == set(run.old.PARENTS),"Unregistered submissions")
        origins = read(run.old.OUT/"receipts.json")["cells"]
    coeff = run.base.motion.inputs()["coefficients"]
    rows,checks,panels = {},{},{}
    with h5py.File(run.clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for b in run.batches(selection,pilot):
            if not pilot:
                check(sha(b.record) == native["cells"][b.group][b.key],"Changed native record")
            case = read(b.record)
            run.matching(case,b,origins)
            if b.group == "published":
                public(b,case,reported["cells"])
            data,metrics = cell(b,archive,pool,case,coeff)
            rows.setdefault(b.group,[]).extend(data)
            checks.setdefault(b.group,{})[b.key] = metrics
            panels[b.group] = b.spec
            print("Rebuilt staged repeat",b.group,b.key,flush=True)
            del b
    if not pilot:
        check([sha(f) for f in files] == sources and
              all(set(v)==set(native["cells"][g]) for g,v in checks.items()),"Incomplete audit")
        scores = {g:score(v,panels[g]) for g,v in rows.items()}
        run.clips.save(OUT,dict(selection=selection,source=sources,summary=scores,decision=decision(scores),
                                records=rows,checks=checks),verify)
    print("Verified staged repeat audits",sum(map(len,rows.values())),len(run.ARMS),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--selection",default="")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--pilot",action="store_true")
    group.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    audit(args.selection,args.workers,args.pilot,args.verify)
