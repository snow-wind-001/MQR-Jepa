"""Verify temporal E1 decisions against independent actor and physical reconstructions."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_temporal_replan as replay
from analysis import mqr_jepa_temporal_table as stats
from analysis.mqr_jepa_intact_audit import TASKS, check, read
from experiments import mqr_jepa_temporal_world as run

fork, kernel, sha, clips = run.fork, run.kernel, run.sha, run.clips
ref = replay.ref


def local(initial: np.ndarray, actual: np.ndarray) -> tuple:
    """Recompute interpolation between neighboring order statistics on each live frame."""
    check(initial.shape==actual.shape and initial.ndim==4 and initial.shape[-1]==3
          and initial.dtype==actual.dtype==np.uint8, "Invalid photometric inputs")
    result = []
    fractions = []
    for x,y in zip(initial,actual,strict=True):
        size = np.max(np.abs(x.astype(float)-y),axis=2)
        v = np.sort(size.ravel())
        def quartile(p: float):
            i,r = divmod(p*(len(v)-1), 1.)
            return (1.-r)*v[int(i)] + r*v[min(len(v)-1,int(i)+1)]
        mask = size > (4.*quartile(.75)-3.*quartile(.25))
        value = x.copy()
        value[mask] = y[mask]
        result.append(value)
        fractions.append(float(np.count_nonzero(mask)/mask.size))
    return np.stack(result),fractions


def camera_replay(env, archive, base: dict, scale: np.ndarray, initial: dict,
                  original: dict, rawlog: dict, sensor: dict, log: dict, image0: np.ndarray,
                  model, pre, old: tuple, first: str) -> tuple:
    """Validate raw t25 from each prefix separately from the transformed solver input."""
    slots = rawlog["slots"]
    subset = {k:v for k,v in run.LOCAL.items() if v.first==first}
    current = original["live"]
    check(log["slots"] == slots and subset, "Camera used other slots")
    if slots:
        new, fractions = local(image0[slots],current["rgb"])
        altered = np.any(new!=current["rgb"],axis=(1,2,3)).tolist()
    else:
        fractions, altered = [], []
    check(log["keep"]==fractions and log["changed"]==altered
          and log["reused"]==bool(not any(altered)), "Changed camera threshold or replay")
    if log["reused"]:
        check(not sensor and (not slots or np.array_equal(current["rgb"],new)), "Invalid reuse")
        return {k:original[k.removeprefix("local_")] for k in subset}, dict(reused=True, changed=0)
    observed = sensor["live"]
    check(np.array_equal(observed["rgb"],new) and set(sensor)=={"live",*subset},
          "Incorrect input correction")
    # Use the original live image for physical validation. The actor must instead see its correction.
    physical = dict(sensor, live=current)
    report = replay.physical(env,archive,base,initial,log,physical,scale)
    z, u = observed["seen"],observed["nominal"]
    replay.verify_input(model,pre,new,current["target"],current["history"],scale,log["inputs"],z,u)
    check([len(log["calls"][k]) for k in ("encoder","predictor","intent_actor","action_encoder")]==[2,5,5,11]
          and [x[0][1] for x in log["calls"]["predictor"]]==[1,2,3,3,3], "Camera call budget")
    live = replay.trajectory(z,u)
    report.update(changed=sum(altered),reused=False,updates={})
    for name,arm in subset.items():
        if arm.second=="direct":
            check(np.array_equal(sensor[name]["actions"],u),"Unexpected camera action correction")
            continue
        goal = z[:,1]
        offset = replay.coefficients(old,live,goal,slots,first,arm.feedback,sensor[name])
        derivative = ref.vjp(model,*live,goal,offset,"cuda")
        report["updates"][name] = ref.verify_step(sensor[name],*live,arm.second,derivative)
    return {k:sensor[k] for k in subset},report


def first_plans(model, base: dict, initial: dict, seen: np.ndarray, u: np.ndarray) -> dict:
    path = replay.trajectory(seen,u)
    slope = ref.vjp(model,*path,seen[:,1],np.zeros_like(seen[:,1]),"cuda")
    check(set(initial)==set(run.prior.ARMS) and np.array_equal(initial["direct"]["actions"],u),
          "Changed initial proposals")
    report = {}
    for mode in fork.trust.MODES:
        item = initial[mode]
        check(np.all(item["beta"]==0.) and np.all(item["factor"]==1.), "Premature feedback")
        report[mode] = ref.verify_step(item,*path,mode,slope)
    stops = np.asarray(base["trace"]["live_steps"])
    direct = initial["direct"]
    check(np.array_equal(stops.clip(max=25),direct["stops"])
          and np.array_equal(stops<=25,direct["hits"]), "Unmatched Direct prefix")
    return dict(steps=report, geometry=replay.prefix.geometry(*path,initial))


def load_group(cache: Path, name: str, left: dict, right: dict, task: str) -> tuple:
    x,y = left[name],right[name]
    check(x["saved"]==y["saved"] and not x["positions"], "Changed temporal group")
    group = x["saved"]
    values = replay.read_case(cache/name,group)
    if task=="cube":
        replay.prefix.audit_cube(cache/name,{k:v for k,v in values.items() if k!="live"},y["positions"])
    else:
        check(not y["positions"],"Unnecessary tolerance")
    return group["log"],values


def audit_cell(model, env, pre, archive, source: tuple, cache: Path, world: dict,
               left: dict, right: dict) -> dict:
    base, identity, scale, seen, u = source
    task = base["task"]
    archive = fork.view(task,archive,base["starts"])
    replay.verify_archive(pre,base,archive,scale,seen,u,model)
    old = replay.trajectory(seen,u)
    expected = {"first",*run.prior.ARMS,*("sensor_"+v.first for v in run.LOCAL.values())}
    check(set(left)==set(right)==expected,"Incomplete prefix or sensor groups")
    _, initial = load_group(cache,"first",left,right,task)
    diagnostics = dict(first=first_plans(model,base,initial,seen,u),suffix={},camera={})
    inputs = {k:replay.images(archive,base["starts"],h) for k,h in (("pixels",0),("goal",25))}
    rows = {}
    for first in run.prior.ARMS:
        log, plans = load_group(cache,first,left,right,task)
        before = initial[first]
        diagnostics["suffix"][first] = replay.check_repeat(
            task,archive,model,env,pre,base,scale,old,first,before,log,plans)
        if first=="direct":
            fork.check_direct(base,identity["trace"]["identity_latents"][-1],log["slots"],
                              plans["live"],log,plans["direct"])
        if first==fork.PRIMARY:
            run.live.compare_world(world,before,plans,log,inputs)
        for label,entry in plans.items():
            if label=="live":
                continue
            check(np.array_equal(entry["stops"].clip(max=25),before["stops"])
                  and np.array_equal(entry["stops"]<=25,before["hits"]), "Prefix changed under feedback")
            rows[label] = entry
        if "sensor_"+first in expected:
            data,results = load_group(cache,"sensor_"+first,left,right,task)
            extra, summary = camera_replay(env,archive,base,scale,before,plans,log,results,data,inputs["pixels"],
                                           model,pre,old,first)
            rows.update(extra)
            diagnostics["camera"][first] = summary
    check(np.array_equal(rows["direct"]["hits"],base["episode_successes"]), "Direct corrupted")
    return dict(summary=replay.summarize(task,rows,run.ARMS),starts=base["starts"],checks=diagnostics)

def sources(folder: Path, task: str, signature: str) -> dict:
    paths = {}
    for phase in ("world","branch"):
        for j in (1,2):
            key = phase+str(j)
            file = folder/f"{key}-{task}.json"
            receipt = read(file)
            check(receipt["selection"]==signature and receipt["phase"]==phase and receipt["attempt"]==j
                  and all(sha(run.cell_path(folder,phase,j,n))==d for n,d in receipt["cells"].items()),
                  "Unsigned temporal sources")
            paths[key] = sha(file)
    return paths


def validate_task(args) -> None:
    gpu = run.e1.bind_gpu()
    import cv2
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context
    cv2.setNumThreads(1)
    task = args.task
    folder, cache, design = run.specification(args.backend,task,args.pilot,args.selection)
    records = dict(selection=args.selection,task=task,gpu=gpu,sources=sources(folder,task,args.selection),cells={})
    pre,_ = replay.image.preprocess()
    with h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"),"r",swmr=True) as archive, \
            run.prior.simulator(task) as env, sdpa_kernel_context("math"):
        for w in design["weights"]:
            with kernel.load_model(evaluator,task,w) as model:
                for draw in design["draws"]:
                    key = kernel.name(task,w,draw)
                    source = run.references(design,task,w,draw,archive,bool(args.pilot))
                    a,b = (run.record(folder,args.selection,"world",j,task,key) for j in (1,2))
                    for world in (a,b):
                        run.live.validate(world["row"],*source[:2])
                    check(kernel.matched(a["row"],b["row"])==b["comparison"], "Unverified World")
                    left,right = (run.record(folder,args.selection,"branch",j,task,key)["stages"] for j in (1,2))
                    records["cells"][key] = audit_cell(model,env,pre,archive,source,cache/key,a["row"],left,right)
                    print("Rebuilt temporal World", key,flush=True)
            del model
            torch.cuda.empty_cache()
    check(sources(folder,task,args.selection)==records["sources"]
          and (args.pilot or design==run.lock(args.backend,args.selection)), "Sources or lock changed")
    if not args.pilot:
        path = folder/f"audit-{task}.json"
        clips.save(path,records,args.verify)
        if args.verify:
            clips.save(path.with_suffix(".verified.json"),dict(record=sha(path)),False)
    print("Verified temporal task", task, len(records["cells"]), len(run.ARMS), flush=True)


def aggregate(args) -> None:
    check(not args.pilot,"No pilot scores")
    folder,_,config = run.specification(args.backend,args.task,0,args.selection)
    cells, inputs = {},{}
    for task in config["tasks"]:
        path = folder/f"audit-{task}.json"
        item = read(path)
        check(read(path.with_suffix(".verified.json"))==dict(record=sha(path))
              and item["selection"]==args.selection and item["sources"]==sources(folder,task,args.selection),
              "Unverified task")
        inputs[task] = sha(path)
        cells.update(item["cells"])
    result = stats.table(cells,config["tasks"],config["weights"],config["draws"],list(run.ARMS))
    file = folder/"outcomes.json"
    clips.save(file,dict(selection=args.selection,inputs=inputs,**result),args.verify)
    if args.verify:
        clips.save(file.with_suffix(".verified.json"),dict(record=sha(file)),False)
    print("Verified temporal aggregate",args.backend,len(cells),len(run.ARMS),flush=True)


if __name__=="__main__":
    args = run.options(analysis=True)
    if args.task=="all":
        aggregate(args)
    else:
        validate_task(args)
