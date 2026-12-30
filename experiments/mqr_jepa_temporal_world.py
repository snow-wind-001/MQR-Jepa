"""Temporal Direct on the pinned four-task E1 panel with matched feedback and camera controls."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_arrival_live import unpack_array
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_temporal_live as live
from mqr.jepa import reacher_control as camera

fork, e1 = live.fork, live.e1
prior, kernel, sha, clips = fork.prior, fork.kernel, fork.sha, fork.clips
panel = kernel.panel
OUT, CACHE = kernel.OUT.parent/"e1_temporal", prior.CACHE/"world"
TARGETS = ("direct","adjoint","ring","ring_off","swap")
LOCAL = {"local_"+k:fork.ARMS[k] for k in TARGETS}
ARMS = {**fork.ARMS, **LOCAL}


def setup(backend: str) -> dict:
    """Use original selection and cells. A new signature binds the new code and hypothesis."""
    frozen = kernel.setup(backend)
    paths = [Path(__file__), Path(live.__file__), Path(fork.__file__), Path(prior.__file__),
             Path(fork.policy.__file__), Path(fork.trust.__file__), Path(fork.monitor.__file__),
             Path(camera.__file__), Path(fork.rows.__file__), ROOT/"mqr/jepa/view_memory.py",
             ROOT/"analysis/mqr_jepa_temporal_world_protocol.md", ROOT/"analysis/mqr_jepa_temporal_world.py",
             ROOT/"analysis/mqr_jepa_temporal_replan_protocol.md", ROOT/"analysis/mqr_jepa_temporal_replan.py",
             ROOT/"analysis/mqr_jepa_temporal_trust_protocol.md", ROOT/"analysis/mqr_jepa_temporal_prefix.py",
             ROOT/"analysis/mqr_jepa_temporal_reference.py", ROOT/"analysis/mqr_jepa_temporal_table.py",
             ROOT/"experiments/mqr_jepa_predictor_tokens.py", ROOT/"experiments/mqr_jepa_pusht_arrivals.py",
             ROOT/"experiments/mqr_jepa_predictor_clips.py", ROOT/"test_mqr_jepa_temporal_control.py",
             ROOT/"test_mqr_jepa_temporal_prefix.py", ROOT/"test_mqr_jepa_temporal_replan.py",
             ROOT/"test_mqr_jepa_temporal_trust.py", ROOT/"test_mqr_jepa_temporal_world.py"]
    bound = {k:frozen[k] for k in ("backend","source","cells","tasks","weights","draws","workers")}
    return dict(**bound, controls={k:asdict(v) for k,v in ARMS.items()}, local=list(LOCAL),
                primary=fork.PRIMARY, world=[fork.PRIMARY], budget=50, first_affected=1,
                code={**frozen["code"],**{str(p.relative_to(ROOT)):sha(p) for p in paths}})


def lock(backend: str, signature: str) -> dict:
    record = panel.selection(OUT/backend,signature)
    check(record["runtime"]==panel.environment() and record["code"]==panel.sources()
          and record["design"]==setup(backend), "Changed temporal evaluation")
    return record["design"]


def specification(backend: str, task: str, pilot: int, signature: str) -> tuple:
    if not pilot:
        config = lock(backend,signature)
        check(task in config["tasks"] or task=="all","Unexpected public task")
        return OUT/backend, CACHE/"formal"/backend, config
    check(not signature and pilot>0 and task in TASKS and (backend=="mesa" or task=="reacher"),
          "Use one old development task and no official signature for pilot")
    folder = CACHE/f"pilot{pilot}"/backend/task
    return folder,folder/"cache",dict(tasks=[task], weights=[3072 if task=="cube" else 0],
                                      draws=[prior.DATA[task][1]], backend=backend,
                                      workers={task:1 if task!="cube" else 8})


def references(config: dict, task: str, weight: int, draw: int, archive, pilot: bool) -> tuple:
    if pilot:
        base, stats, seen, u = prior.starts(task,weight,config["backend"]=="nvidia")
        identity = read(prior.files(task,weight,config["backend"]=="nvidia")[1])
    else:
        base,identity = kernel.references(config,task,weight,draw)
        scaler = kernel.normalization(task,archive,False)
        stats = np.stack((scaler.mean_,scaler.scale_))
        seen = unpack_array(identity["trace"]["identity_latents"][0])
        u = unpack_array(identity["trace"]["initial_blocks"])
    check((base["task"],base["train_seed"],base["eval_seed"])==(task,weight,draw)
          and u.shape == (100,5,5*len(stats[0])) and seen.shape == (100,7,192)
          and digest(stats)==base["trace"]["action_statistics_sha256"]
          and digest(u)==base["trace"]["solver_calls"][0]["plan_sha256"], "Invalid original proposal")
    return base,identity,stats,seen,u


def sensor(model, env, archive, base: dict, stats: np.ndarray, pre, old, first: str, origin: dict,
           native: dict, ordinary: dict, start: np.ndarray) -> tuple:
    """Reuse the active observations from this very prefix, then process the corrected sensor."""
    subset = {k:v for k,v in LOCAL.items() if v.first==first}
    check(subset, "No registered photometric control")
    slots = native["slots"]
    rgb = ordinary["live"].get("rgb")
    if slots:
        current, keep = camera.local_frame(start[slots], rgb)
        change = np.any(current!=rgb, axis=(1,2,3))
    else:
        keep,change = np.empty(0), np.empty(0,bool)
    meta = dict(slots=slots, keep=keep.tolist(), changed=change.tolist(), reused=not bool(change.any()))
    if meta["reused"]:
        # The audit loads the corresponding branch after checking exact equality.
        return meta, None
    raw = ordinary["live"]
    inputs = fork.input_batch(pre, current, raw["target"], raw["history"])
    backward = any(v.second!="direct" for v in subset.values())
    data, log, *proposal = fork.observed(model, inputs, backward)
    meta.update(log)
    result = fork.controls(old,first,slots,tuple(proposal),subset)
    commands = fork.inverse_transform(origin["actions"],stats)
    for item in result.values():
        item.update(fork.complete(env,archive,base,stats,origin,slots,commands,item["actions"]))
    return meta, dict(live=dict(rgb=current, **data), **result)


def save_group(dest: Path, log: dict, values: dict, task: str, attempt: int, old: dict | None) -> dict:
    repeated = {}
    row = fork.write_case(dest,log,values,task,attempt==2,old,repeated)
    if attempt==2:
        check(row==old, "Second native submission differs")
    return dict(saved=row, positions=repeated)


def branches(evaluator, model, env, archive, record: dict, source: tuple, cache: Path,
             attempt: int, previous: dict | None) -> dict:
    base, identity, stats, seen, u = source
    task = base["task"]
    archive = fork.view(task, archive, base["starts"])
    pre = fork.processor(evaluator,stats)
    corrections = prior.solve(model,seen,u,"cuda")
    commands = {"direct":u,**{m:d["actions"] for m,d in corrections.items()}}
    prefixes = prior.run_native(env,archive,base,stats,commands)
    for k,item in prefixes.items():
        item.update(corrections[k] if k!="direct" else dict(actions=u))
    stages = {}
    def save(label,log,values):
        saved = previous[label]["saved"] if previous is not None else None
        stages[label] = save_group(cache/label,log,values,task,attempt,saved)

    old = fork.tensor_path(seen,u,"cuda")
    frames = {k:fork.frames(archive,base["starts"],offset) for k,offset in (("pixels",0),("goal",25))}
    save("first",{},prefixes)
    for first in prior.ARMS:
        origin = prefixes[first]
        log, results = fork.branch(model,env,archive,base,stats,pre,old,first,origin)
        if first=="direct":
            fork.check_direct(base,identity["trace"]["identity_latents"][-1],log["slots"],
                              results["live"],log,results["direct"])
        if first==fork.PRIMARY:
            live.compare_world(record,origin,results,log,frames)
        save(first,log,results)
        if any(v.first==first for v in LOCAL.values()):
            camera_log, extra = sensor(model,env,archive,base,stats,pre,old,first,origin,log,results,frames["pixels"])
            save("sensor_"+first,camera_log,{} if extra is None else extra)
    if previous is not None:
        check(set(stages)==set(previous), "Different temporal groups")
    return stages

def cell_path(folder: Path, phase: str, attempt: int, key: str) -> Path:
    return folder/(phase+str(attempt))/(key+".json")


def record(folder: Path, signature: str, phase: str, attempt: int, task: str, key: str) -> dict:
    receipt = read(folder/f"{phase}{attempt}-{task}.json")
    path = cell_path(folder,phase,attempt,key)
    check(receipt["selection"]==signature and receipt["cells"][key]==sha(path)
          and (receipt["phase"],receipt["attempt"])==(phase,attempt), "Changed cell or selection")
    data = read(path)
    check((data["selection"],data["key"],data["attempt"])==(signature,key,attempt), "Bad record identity")
    return data


def run(args) -> None:
    if args.phase=="freeze":
        check(not args.selection and not args.pilot and not args.resume, "Wrong public lock request")
        folder = OUT/args.backend
        panel.make_lock(folder,setup(args.backend),"Paired temporal gradient and own feedback, all tasks")
        print(sha(folder/"design.json"))
        return
    gpu = e1.bind_gpu()
    import cv2
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context
    cv2.setNumThreads(1)
    task,phase,attempt = args.task,args.phase,args.attempt
    backend, signature = args.backend,args.selection
    folder, cache, config = specification(backend,task,args.pilot,signature)
    check(task in config["tasks"] and (args.pilot==0 or not args.resume),"Unregistered task")
    proof = {}
    with h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"),"r",swmr=True) as archive, sdpa_kernel_context("math"):
        for w in config["weights"]:
            with kernel.load_model(evaluator,task,w) as model:
                for draw in config["draws"]:
                    key = kernel.name(task,w,draw)
                    file = cell_path(folder,phase,attempt,key)
                    source = references(config,task,w,draw,archive,bool(args.pilot))
                    base, identity, stats = source[:3]
                    previous = record(folder,signature,phase,1,task,key) if attempt==2 else None
                    header = dict(selection=signature,attempt=attempt,key=key)
                    if file.exists():
                        saved = read(file)
                        check(args.resume and all(saved[k]==v for k,v in header.items()), "Cannot replace cell")
                        if phase=="world":
                            live.validate(saved["row"],base,identity)
                            if previous:
                                check(kernel.matched(previous["row"],saved["row"])==saved["comparison"],
                                      "Changed resumed World")
                        else:
                            for group,entry in saved["stages"].items():
                                for name,data in entry["saved"]["arrays"].items():
                                    for a,sign in data.items():
                                        clips.load(cache/key/group/name/(a+".npy"),sign)
                    elif phase=="world":
                        result,timing = live.evaluate(evaluator,model,base,stats,config["workers"][task],
                                                      backend=="nvidia",archive)
                        live.validate(result,base,identity)
                        if previous:
                            header["comparison"] = kernel.matched(previous["row"],result)
                        clips.save(file, dict(header,row=result,timing=timing), False)
                    else:
                        first, second = [record(folder,signature,"world",j,task,key)["row"] for j in (1,2)]
                        kernel.matched(first,second)
                        live.validate(first,base,identity)
                        with prior.simulator(task) as env:
                            outcome = branches(evaluator,model,env,archive,first,source,cache/key,attempt,
                                               None if previous is None else previous["stages"])
                        clips.save(file, dict(header,stages=outcome),False)
                    proof[key] = sha(file)
                    print("Checked temporal",phase,attempt,key,flush=True)
            del model
            torch.cuda.empty_cache()
    check(len(proof)==len(config["weights"])*len(config["draws"])
          and (args.pilot or config==lock(backend,signature)), "Incomplete or changed task")
    receipt = dict(selection=signature,phase=phase,attempt=attempt,gpu=gpu,cells=proof)
    clips.save(folder/f"{phase}{attempt}-{task}.json",receipt,False)
    print("Verified temporal World", task, phase, attempt, len(proof), flush=True)


def options(analysis: bool = False):
    p = argparse.ArgumentParser(description=__doc__)
    if analysis:
        p.add_argument("--verify",action="store_true")
    else:
        p.add_argument("phase",choices=("freeze","world","branch"))
        p.add_argument("--attempt",type=int,choices=(1,2),default=1)
        p.add_argument("--resume",action="store_true")
    p.add_argument("--backend",choices=("mesa","nvidia"),default="mesa")
    p.add_argument("--task",choices=(*TASKS,"all"),default="all")
    p.add_argument("--selection",default="")
    p.add_argument("--pilot",type=int,default=0)
    return p.parse_args()


if __name__ == "__main__":
    run(options())
