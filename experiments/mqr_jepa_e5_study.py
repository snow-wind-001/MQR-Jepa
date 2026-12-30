"""Cross-model transfer of the fixed time-ring control law to the paper E5 goal cell."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gc
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import mqr_jepa_e5_runtime as e5

# The general E1 tooling has its own module search path. Import E5 first in this process.
if __name__=="__main__":
    gpu = e5.device()
    runtime = e5.start()

from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, EVAL, check, read, digest, executed
from experiments import mqr_jepa_e5_live as live
from experiments import mqr_jepa_temporal_world as previous

control, fork = live.control, live.fork
kernel, prior, clips, panel = fork.kernel, fork.prior, fork.clips, previous.panel
sha = e5.sha
OUT = previous.OUT.parent/"e5_causal"
CACHE = e5.HOME/"cache/e5-causal"
ARMS = control.ARMS
PRIMARY = "ring"


def setup(backend: str) -> dict:
    """Use just the E1 starts, physical trials and input normalization, never its action proposals."""
    frozen = previous.setup(backend)
    files = [Path(__file__), Path(live.__file__), Path(e5.__file__), Path(control.__file__),
             ROOT/"analysis/mqr_jepa_e5_study.py", ROOT/"analysis/mqr_jepa_e5_protocol.md",
             ROOT/"analysis/mqr_jepa_e5_history.py", ROOT/"test_mqr_jepa_e5_control.py",
             OUT.parent/"e5_history/synthetic.json",ROOT/"analysis/mqr_jepa_temporal_world.py"]
    checkpoint = {f"{task}-{w}":e5.shard(task,w) for task,w in product(TASKS,TRAIN)}
    shared = {}
    for w in TRAIN:
        hashes = [e5.shared_digests(task,w) for task in TASKS]
        check(all(x==hashes[0] for x in hashes),"E5 shared weights differ across tasks")
        shared[str(w)] = hashes[0]
    verify_history(read(files[-2]))
    return dict({k:frozen[k] for k in ("source","cells","tasks","weights","draws","workers","backend")},
        code={**frozen["code"],**{str(p.relative_to(ROOT)):sha(p) for p in files}}, e5=e5.fingerprint(),
        checkpoints=checkpoint, shared=shared, config=panel.tree_digest(e5.PAPER/"config"),
        controls={k:asdict(v) for k,v in ARMS.items()}, world=list(live.WORLD),
        primary=PRIMARY,budget=50,algorithm="causal-external/E5-native-internal")


def verify_history(receipt: dict) -> None:
    """Check both synthetic interfaces directly, without relying on their labels."""
    def tags(values):
        return np.stack((values/128.,-values/256.),-1)
    check(receipt["release"]==e5.fingerprint() and receipt["synthetic"] is True
          and receipt["file"]==sha(ROOT/"analysis/mqr_jepa_e5_history.py")
          and receipt["start"]==12 and receipt["nominal_steps"]==[41,65]
          and np.array_equal(receipt["raw"],tags(np.repeat([[12],[65]],5,axis=1)))
          and np.array_equal(receipt["causal"],tags(np.array([np.arange(7,12),np.arange(61,66)])))
          and receipt["predictor"]==[[1],[-1,2],[-1,1,3],[1,2,4],[2,3,5]],
          "Unexpected or stale E5 history probe")


def specification(args) -> tuple:
    task,backend = args.task,args.backend
    if args.pilot:
        check(not args.selection and not getattr(args,"resume",False) and task in TASKS
              and (backend=="mesa" or task=="reacher"), "Pilot must use one development group")
        folder = CACHE/f"pilot{args.pilot}"/backend/task
        return folder,folder/"cache",dict(tasks=[task], weights=[3072 if task=="cube" else 0],
            draws=[prior.DATA[task][1]], backend=backend, workers={task:8 if task=="cube" else 1})
    folder = OUT/backend
    lock = panel.selection(folder,args.selection)
    design = lock["design"]
    check(lock["code"]==panel.sources() and lock["runtime"]==panel.environment()
          and design==setup(backend) and (task in design["tasks"] or task=="all"),"E5 protocol drift")
    return folder,CACHE/"public"/backend,design


def source(config: dict, task: str, weight: int, draw: int, archive, pilot: bool) -> tuple:
    if pilot:
        reference,stats = prior.starts(task,weight,config["backend"]=="nvidia")[:2]
    else:
        reference = kernel.references(config,task,weight,draw)[0]
        s = kernel.normalization(task,archive,False)
        stats = np.stack((s.mean_,s.scale_))
    check(reference["eval_seed"]==draw and reference["train_seed"]==weight
          and reference["task"]==task and digest(stats)==reference["trace"]["action_statistics_sha256"],
          "Unmatched starts or normalization")
    return reference,stats


@contextmanager
def frozen(rt, task: str, weight: int):
    net = e5.model(rt,task,weight)
    before = kernel.fingerprint(net)
    try:
        yield net
        check(kernel.fingerprint(net)==before and not any(p.requires_grad for p in net.parameters()),
              "E5 backbone changed")
    finally:
        del net
        gc.collect()
        torch.cuda.empty_cache()


def paired(rows: dict, origin: dict) -> None:
    check(set(rows)==set(live.WORLD),"Missing World condition")
    for name,row in rows.items():
        live.validate(row,origin,name)
    raw, conditioned = [rows[k]["trace"]["updates"][0] for k in live.WORLD]
    check(all(raw[k]==conditioned[k] for k in ("slots","inputs","nominal","seen","calls")),
          "Temporal instrumentation changed model or nominal plan")


def observed(model, info: dict, backward: bool) -> tuple:
    path, goal, leaves, calls = control.capture(model,model.get_action,info,backward)
    data = dict(seen=torch.cat((path.start[:,None],goal[:,None],path.prediction.detach()),1).cpu().numpy(),
                nominal=path.command.detach().cpu().numpy())
    return data,dict(inputs={k:digest(v.numpy()) for k,v in info.items()},calls=calls),path,goal,leaves


def prefixes(model, inputs: dict, env, archive, origin: dict, scale: np.ndarray) -> tuple:
    data, log, path, goal, leaves = observed(model,inputs,True)
    result = {}
    derivative = fork.trust.derivative(path,goal,leaves)
    for first in control.FIRST:
        if first=="direct":
            facts = dict(actions=data["nominal"])
        else:
            plan = fork.trust.apply(path,derivative,first)
            facts = {k:x.detach().cpu().numpy() for k,x in plan._asdict().items()}
        commands = fork.inverse_transform(facts["actions"],scale)
        hits,stops,coords = [],[],[]
        for i,start in enumerate(origin["starts"]):
            task = origin["task"]
            pair = prior.initial(task,archive,start)
            ok,points = prior.execute(env,task,pair,origin["eval_seed"],i,commands[i])
            hits.append(ok)
            stops.append(len(points))
            coords.append(np.pad(points,((0,25-len(points)),(0,0)),mode="edge"))
        result[first] = dict(hits=np.asarray(hits),stops=np.asarray(stops),positions=np.stack(coords),**facts)
    return dict(slots=list(range(len(inputs["pixels"]))),**log), result, data


def compare(row: dict, first: dict, initial: dict, original: dict, plans: dict, log: dict) -> None:
    """Cross-check a release-world branch with its native execution for both planning calls."""
    name = row["method"]
    outcome = plans[name]
    trace = row["trace"]
    check(outcome["hits"].tolist()==row["episode_successes"] and outcome["stops"].tolist()==trace["live_steps"]
          and log["slots"]==np.flatnonzero(outcome["stops"]>25).tolist(), "Different E5 first hits")
    for j,entry in enumerate(trace["updates"]):
        meta = log if j else initial
        data = plans["live"] if j else original
        candidate = outcome if j else first
        check(all(entry[k]==meta[k] for k in ("slots","inputs","calls"))
              and all(entry[k]["sha256"]==digest(data[k]) for k in ("seen","nominal"))
              and all(digest(candidate[k])==v["sha256"] for k,v in entry["correction"].items())
              and entry["queue"]==digest(candidate["actions"]), "Different live controls")
    issued = executed(row)
    for i,t in enumerate(outcome["stops"]):
        check(np.array_equal(outcome["sent"][i,:t],issued[:t,i]) and
              fork.same_path(outcome["positions"][i,:t],np.asarray(row["physical"][i]["after"]),row["task"]),
              "Unpaired E5 delivery or physics")


def branches(rt, model, env, archive, source_record: dict, scale: np.ndarray,
             rows: dict, cache: Path, previous_groups: dict | None) -> dict:
    from types import SimpleNamespace
    pairs = live.Endpoints(source_record["task"],archive,source_record["starts"])
    episodes,times = map(list,zip(*source_record["starts"]))
    history = rt.history.build_initial_history(live.base.HistoryRows(pairs,scale.shape[1]),episodes,times,5)
    check(digest(history)==source_record["trace"]["initial_history_sha256"], "Prior history changed")
    pre = fork.processor(SimpleNamespace(swm=rt.eval.swm,img_transform=rt.eval.img_transform,
                                        BlockStandardScaler=rt.history.BlockStandardScaler),scale)
    x = fork.frames(pairs.view,source_record["starts"],0)
    g = fork.frames(pairs.view,source_record["starts"],25)
    log, initial, data = prefixes(model,fork.input_batch(pre,x,g,history),env,pairs.view,source_record,scale)
    old = fork.tensor_path(data["seen"],data["nominal"],"cuda")
    stages = {}

    def save(label,meta,arrays):
        first = None if previous_groups is None else previous_groups[label]["saved"]
        stages[label] = previous.save_group(cache/label,meta,arrays,source_record["task"],
                                            1 if first is None else 2,first)

    save("origin",log,dict(live=data,**initial))
    # Only replace the observation adapter in the local downstream helper. Its
    # original native resets, dispatch by prefix, stopping and commands remain unchanged.
    with patch.object(fork,"observed",observed):
        for first in control.FIRST:
            meta, arrays = fork.branch(model,env,pairs.view,source_record,scale,pre,old,first,initial[first],arms=ARMS)
            if first in live.WORLD:
                compare(rows[first],initial[first],log,data,arrays,meta)
            save(first,meta,arrays)
    return stages


def record(folder: Path, args, phase: str, attempt: int, key: str) -> dict:
    return previous.record(folder,args.selection,phase,attempt,args.task,key)


def execute(rt, args, uuid: str) -> None:
    if args.phase=="freeze":
        check(not args.selection and not args.pilot and not args.resume, "Unrecognized freeze")
        panel.make_lock(OUT/args.backend,setup(args.backend),"E5 documented action history, original internal windows")
        print(sha(OUT/args.backend/"design.json"))
        return
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    cv2.setNumThreads(1)
    folder,cache,config = specification(args)
    task,attempt,phase = args.task,args.attempt,args.phase
    check(task in config["tasks"], "Unknown E5 task")
    progress = {}
    with h5py.File(e5.HOME/"datasets"/(TASKS[task]+".h5"),"r",swmr=True) as archive:
        for w in config["weights"]:
            with frozen(rt,task,w) as model:
                for d in config["draws"]:
                    key = kernel.name(task,w,d)
                    file = previous.cell_path(folder,phase,attempt,key)
                    header = dict(selection=args.selection,attempt=attempt,key=key)
                    origin,scale = source(config,task,w,d,archive,bool(args.pilot))
                    old = record(folder,args,phase,1,key) if attempt==2 else None
                    if file.exists():
                        cell = read(file)
                        check(args.resume and all(cell[k]==v for k,v in header.items()),"Cannot overwrite cell")
                        if phase=="world":
                            paired(cell["rows"],origin)
                            if old:
                                for m in live.WORLD:
                                    check(kernel.matched(old["rows"][m],cell["rows"][m])==cell["match"][m],
                                          "Unmatched resumed rollout")
                        else:
                            for name,saved in cell["stages"].items():
                                for part,files in saved["saved"]["arrays"].items():
                                    for field,digest0 in files.items():
                                        clips.load(cache/key/name/part/(field+".npy"),digest0)
                    elif phase=="world":
                        rows, timings = {},{}
                        for m in live.WORLD:
                            rows[m],timings[m] = live.evaluate(rt,model,archive,origin,scale,m,
                                                     config["workers"][task],args.backend=="nvidia")
                            live.validate(rows[m],origin,m)
                            print("Checked paper World",key,m,flush=True)
                        paired(rows,origin)
                        if old:
                            header["match"] = {k:kernel.matched(old["rows"][k],rows[k]) for k in live.WORLD}
                        clips.save(file,dict(header,rows=rows,timings=timings),False)
                    else:
                        a,b = [record(folder,args,"world",j,key) for j in (1,2)]
                        paired(a["rows"],origin)
                        for m in live.WORLD:
                            check(kernel.matched(a["rows"][m],b["rows"][m])==b["match"][m],"World drift")
                        with prior.simulator(task) as env:
                            groups = branches(rt,model,env,archive,origin,scale,a["rows"],cache/key,
                                              old["stages"] if old else None)
                        clips.save(file,dict(header,stages=groups),False)
                    progress[key] = sha(file)
                    print("Checked E5",phase,attempt,key,flush=True)
            del model
            torch.cuda.empty_cache()
    check(len(progress)==len(config["weights"])*len(config["draws"]) and config==specification(args)[2],
          "Source or code drift")
    receipt = dict(selection=args.selection,phase=phase,attempt=attempt,gpu=uuid,cells=progress)
    clips.save(folder/f"{phase}{attempt}-{task}.json",receipt,False)
    print("Verified E5",task,phase,attempt,len(progress),flush=True)


if __name__=="__main__":
    execute(runtime,previous.options(),gpu)
