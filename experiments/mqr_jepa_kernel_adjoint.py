"""Paired World control and native suffix branches for the common four-task innovation rule."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_audit as records
from analysis.mqr_jepa_arrival_live import unpack_array
from analysis.mqr_jepa_intact_audit import TRAIN, EVAL, TASKS, read, check, digest
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_kernel_physics as physics
from experiments import mqr_jepa_kernel_world as live
from experiments import mqr_jepa_patch_replan as previous
from experiments import mqr_jepa_reacher_sensitivity as native

e1, method = live.e1, live.method
HOME, sha = e1.DEFAULT_HOME, e1.sha256_file
PARENTS = {"mesa":native.PARENT, "nvidia":"2e7e052a75cfa98bd2c75658f012b2ce45f7369c53abc7c8375f7cca845d1a9e"}
REFERENCE = {"mesa":native.MESA, "nvidia":native.DEST}
OUT = native.MESA.parent/"e1_kernel_adjoint"
PRIMARY = "ring"
ARMS = ("direct", *method.ARMS)
PILOT = HOME/"cache/kernel-adjoint"


def name(task: str, weight: int, draw: int) -> str:
    return f"{task}-s{weight}-e{draw}"


def setup(backend: str) -> dict:
    root = REFERENCE[backend]
    parent = panel.selection(root, PARENTS[backend])
    check(parent["code"] == panel.sources() and parent["runtime"] == panel.environment(),
          "Changed E1 inputs or runtime")
    if backend == "nvidia":
        check(parent["device"] == live.native.backend.nvidia_card(), "Non-matching EGL device")
    tasks = list(TASKS) if backend == "mesa" else ["reacher"]
    paths = [Path(__file__), Path(live.__file__), Path(physics.__file__), Path(method.__file__),
             Path(previous.__file__), Path(previous.observer.cached.__file__),
             Path(live.measure.__file__), Path(live.measure.stopping.__file__),
             Path(live.native.__file__), Path(live.native.backend.__file__), Path(native.__file__),
             ROOT/"mqr/jepa/adjoint_control.py", ROOT/"analysis/mqr_jepa_adjoint_control.py",
             ROOT/"analysis/mqr_jepa_kernel_adjoint_protocol.md",
             ROOT/"analysis/mqr_jepa_kernel_adjoint.py", ROOT/"analysis/mqr_jepa_kernel_reference.py",
             ROOT/"analysis/mqr_jepa_consistency.py", ROOT/"analysis/mqr_jepa_intact_guarded.py",
             ROOT/"analysis/mqr_jepa_arrival_live.py", ROOT/"test_mqr_jepa_orthogonal_innovation.py",
             ROOT/"test_mqr_jepa_kernel_adjoint.py"]
    if backend == "mesa":
        paths.append(previous.prior.directory("published")/"receipts.json")
    cells = {}
    for task,w,d in product(tasks, TRAIN, EVAL):
        key = name(task,w,d)
        cells[key] = {m:sha(root/f"official-{key}-{m}.json") for m in ("direct","identity")}
    return dict(backend=backend, source=PARENTS[backend], cells=cells, tasks=tasks,
                weights=list(TRAIN), draws=list(EVAL), workers=parent["design"]["workers"],
                controls=list(ARMS), primary=PRIMARY, world=[PRIMARY], live_from=36,
                code={str(p.relative_to(ROOT)):sha(p) for p in paths})


def bind(backend: str, selection: str) -> dict:
    lock = panel.selection(OUT/backend, selection)
    check(lock["code"] == panel.sources() and lock["runtime"] == panel.environment()
          and lock["design"] == setup(backend), "Different kernel trial")
    return lock["design"]


def references(design: dict, task: str, w: int, draw: int) -> tuple:
    key = name(task,w,draw)
    source = REFERENCE[design["backend"]]
    rows = []
    for m,signature in design["cells"][key].items():
        f = source/f"official-{key}-{m}.json"
        check(sha(f) == signature, "Changed reference cell")
        panel.bind_cell(source,f.name,design["source"])
        row = read(f)
        records.check_cell(row)
        check((row["task"],row["train_seed"],row["eval_seed"],row["mode"]) == (task,w,draw,m),
              "Wrong reference")
        rows.append((m,row))
    base, identity = (dict(rows)[m] for m in ("direct","identity"))
    panel.validate_pair(base, identity)
    return base, identity


def normalization(task: str, archive, pilot: bool):
    """Never read the entire PushT action column. Other tasks use their original scaler."""
    from sklearn.preprocessing import StandardScaler

    if task == "pusht":
        spec, book = previous.development() if pilot else previous.audited("published")
        return previous.scaler(next(iter(spec["inputs"].values())), next(iter(book.values())))
    check(not pilot and task in TASKS, "Pilot must use the old PushT development panel")
    actions = archive["action"][:]
    return StandardScaler().fit(actions[~np.isnan(actions).any(axis=1)])


def fingerprint(model: torch.nn.Module) -> dict:
    return {k:digest(v.detach().cpu().numpy()) for k,v in model.state_dict().items()}


@contextmanager
def load_model(evaluator, task: str, w: int):
    model = evaluator.swm.wm.utils.load_pretrained(e1.checkpoint(HOME, task, w), cache_dir=HOME)
    model = model.eval().requires_grad_(False).to("cuda")
    before = fingerprint(model)
    try:
        yield model
        check(before == fingerprint(model), "Changed frozen weights or buffers")
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def save(file: Path, data: dict, verify: bool) -> None:
    if verify:
        check(read(file) == data, f"Different repeat in {file.name}")
    else:
        panel.create(file, data)


def split_logs(folder: Path, phase: str, attempt: int, key: str) -> Path:
    return folder/(phase+str(attempt))/(key+".json")


def matched(a: dict, b: dict) -> dict:
    """Require identical live tensors and stopping. Allow only tiny Cube integration variation."""
    check(a.keys() == b.keys() and all(a[k] == b[k] for k in a if k != "physical"),
          "World repeats differ in control, outcomes or reset")
    if a["task"] != "cube":
        check(a["physical"] == b["physical"], "Different simulated path")
        return dict(different=0, maximum=0.)
    n, gap = 0, 0.
    for x,y in zip(a["physical"],b["physical"],strict=True):
        check(all(x[k] == y[k] for k in ("slot","initial","target")) and len(x["after"]) == len(y["after"]),
              "Different Cube initial coordinates, goals or stops")
        n += int(x["integration"] != y["integration"])
        gap = max(gap,float(np.abs(np.asarray(x["after"])-y["after"]).max()))
    check(gap <= 1.e-8, "Unmatched Cube dynamics")
    return dict(different=n, maximum=gap)


@torch.enable_grad()
def proposals(model: torch.nn.Module, updates: list) -> tuple:
    """Rebuild the fixed nominal graph for offline interventions, without re-running the actor."""
    first = updates[0]
    start, u = unpack_array(first["seen"]), unpack_array(first["nominal"])
    if len(updates) == 1:
        return {k:np.empty((0,5,u.shape[2]),np.float32) for k in ARMS}, {}
    def tensor(x):
        return torch.as_tensor(x, device="cuda")
    support = method.Path(tensor(start[:,0]),tensor(start[:,2:]),tensor(u))
    second = updates[1]
    observed = tensor(unpack_array(second["seen"]))
    blocks = tensor(unpack_array(second["nominal"]))
    z = observed[:, :1].contiguous()
    a = torch.zeros_like(blocks[:, :1])
    leaves = []
    for i in range(5):
        cmd = blocks[:,i].contiguous().detach().requires_grad_()
        leaves.append(cmd)
        z,a = model.rollout_one_step(z,cmd,a,model.predictor.pos_embedding.size(1))
    check(torch.equal(z[:,1:],observed[:,2:]), "Nominal path differs from live World")
    path = method.Path(observed[:,0], z[:,1:], torch.stack(leaves,1))
    plans, log = {"direct":blocks.cpu().numpy()}, {}
    for arm in method.ARMS:
        key = method.remember(support,arm)
        upd = method.revise(key,second["slots"],path,observed[:,1],leaves,
                            retain_graph=arm != method.ARMS[-1])
        log[arm] = live.details(upd)
        plans[arm] = upd.actions.cpu().numpy()
        if arm == PRIMARY:
            check(all(v == second[k] for k,v in log[arm].items()), "Changed intervention or gradient")
        if arm.endswith("_grad"):
            base = log[arm.removesuffix("_grad")]
            check(all(base[k] == log[arm][k] for k in ("loss","factor","beta")),
                  "A backward intervention changed the forward values")
    return plans, log


def run_task(folder: Path, design: dict, selection: str, task: str, phase: str, attempt: int,
             resume: bool, pilot: bool) -> None:
    gpu = e1.bind_gpu()
    import cv2
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    check(task in design["tasks"] and phase in ("world","branch") and attempt in (1,2),
          "Invalid collection request")
    backend = design["backend"]
    if pilot:
        _, trial = previous.development()
        example = next(iter(trial.values()))["reference"]
    else:
        check(gpu == panel.environment()["gpu"], "Wrong GPU")
    signatures = {}
    world_run = phase == "world"
    if not world_run:
        parents = [read(folder/f"world{i}-{task}.json") for i in (1,2)]
        check(all(p["selection"] == selection for p in parents), "Both World passes required")
    if attempt == 2:
        first = read(folder/f"{phase}1-{task}.json")
        check(first["selection"] == selection, "Inconsistent previous pass")
    # Match SWM's read-only handle when it opens the same archive during World.evaluate.
    with h5py.File(HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as archive, sdpa_kernel_context("math"):
        scaler = normalization(task,archive,pilot)
        for w in design["weights"]:
            with load_model(evaluator, task, w) as model:
                for draw in design["draws"]:
                    base, identity = (example, None) if pilot else references(design,task,w,draw)
                    key = name(task,w,draw)
                    target = split_logs(folder,phase,attempt,key)
                    old = split_logs(folder,phase,1,key)
                    if attempt == 2:
                        check(sha(old) == first["cells"][key], "Previous submission changed")
                    if target.exists():
                        check(resume and not pilot, "Use resume only for interrupted collection")
                        data = read(target)
                        check(data["selection"] == selection and data["key"] == key
                              and data["attempt"] == attempt, "Wrong resumed record")
                        if world_run:
                            live.validate(data["row"],base,identity)
                        elif attempt == 2:
                            check(data["result"] == read(old)["result"], "Different branch repeat")
                    elif world_run:
                        with torch.inference_mode():
                            row,timing = live.evaluate(evaluator,model,base,scaler,design["workers"][task],
                                                       backend == "nvidia")
                        live.validate(row,base,identity)
                        data = dict(selection=selection, key=key, attempt=attempt, row=row, timing=timing)
                        if attempt == 2:
                            data["comparison"] = matched(read(old)["row"],row)
                        save(target,data,False)
                    else:
                        paths = [split_logs(folder,"world",i,key) for i in (1,2)]
                        check(all(sha(path) == p["cells"][key] for path,p in zip(paths,parents,strict=True)),
                              "Changed World commit")
                        a,b = [read(path)["row"] for path in paths]
                        matched(a,b)
                        live.validate(a,base,identity)
                        plans, log = proposals(model,a["trace"]["updates"])
                        with physics.simulator(task) as env:
                            values = physics.branches(archive,env,base,a,plans)
                        result = dict(updates=log, episodes=values)
                        if attempt == 2:
                            check(read(old)["result"] == result, "Non-reproducible intervention")
                        save(target,dict(selection=selection,key=key,attempt=attempt,result=result),False)
                    signatures[key] = sha(target)
                    print("Checked kernel",phase,attempt,key,flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    receipt = dict(selection=selection, phase=phase, attempt=attempt, gpu=gpu, cells=signatures)
    if not pilot:
        check(bind(backend,selection) == design, "Trial changed during execution")
    path = folder/f"{phase}{attempt}-{task}.json"
    save(path, receipt, resume and path.exists())
    print("Verified kernel submissions",task,phase,attempt,len(signatures),flush=True)


def pilot_spec() -> dict:
    spec,_ = previous.development()
    return dict(backend="mesa",tasks=["pusht"],weights=spec["weights"],draws=spec["draws"],workers={"pusht":1})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","world","branch"))
    parser.add_argument("--backend",choices=tuple(REFERENCE),default="mesa")
    parser.add_argument("--task",choices=tuple(TASKS))
    parser.add_argument("--attempt",type=int,choices=(1,2))
    parser.add_argument("--pilot",type=int)
    parser.add_argument("--selection")
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    if args.phase == "freeze":
        check(not any((args.task,args.attempt,args.pilot,args.selection,args.resume)), "Unplanned freeze options")
        path = OUT/args.backend
        panel.make_lock(path,setup(args.backend),"One orthogonal innovation and bounded adjoint on all E1 tasks")
        print("Locked kernel",args.backend,sha(path/"design.json"),flush=True)
    elif args.pilot:
        check(args.pilot > 0 and not args.selection and args.task == "pusht" and args.backend == "mesa"
              and not args.resume, "A pilot must use a separate development folder")
        run_task(PILOT/str(args.pilot),pilot_spec(),"pilot","pusht",args.phase,args.attempt,False,True)
    else:
        config = bind(args.backend,args.selection)
        run_task(OUT/args.backend,config,args.selection,args.task,args.phase,args.attempt,args.resume,False)
