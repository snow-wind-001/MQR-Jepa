"""Two projected JEPA responses in the native 50-step development environments."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_attribution as audit
from analysis.mqr_jepa_intact_audit import TASKS, check, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_temporal_replan as fork
from mqr.jepa import temporal_response as policy

prior, kernel, sha, clips = fork.prior, fork.kernel, fork.sha, fork.clips
OUT, CACHE = prior.OUT/"response", prior.CACHE/"response"
ARMS = policy.VARIANTS
FIRST = tuple(dict.fromkeys(v.first for v in ARMS.values()))
GRID = fork.grid


def root(scope: str, pilot: int) -> tuple:
    cache = CACHE/(f"pilot{pilot}" if pilot else "native")/scope
    return cache if pilot else OUT/scope, cache


def design(gpu: str, scope: str, pilot: int) -> dict:
    parent = fork.root(scope, False)[0]
    _, _, signatures = audit.released(parent)
    spec = fork.design(gpu, scope, False)
    check(spec == read(parent/"design.json"), "Previous paired controls drifted")
    files = [Path(__file__), Path(fork.__file__), Path(policy.__file__), Path(audit.__file__),
             ROOT/"analysis/mqr_jepa_temporal_response.py", ROOT/"analysis/mqr_jepa_response_reference.py",
             ROOT/"analysis/mqr_jepa_temporal_response_protocol.md", ROOT/"test_mqr_jepa_temporal_response.py",
             ROOT/"test_mqr_jepa_response_audit.py"]
    return dict(gpu=gpu, scope=scope, pilot=pilot, parent=signatures, reference=sha(parent/"design.json"),
                grid=[list(p) for p in GRID(scope, bool(pilot))], primary="ring",
                arms={k:asdict(v) for k,v in ARMS.items()},
                code={str(p.relative_to(ROOT)):sha(p) for p in files})


def record(plan: policy.Plan | None, path: policy.Path) -> dict:
    fields = plan._asdict() if plan is not None else {"actions":path.command}
    return {k:x.detach().cpu().numpy() for k,x in fields.items()}


def first_plans(model, seen: np.ndarray, nominal: np.ndarray) -> tuple:
    """Replay the certified image proposal once and commit all first-stage responses."""
    path, goal, leaves = prior.graph(model, seen, nominal, "cuda")
    data, memories = {}, {}
    for j, first in enumerate(FIRST):
        active = {k:v for k,v in ARMS.items() if v.first == first}
        variant = next(iter(active.values()))
        plan = policy.decide(path, goal, leaves, variant, retain_graph=j+1 < len(FIRST))
        data[first] = record(plan, path)
        for k,v in active.items():
            memories[k] = policy.Episode.store(path, plan, v) if v.feedback != "off" else None
    return data, memories


def execute_first(env, archive, base: dict, stats: np.ndarray, committed: dict) -> None:
    """Execute each distinct prefix up to its first real success, retaining t25 for survivors."""
    task = base["task"]
    commands = inverse_transform(committed["actions"], stats)
    stops, hits, positions = [], [], []
    for i, origin in enumerate(base["starts"]):
        pair = prior.initial(task, archive, origin)
        hit, path = prior.execute(env, task, pair, base["eval_seed"], i, commands[i])
        stops.append(len(path))
        hits.append(hit)
        positions.append(np.pad(path, ((0, 25-len(path)), (0, 0)), mode="edge"))
    committed.update(stops=np.asarray(stops), hits=np.asarray(hits), positions=np.stack(positions))


def execute_second(model, env, archive, base: dict, stats: np.ndarray, pre, first: str,
                   committed: dict, memories: dict) -> tuple:
    """Make the second decision using the actual endpoint and command history only."""
    slots, commands, rgb = fork.boundary(env, archive, base, committed, stats)
    arms = {name:v for name,v in ARMS.items() if v.first == first}
    log = dict(slots=slots, inputs={}, calls={})
    result = dict(prefix=committed, live={})
    if slots:
        target = fork.frames(archive, [base["starts"][i] for i in slots], 25)
        history = commands[slots, -5:].copy()
        info = fork.input_batch(pre, rgb, target, history)
        data, diag, path, goal, leaves = fork.observed(model, info, any(v.second!="direct" for v in arms.values()))
        log.update(diag)
        result["live"].update(data, rgb=rgb, target=target, history=history)
        for j, (name,v) in enumerate(arms.items()):
            plan = policy.decide(path, goal, leaves, v, previous=memories[name], slots=slots,
                                 retain_graph=j+1 < len(arms))
            result[name] = record(plan, path)
    else:
        result.update({name:dict(actions=committed["actions"][:0]) for name in arms})
    for name in arms:
        item = result[name]
        item.update(fork.complete(env, archive, base, stats, committed, slots, commands, item["actions"]))
    return log, result


def obtain(args) -> None:
    gpu = fork.e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    scope = args.scope
    folder, cache = root(scope, args.pilot)
    config = design(gpu, scope, args.pilot)
    clips.save(folder/"design.json", config, args.verify)
    file = folder/"submitted.json"
    submitted = dict(design=sha(folder/"design.json"), batches={})
    before = read(file)["batches"] if args.verify else {}
    repeats = {}
    with sdpa_kernel_context("math"):
        for task,w in GRID(scope, bool(args.pilot)):
            base, stats, seen, u = prior.starts(task, w, scope=="nvidia")
            identity = read(prior.files(task, w, scope=="nvidia")[1])["trace"]["identity_latents"]
            key = kernel.name(task, w, base["eval_seed"])
            results = submitted["batches"][key] = {}
            pre = fork.processor(evaluator, stats)
            with (kernel.load_model(evaluator, task, w) as model, prior.simulator(task) as env,
                  h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as source):
                archive = fork.view(task, source, base["starts"])
                prefixes, memories = first_plans(model, seen, u)
                for first in FIRST:
                    committed = prefixes[first]
                    execute_first(env, archive, base, stats, committed)
                    log, arrays = execute_second(model, env, archive, base, stats, pre, first, committed, memories)
                    if first == "direct":
                        fork.check_direct(base, identity[-1], log["slots"], arrays["live"], log, arrays[first])
                    latest = {}
                    results[first] = fork.write_case(cache/key/first, log, arrays, task, args.verify,
                                                     before[key][first] if args.verify else None, latest)
                    if latest:
                        repeats.setdefault(key, {})[first] = latest
                    print("Submitted response", key, first, flush=True)
            del model, memories
            torch.cuda.empty_cache()
    check(config == design(gpu, scope, args.pilot), "Changed response study")
    clips.save(file, submitted, args.verify)
    if args.verify:
        if repeats:
            clips.save(folder/"cube_positions.json", repeats, False)
        clips.save(folder/"submitted.verified.json", dict(record=sha(file)), False)
    print("Verified response", scope, len(submitted["batches"]), len(ARMS), flush=True)


def options(description: str) -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--scope", choices=("planar", "cube", "nvidia"), default="planar")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot", type=int, default=0)
    mode.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.pilot < 0:
        cli.error("Pilot index must be nonnegative")
    return args


if __name__ == "__main__":
    obtain(options(__doc__))
