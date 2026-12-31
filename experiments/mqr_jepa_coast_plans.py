"""Record original E1 or E5 Reacher plans separately from privileged simulator diagnostics."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_e5_runtime as paper


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", choices=("e1", "e5"), required=True)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pilot < 0:
        raise ValueError("Unknown pilot")
    return args


def boot(version: str) -> tuple:
    """Load one release only, before importing any of the other version's utilities."""
    if version == "e5":
        gpu = paper.device()
        return gpu, paper.start()
    from experiments import mqr_jepa_intact_eval as e1
    gpu = e1.bind_gpu()
    import eval as evaluator
    import utils
    paper.require(Path(evaluator.__file__).resolve() == paper.REF/"eval.py" and
                  Path(utils.__file__).resolve() == paper.REF/"utils.py", "Incorrect E1 source tree")
    return gpu, SimpleNamespace(eval=evaluator, utils=utils)


if __name__ == "__main__":
    cli = options()
    uuid, runtime = boot(cli.version)

from analysis import mqr_jepa_reacher_backend as backend
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_coast_sources as sources
from experiments import mqr_jepa_e5_study as e5

old, sha, task = sources.previous, sources.sha, "reacher"
fork, native = old.prior, old.prior.prior


def paths(version: str, pilot: int) -> tuple[Path, Path]:
    root, data = sources.paths(pilot)
    return root/version, data/version


def cameras(pilot: int) -> tuple:
    pilot = int(bool(pilot))
    root, data = sources.paths(pilot)
    root = root/"observations"
    spec = read(root/"design.json")
    book = sources.signed(root/"submitted.json")
    audit = sources.signed(root/"audit.json")
    with h5py.File(sources.SOURCE, "r", swmr=True) as f:
        check(spec == sources.design(pilot, f["ep_len"][:].astype(np.int64))
              and book["design"] == sha(root/"design.json")
              and audit["source"] == sha(root/"submitted.json")
              and book["batches"].keys() == audit["checks"].keys() == spec["origins"].keys(),
              "Missing source audit")
    return spec, book, data/"observations", sha(root/"audit.json")


def design(version: str, pilot: int, gpu: str) -> dict:
    spec, book, _, audit = cameras(pilot)
    files = [Path(__file__), Path(paper.__file__), Path(e5.__file__), Path(e5.control.__file__),
             Path(fork.__file__), Path(native.__file__), Path(backend.__file__),
             Path(sources.__file__), ROOT/"analysis/mqr_jepa_coast_plans.py",
             ROOT/"analysis/mqr_jepa_e5_study.py", ROOT/"analysis/mqr_jepa_temporal_replan.py",
             ROOT/"analysis/mqr_jepa_coast_sources_protocol.md", ROOT/"test_mqr_jepa_coast_plans.py"]
    model = (dict(runtime=paper.fingerprint(), shards=[paper.shard(task, w) for w in TRAIN])
             if version == "e5" else dict(runtime=old.e1.runtime_hashes(), manifest=sha(sources.HOME/"meta/e1_MANIFEST.json")))
    return dict(version=version, pilot=pilot, gpu=gpu, device=backend.nvidia_card(), model=model,
                sources=book["design"], audit=audit, weights=spec["weights"], scale=spec["scale"],
                files={str(p.relative_to(ROOT)):sha(p) for p in files}, torch=str(torch.__version__))


def processor(version: str, rt, scale: np.ndarray):
    module = rt.eval if version == "e1" else SimpleNamespace(
        swm=rt.eval.swm, img_transform=rt.eval.img_transform, BlockStandardScaler=rt.history.BlockStandardScaler)
    return fork.processor(module, scale)


def frozen(version: str, rt, w: int):
    return e5.frozen(rt, task, w) if version == "e5" else fork.kernel.load_model(rt.eval, task, w)


def math_mode(version: str):
    if version == "e5":
        return nullcontext()
    from sdpa_policy import sdpa_kernel_context
    return sdpa_kernel_context("math")


def solve(version: str, net, pre, current: np.ndarray, goal: np.ndarray, past: np.ndarray) -> tuple:
    """The policy only receives camera frames and the standard five-command history."""
    info = fork.input_batch(pre, current, goal, past)
    call = e5.observed if version == "e5" else fork.observed
    arrays, log, *_ = call(net, info, False)
    check(arrays["nominal"].shape == (len(past), 5, 10)
          and arrays["seen"].shape == (len(past), 7, 192), "Wrong native horizon")
    return arrays, log


def alive(hit: np.ndarray, stop: np.ndarray) -> np.ndarray:
    """The success flag distinguishes step-25 hits from valid second decisions."""
    check(hit.ndim == 1 and hit.shape == stop.shape and hit.dtype == np.bool_
          and np.issubdtype(stop.dtype, np.integer) and np.all((stop >= 1) & (stop <= 25))
          and np.all(hit | (stop == 25)), "Invalid prefix")
    return np.flatnonzero(~hit)


def mass(physics) -> np.ndarray:
    """Audit only. Materialize the two-joint inertia matrix without integrating."""
    import mujoco
    a = np.empty((2, 2), dtype=np.float64)
    try:
        mujoco.mj_fullM(physics.model.ptr, a, physics.data.ptr.qM)
    except TypeError:
        # Later MuJoCo bindings take (model, data, destination) instead.
        mujoco.mj_fullM(physics.model.ptr, physics.data.ptr, a)
    return a


def initial(data, origin: list) -> tuple:
    return native.initial(task, data, origin)


def prefix(env, data, starts: list, commands: np.ndarray, rgb: np.ndarray) -> tuple:
    """Execute to first hit. Return frontier frames and separate, non-policy audit arrays."""
    n = len(starts)
    hit = np.zeros(n, dtype=bool)
    stop = np.zeros(n, dtype=np.int64)
    path = np.zeros((n, 25, 2), np.float64)
    restored, frames, velocities, inertia = [], [], [], []
    for i, ori in enumerate(starts):
        native.reset(env, task, initial(data, ori), 11, i)
        restored.append(np.array_equal(env.render(), rgb[i]))
        for t, u in enumerate(commands[i]):
            _, _, success, truncated, _ = env.step(u.copy())
            check(not truncated, "Unexpected terminal")
            path[i, t] = env.env.physics.data.qpos
            stop[i] = t+1
            if success:
                hit[i] = True
                break
        if not hit[i]:
            frames.append(env.render().copy())
            velocities.append(env.env.physics.data.qvel.copy())
            inertia.append(mass(env.env.physics))
    slots = alive(hit, stop)
    raw = np.asarray(frames, np.uint8).reshape(len(slots), 224, 224, 3)
    evidence = dict(hit=hit, stop=stop, path=path, same_camera=np.asarray(restored, bool),
                    velocity=np.asarray(velocities, float).reshape(-1, 2),
                    inertia=np.asarray(inertia, float).reshape(-1, 2, 2))
    return slots, raw, evidence


def execute(env, data, starts: list, first: np.ndarray, slots: np.ndarray, plans: np.ndarray) -> tuple:
    """Full native replays to first hit, with no model calls on states past t25."""
    hit = np.zeros(len(slots), bool)
    stop = np.empty(len(slots), np.int64)
    coords = np.zeros((len(slots), 50, 2), float)
    for j, i in enumerate(slots):
        sequence = np.vstack([first[i], plans[j]])
        ok, path = native.execute(env, task, initial(data, starts[i]), 11, int(i), sequence)
        check(25 < len(path) <= 50 and (ok or len(path) == 50), "Wrong post-plan decision")
        hit[j], stop[j], coords[j, :len(path)] = ok, len(path), path
    return hit, stop, coords


def record(version: str, model, pre, env, data, starts: list, views: dict, scale: np.ndarray) -> tuple:
    first, log = solve(version, model, pre, views["rgb"], views["goal"], views["history"])
    u = inverse_transform(first["nominal"], scale)
    slots, rgb, evidence = prefix(env, data, starts, u, views["rgb"])
    if len(slots):
        second, detail = solve(version, model, pre, rgb, views["goal"][slots], u[slots, 20:25])
        v = inverse_transform(second["nominal"], scale)
    else:
        second, detail = {k:x[:0] for k,x in first.items()}, {}
        v = u[:0]
    visible = dict(history=views["history"], initial=first["seen"], command=u,
                   nominal=first["nominal"], slots=slots, current=second["seen"],
                   queue=v, proposed=second["nominal"], observed=rgb)
    win, t, positions = execute(env, data, starts, u, slots, v)
    check(np.array_equal(positions[:, :25], evidence["path"][slots]), "Replay differs before replanning")
    evidence.update(success=win, finish=t, trajectory=positions)
    return dict(first=log, second=detail), visible, evidence


def collect(args, gpu: str, rt) -> None:
    import cv2
    cv2.setNumThreads(1)
    version, pilot = args.version, args.pilot
    spec = design(version, pilot, gpu)
    folder, cache = paths(version, pilot)
    sources.seal(folder/"design.json", spec, False)
    cfg, book, view_cache, _ = cameras(pilot)
    scale = np.asarray(cfg["scale"], dtype=float)
    pre = processor(version, rt, scale)
    batches = {}
    with math_mode(version), h5py.File(sources.SOURCE, "r", swmr=True) as data, native.simulator(task) as env:
        env.reset(seed=41)
        env.render()
        gl = backend.graphics(env, "nvidia")
        model = backend.fingerprint(env)
        known = read(backend.output("nvidia"))
        check(gl == known["gl"] and model == known["facts"]["model"], "Unexpected renderer or physical model")
        for w in TRAIN:
            with frozen(version, rt, w) as net:
                for key, weight in cfg["weights"].items():
                    if weight != w:
                        continue
                    views = sources.load(view_cache/key, book["batches"][key])
                    logs, obs, truth = record(version, net, pre, env, data, cfg["origins"][key], views, scale)
                    batches[key] = dict(calls=logs, policy=sources.put(cache/"visible"/key, obs, args.verify),
                                        evidence=sources.put(cache/"evidence"/key, truth, args.verify))
                    print("Submitted unmodified plans", version, key, flush=True)
    check(design(version, pilot, gpu) == spec and batches.keys() == cfg["weights"].keys(),
          "Study changed or native input missing")
    sources.seal(folder/"submitted.json", dict(design=sha(folder/"design.json"), batches=batches,
                 renderer=gl, physics=model), args.verify)


if __name__ == "__main__":
    collect(cli, uuid, runtime)
