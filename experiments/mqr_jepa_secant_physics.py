"""Execute paired local interventions without exposing simulator fields to the world model."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from importlib.metadata import version
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_cube_reset as cube
from experiments import mqr_jepa_secant_inputs as initial

sha, save, native = initial.sha, initial.clips.save, initial.prior.prior
HORIZONS = (5, 15, 20, 25)
ARMS = (*initial.ARMS, "repeat")
DEVICE = {False: "4", True: "3"}


def roots(args) -> tuple[Path, Path]:
    check(not args.nvidia or args.task == "reacher", "Second renderer for Reacher only")
    label = "nvidia" if args.nvidia else "mesa"
    name = f"physics{args.pilot}" if args.pilot else "native"
    cache = initial.CACHE/name/args.task/label
    return (cache if args.pilot else initial.OUT/args.task/label), cache


def inputs(args) -> tuple[dict, Path, dict]:
    path, cache = initial.roots(args.task, 1 if args.pilot else 0)
    book = read(path/"submitted.json")
    cfg = read(path/"design.json")
    signatures = {k:sha(path/(k+".json")) for k in ("design","submitted","audit")}
    check(cfg["task"] == args.task and cfg["pilot"] == int(bool(args.pilot))
          and all(sha(ROOT/k) == v for k,v in cfg["producer"].items())
          and cfg["upstream"] == initial.e1.runtime_hashes()
          and signatures["design"] == book["design"]
          and read(path/"audit.json")["source"] == signatures["submitted"]
          and book["batches"].keys() == cfg["weights"].keys() == read(path/"audit.json")["batches"].keys(),
          "Input audit mismatch")
    if not args.pilot:
        for k in ("submitted","audit"):
            check(read(path/(k+".verified.json")) == dict(record=signatures[k]), "Single-pass inputs")
    return cfg, cache, book


def design(args) -> dict:
    import stable_worldmodel
    import ogbench

    cfg, cache, book = inputs(args)
    path, _ = initial.roots(args.task, 1 if args.pilot else 0)
    files = (Path(__file__), Path(cube.__file__), Path(initial.__file__), Path(native.__file__),
             Path(native.kernel.physics.__file__), ROOT/"analysis/mqr_jepa_secant_physics.py",
             ROOT/"test_mqr_jepa_secant_physics.py", ROOT/"analysis/mqr_jepa_secant_physics_protocol.md")
    swm = Path(stable_worldmodel.__file__).parent
    pkg = [swm/f for f in ("envs/two_room/env.py", "envs/pusht/env.py", "envs/ogbench/cube_env.py",
                            "envs/dmcontrol/reacher.py", "envs/dmcontrol/dmcontrol.py",
                            "envs/dmcontrol/custom_tasks/reacher.py", "wrapper/default.py")]
    pkg.append(Path(ogbench.__file__).parent/"manipspace/envs/manipspace_env.py")
    runtime = native.kernel.panel.environment()
    check(os.environ.get("MUJOCO_EGL_DEVICE_ID") == DEVICE[args.nvidia], "Different renderer")
    if args.nvidia:
        runtime["renderer"] = initial.prior.kernel.live.native.backend.nvidia_card()
    return dict(arms=list(ARMS), times=list(HORIZONS), task=args.task, pilot=args.pilot, nvidia=args.nvidia,
                resets=cube.RULE, runtime=runtime, mujoco=version("mujoco"),
                code={str(f.relative_to(ROOT)):sha(f) for f in files},
                packages={str(f.relative_to(swm.parent)):sha(f) for f in pkg},
                input={k:sha(path/(k+".json")) for k in ("design", "submitted", "audit")},
                origins=digest(np.asarray(cfg["origins"], np.int64)), batches=len(book["batches"]))


@contextmanager
def paired(env):
    """Pair Cube's otherwise missing random streams on every reset, before archive restoration."""
    original = type(env).reset

    def reset(obj, seed=None, options=None):
        check(type(seed) is int and 11 <= seed <= 110 and options is None, "Wrong reset call")
        return cube._seeded_reset(obj, original, 11, seed-11, seed, options)

    with patch.object(type(env), "reset", reset):
        yield


def snapshot(env, task: str) -> np.ndarray:
    """State at the reset boundary, including MuJoCo warm starts. Audit only."""
    if task == "pusht":
        return np.array([*env.agent.position, *env.agent.velocity, *env.block.position,
                         env.block.angle, *env.block.velocity, env.block.angular_velocity], np.float64)
    if task == "tworoom":
        return np.concatenate((env.agent_position.numpy(), env.target_position.numpy())).astype(float)
    import mujoco
    if task == "reacher":
        model, data = env.env.physics.model.ptr, env.env.physics.data.ptr
    else:
        model, data = env._model, env._data
    mask = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, mask), np.float64)
    mujoco.mj_getState(model, data, state, mask)
    check(np.isfinite(state).all(), "Bad restored state")
    return state


def effective(env, task: str, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log commands in the coordinate system immediately before actuator dynamics."""
    if task == "tworoom":
        return u.astype(float), np.clip(u.astype(float), -1., 1.)
    if task == "pusht":
        check(env.relative and env.action_scale == 100, "Different relative control")
        return u.astype(float), u.astype(float)
    if task == "reacher":
        model, raw = env.env.physics.model, env.env.physics.data.ctrl.copy()
    else:
        model, raw = env._model, env._data.ctrl.copy()
    limits = model.actuator_ctrlrange
    applied = np.where(np.asarray(model.actuator_ctrllimited, bool),
                       np.clip(raw, limits[:, 0], limits[:, 1]), raw)
    return raw, applied


def constrained(env, u: np.ndarray) -> np.ndarray:
    """Cube clips the desired world position and gripper opening before IK, not the input."""
    delta = env.unnormalize_action(u)
    goal = env._data.site_xpos[env._pinch_site_id]+delta[:3]
    grip = np.clip(env._data.qpos[env._gripper_opening_joint_id]/.8, 0., 1.)+delta[4]
    return np.r_[goal != np.clip(goal, *env._workspace_bounds), grip != np.clip(grip, 0., 1.)]


def color(env) -> np.ndarray:
    x = env.render().copy()
    check(x.shape == (224,224,3) and x.dtype == np.uint8, "Changed camera")
    return x


def branch(env, task: str, pair: tuple, index: int, cmd: np.ndarray) -> dict:
    """Stop at the first hit. Only an actual render can populate a time slot."""
    native.reset(env, task, pair, 97471+index-index%100, index%100)
    before, rgb = snapshot(env, task), color(env)
    images = np.zeros((len(HORIZONS),224,224,3), np.uint8)
    positions, raw, act, steps = [], [], [], []
    clipping = np.zeros((25,4), bool)
    sent = np.zeros_like(cmd)
    for t,u in enumerate(cmd, 1):
        if task == "cube":
            clipping[t-1] = constrained(env, u)
        if task == "reacher":
            time = float(env.env.physics.data.time)
        obs, _, won, truncated, _ = env.step(u.copy())
        check(not truncated, "Unexpected truncation")
        sent[t-1] = u
        r,a = effective(env, task, u)
        raw.append(r)
        act.append(a)
        steps.append(round((env.env.physics.data.time-time)/env.env.control_timestep()) if task=="reacher" else 1)
        positions.append(native.coordinates(env, task, obs))
        if t in HORIZONS:
            images[HORIZONS.index(t)] = color(env)
        if won:
            break
    check((won or t == 25) and (task != "reacher" or
          all(k == 2 or (i == t and won and k == 1) for i,k in enumerate(steps, 1))), "Bad internal repeat")
    def padded(arr):
        return np.pad(np.asarray(arr, float), ((0,25-t),(0,0)))
    return dict(restored=before, origin=rgb, frames=images, position=padded(positions), raw=padded(raw),
                effective=padded(act), clipped=clipping, sent=sent, stop=np.int16(t), success=np.bool_(won),
                inner=np.pad(np.asarray(steps, np.int8), (0,25-t)), present=np.asarray(HORIZONS)<=t)


def sample(env, task: str, pair: tuple, index: int, commands: np.ndarray) -> dict:
    check(commands.shape == (5,25,5 if task == "cube" else 2) and np.isfinite(commands).all()
          and commands.dtype == np.float32, "Invalid prospective plan")
    results = [branch(env, task, pair, index, commands[j]) for j in (0,1,2,3,4,0)]
    data = {k:np.stack([x[k] for x in results]) for k in results[0]}
    for k in ("restored", "origin"):
        check(all(np.array_equal(data[k][0], v) for v in data[k][1:]), "Different restoration "+k)
        data[k] = data[k][0]
    check(all(np.array_equal(v[0], v[-1]) for k,v in data.items() if k not in ("restored","origin")),
          "Zero-intervention replay drift")
    for k,v in data.items():
        if k not in ("restored", "origin"):
            data[k] = v[:-1].copy()
    return data


def store(path: Path, data: dict, verify: bool) -> dict:
    """Keep RGB compact, including structural zeros. Sign decoded arrays, not ZIP timestamps."""
    signed = {k:digest(x) for k,x in data.items()}
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as f:
            check(set(f.files) == set(data) and all(digest(f[k]) == v for k,v in signed.items()),
                  "Changed native trajectories")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pending")
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            for k,v in data.items():
                with z.open(k+".npy", "w") as f:
                    np.save(f, v, allow_pickle=False)
        tmp.rename(path)
    return signed


def jobs(args, worker: int) -> tuple:
    cfg, cache, book = inputs(args)
    batches = []
    for i,(key,w,s) in enumerate(initial.batches(bool(args.pilot))):
        if i % args.workers != worker:
            continue
        sig = book["batches"][key]["arrays"]["commands"]
        u = initial.clips.load(cache/key/"commands.npy", sig)
        batches.append((key, s.start, cfg["origins"][s], u))
    return args.task, batches


def collect_worker(item: tuple) -> dict:
    import h5py
    import hdf5plugin  # noqa: F401
    import cv2
    cv2.setNumThreads(1)
    args, worker = item
    task, batches = jobs(args, worker)
    _, cache = roots(args)
    result = {}
    with native.simulator(task) as env, paired(env) if task=="cube" else nullcontext(), \
            h5py.File(initial.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as f:
        for key, first, starts, commands in batches:
            values = [sample(env, task, native.initial(task, f, origin), first+j, u)
                      for j,(origin,u) in enumerate(zip(starts,commands,strict=True))]
            rows = {k:np.stack([v[k] for v in values]) for k in values[0]}
            signed = store(cache/(key+".npz"), rows, args.verify)
            result[key] = dict(commands=digest(commands), arrays=signed)
            print("Submitted native responses", task, key, flush=True)
    return result


def parallel(args, fn) -> dict:
    items = [(args,i) for i in range(args.workers)]
    if args.workers == 1:
        return fn(items[0])
    with ProcessPoolExecutor(max_workers=len(items), mp_context=get_context("spawn")) as pool:
        return {k:v for block in pool.map(fn, items) for k,v in block.items()}


def write(path: Path, data: dict, verify: bool) -> None:
    save(path, data, verify)
    if verify:
        save(path.with_suffix(".verified.json"), dict(record=sha(path)), False)


def collect(args) -> None:
    folder, cache = roots(args)
    spec = design(args)
    save(folder/"design.json", spec, args.verify)
    result = parallel(args, collect_worker)
    check(spec == design(args) and len(result) == spec["batches"], "Incomplete physics")
    write(folder/"submitted.json", dict(design=sha(folder/"design.json"), batches=result), args.verify)
    print("Verified native responses", args.task, len(result), flush=True)


def options(description: str):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--nvidia", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", type=int, default=0)
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(1 <= args.workers <= 8 and args.pilot >= 0 and (not args.pilot or args.workers == 1),
          "Unsupported process count or pilot")
    return args


if __name__ == "__main__":
    collect(options(__doc__))
