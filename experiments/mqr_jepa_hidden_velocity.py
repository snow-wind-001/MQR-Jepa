"""Freeze both archived Direct proposals and intervene only on unobserved velocity."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import product
import json
import multiprocessing
from pathlib import Path
import sys
from unittest.mock import patch

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_counts as counts
from analysis import mqr_jepa_temporal_world as verified
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform

study = verified.run
prior, sha, home = study.prior, counts.sha, study.clips.HOME
OUT = counts.BASE / "hidden_velocity"
GROUPS = {"e1": "temporal_world", "e5": "e5_study"}
TASK_BACKENDS = {"pusht": "mesa", "reacher": "nvidia"}
HORIZONS = (1, 5, 10, 20)


def root(pilot: int) -> Path:
    return home / f"cache/hidden_velocity/pilot{pilot}" if pilot else OUT


def seal(path: Path, item: dict, verify: bool) -> None:
    """Append a receipt for a matching second pass without replacing prior evidence."""
    if verify:
        check(read(path) == item, f"Repeated physical replay differs at {path}")
        item = {"record": sha(path)}
        path = path.with_suffix(".verified.json")
    if path.exists():
        check(read(path) == item, f"Evidence conflict at {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(item, sort_keys=True, allow_nan=False, indent=2)
    with path.open("x") as f:
        f.write(payload + "\n")


def locations(version: str, task: str, pilot: int) -> tuple[Path, Path]:
    cache = study.CACHE if version == "e1" else home / "cache/e5-causal"
    backend = TASK_BACKENDS[task]
    if pilot:
        folder = cache / "pilot1" / backend / task
        return folder, folder / "cache"
    label = "formal" if version == "e1" else "public"
    return counts.BASE / counts.BRANCHES[GROUPS[version]] / backend, cache / label / backend


def design(pilot: int) -> dict:
    code = [Path(__file__), Path(counts.__file__), Path(verified.__file__), Path(prior.__file__),
            Path(verified.replay.__file__), Path(prior.kernel.physics.__file__),
            ROOT / "analysis/mqr_jepa_hidden_velocity_protocol.md",
            ROOT / "analysis/mqr_jepa_hidden_velocity.py", ROOT / "test_mqr_jepa_hidden_velocity.py"]
    sources = {}
    for version, task in product(GROUPS, TASK_BACKENDS):
        folder, _ = locations(version, task, pilot)
        info = {}
        if not pilot:
            backend = TASK_BACKENDS[task]
            _, evidence, _, _, _ = counts.inputs(GROUPS[version], backend)
            recount = counts.signed(folder / "recount.json")
            check(recount["inputs"] == evidence and recount["code"] == sha(Path(counts.__file__)),
                  "No cleared four-task record")
            info["recount"] = sha(folder / "recount.json")
        for i in (1, 2):
            for kind in ("branch", "world"):
                entry = folder / f"{kind}{i}-{task}.json"
                info[entry.name] = sha(entry)
        sources[f"{version}-{task}"] = info
    return dict(pilot=pilot, sources=sources, horizons=list(HORIZONS),
                files={str(p.relative_to(ROOT)): sha(p) for p in code})


def jobs(pilot: int) -> list[tuple]:
    return [(v, t, w, d, pilot) for v, t in product(GROUPS, TASK_BACKENDS)
            for w in ((0,) if pilot else counts.WEIGHTS)
            for d in ((prior.DATA[t][1],) if pilot else counts.DRAWS)]


def archived(folder: Path, name: str, task: str, key: str, selection: str) -> dict:
    book = read(folder / f"{name}-{task}.json")
    path = folder / name / f"{key}.json"
    check(book["cells"][key] == sha(path) and book["selection"] == selection, "Changed input cell")
    row = read(path)
    check((row["key"], row["selection"], row["attempt"]) == (key, selection, int(name[-1])),
          "Input crossing")
    return row


def complete(first: np.ndarray, last: np.ndarray, slots: list, scale: np.ndarray,
             stops: np.ndarray, sent: np.ndarray) -> np.ndarray:
    """Reconstruct upfront [N,50,2] plans. Missing second solves remain explicitly NaN."""
    n = len(first)
    check(first.shape == (n, 5, 10) and last.shape == (len(slots), 5, 10)
          and scale.shape == (2, 2) and np.all(scale[1] > 0.) and stops.shape == (n,)
          and np.issubdtype(stops.dtype, np.integer) and np.all((1 <= stops) & (stops <= 50))
          and slots == np.flatnonzero(stops > 25).tolist(), "Invalid second-solve mask")
    full = np.full((n, 50, 2), np.nan, dtype=np.float32)
    full[:, :25] = inverse_transform(first, scale)
    if slots:
        full[slots, 25:] = inverse_transform(last, scale)
    mask = np.arange(50) < stops[:, None]
    check(sent.shape == full.shape and np.array_equal(full[mask], sent[mask])
          and np.isfinite(full[:, :25]).all() and np.isfinite(full[slots]).all()
          and (sent[~mask] == 0.).all(), "Changed archived commands or padding")
    return full


def source(job: tuple, data) -> tuple:
    version, task, w, draw, pilot = job
    folder, cache = locations(version, task, pilot)
    key = f"{task}-s{w}-e{draw}"
    selection = "" if pilot else counts.SIGNATURES[GROUPS[version], TASK_BACKENDS[task]]
    stages = [archived(folder, f"branch{j}", task, key, selection)["stages"] for j in (1, 2)]
    head = "first" if version == "e1" else "origin"
    _, a = verified.load_group(cache/key, head, *stages, task)
    log, b = verified.load_group(cache/key, "direct", *stages, task)
    if pilot:
        entry, scale = prior.starts(task, w, task == "reacher")[:2]
    else:
        config = read(folder / "design.json")["design"]
        entry = study.kernel.references(config, task, w, draw)[0]
        scaler = study.kernel.normalization(task, data, False)
        scale = np.stack([scaler.mean_, scaler.scale_])
    if version == "e5":
        worlds = [archived(folder, f"world{j}", task, key, selection)["rows"]["direct"] for j in (1, 2)]
        check(all(m["starts"] == entry["starts"] and np.array_equal(scale, m["scale"])
                  for m in worlds), "Different E5 starts or scaling")
    else:
        worlds = [entry]
    row = b["direct"]
    slots = log["slots"]
    first = a["direct"]
    plans = complete(first["actions"], row["actions"], slots, scale, row["stops"], row["sent"])
    check(first["hits"].tolist() == (row["stops"] <= 25).tolist()
          and np.array_equal(first["stops"], row["stops"].clip(max=25))
          and np.array_equal(row["actions"], b["live"]["nominal"])
          and np.array_equal(b["live"]["history"], plans[slots, 20:25])
          and len(entry["starts"]) == 100, "Inconsistent planning inputs")
    for m in worlds:
        issued = executed(m)
        check(m["trace"]["live_steps"] == row["stops"].tolist()
              and m["episode_successes"] == row["hits"].tolist()
              and all(np.array_equal(plans[i, :t], issued[:t, i]) for i, t in enumerate(row["stops"])),
              "Native and World commands differ")
    if not pilot:
        cell = counts.signed(folder / f"audit-{task}.json")["cells"][key]
        ref = cell["summary"]["direct"]
        check(entry["starts"] == cell["starts"] and row["stops"].tolist() == ref["stops"]
              and row["hits"].tolist() == ref["hits"] and digest(row["sent"]) == ref["delivered"],
              "Released Direct differs")
    return entry["starts"], plans, row


def velocity(env, task: str) -> np.ndarray:
    if task == "pusht":
        return np.array([*env.block.velocity, env.block.angular_velocity], dtype=np.float64)
    return env.env.physics.data.qvel.copy()


def install(env, task: str, value: np.ndarray) -> None:
    """Set velocity, refreshing DM Control's Euler cache without advancing time."""
    check(value.shape == ((3,) if task == "pusht" else (2,)) and np.isfinite(value).all(),
          "Wrong velocity dimensions")
    if task == "pusht":
        env.block.velocity = tuple(value[:2])
        env.block.angular_velocity = float(value[2])
    else:
        import mujoco

        physics = env.env.physics
        state = physics.data
        clock, q, u = state.time, state.qpos.copy(), state.ctrl.copy()
        state.qvel[:] = value
        mujoco.mj_step1(physics.model.ptr, state.ptr)
        check(clock == state.time and np.array_equal(q, state.qpos) and np.array_equal(u, state.ctrl),
              "Velocity update advanced the simulator")
    check(np.array_equal(velocity(env, task), value), "Velocity installation failed")


def extend(env, task: str):
    """Suppress only the DM Control goal termination on a separate shadow trajectory."""
    if task == "reacher":
        return patch.object(env.env.task, "get_termination", return_value=None)
    return nullcontext()


def shadow(env, task: str, pair: tuple, draw: int, slot: int, commands: np.ndarray, k: int) -> np.ndarray:
    check(k in HORIZONS and commands.shape == (25, 2), "Unexpected shadow horizon")
    prior.reset(env, task, pair, draw, slot)
    with extend(env, task):
        for j, u in enumerate(commands):
            if j == 25-k:
                install(env, task, np.zeros_like(velocity(env, task)))
            env.step(u.copy())
    return velocity(env, task)


def variants(task: str, actual: np.ndarray) -> dict:
    check(actual.shape == ((3,) if task == "pusht" else (2,)), "Wrong physical channel")
    result = {"writeback": actual.copy(), "zero": np.zeros_like(actual)}
    if task == "pusht":
        result["no_spin"] = actual * [1., 1., 0.]
        result["no_slide"] = actual * [0., 0., 1.]
    return result


def intervention(env, task: str, pair: tuple, draw: int, i: int, plan: np.ndarray, prefix: np.ndarray,
                 new: np.ndarray, actual: np.ndarray) -> dict:
    hit, path = prior.execute(env, task, pair, draw, i, plan[:25])
    check(not hit and np.array_equal(path, prefix) and np.array_equal(actual, velocity(env, task)),
          "Mismatched branch point")
    install(env, task, new)
    points = []
    for t, action in enumerate(plan[25:], 26):
        obs, _, hit, truncated, _ = env.step(action.copy())
        check(not truncated, "Unexpected truncation")
        points.append(prior.coordinates(env, task, obs))
        if hit:
            break
    return dict(velocity=new.tolist(), stop=t, hit=bool(hit), suffix=digest(np.array(points, dtype=float)))


def cell(job: tuple) -> tuple:
    version, task, w, draw, _ = job
    trajectories = []
    with h5py.File(home / "datasets" / (TASKS[task]+".h5"), "r", swmr=True) as f, prior.simulator(task) as env:
        starts, plans, ref = source(job, f)
        for i, origin in enumerate(starts):
            pair = prior.initial(task, f, origin)
            t = int(ref["stops"][i])
            success, path = prior.execute(env, task, pair, draw, i, plans[i, :t])
            check(success == ref["hits"][i] and np.array_equal(path, ref["positions"][i, :t]),
                  "Direct reset, hit or position mismatch")
            row = dict(slot=i, origin=origin, hit=success, stop=t, issued=digest(plans[i, :t]),
                       initial=[digest(np.asarray(z)) for z in (*pair[0], pair[1])]
                       if task == "reacher" else [digest(p) for p in pair])
            if t > 25:
                hit, prefix = prior.execute(env, task, pair, draw, i, plans[i, :25])
                check(not hit and np.array_equal(prefix, path[:25]), "Unmatched history")
                if task == "pusht":
                    check(env.space.damping == 0., "Unexpected PushT damping")
                actual = velocity(env, task)
                settings = variants(task, actual)
                for k in HORIZONS:
                    settings[f"lag{k}"] = shadow(env, task, pair, draw, i, plans[i, :25], k)
                arms = {name: intervention(env, task, pair, draw, i, plans[i], prefix, x, actual)
                        for name, x in settings.items()}
                check(arms["writeback"] == dict(velocity=actual.tolist(), hit=success, stop=t,
                                               suffix=digest(path[25:])), "Writing the same value changed physics")
                row.update(planned=digest(plans[i]), prefix=digest(prefix), arms=arms)
            trajectories.append(row)
    return f"{version}-{task}-s{w}-e{draw}", trajectories


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(args.workers > 0 and args.pilot >= 0, "Invalid job selection")
    return args


def mapped(fn, pilot: int, workers: int) -> dict:
    cases = jobs(pilot)
    result = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for key, item in pool.map(fn, cases):
            check(key not in result, "Duplicate cell")
            result[key] = item
            print("Rebuilt velocity case", key, flush=True)
    check(len(result) == len(cases), "Missing velocity cases")
    return result


if __name__ == "__main__":
    args = options()
    spec = design(args.pilot)
    folder = root(args.pilot)
    seal(folder/"design.json", spec, False)
    values = mapped(cell, args.pilot, args.workers)
    check(spec == design(args.pilot), "Sources changed during replay")
    seal(folder/"submitted.json", dict(design=sha(folder/"design.json"), cells=values), args.verify)
