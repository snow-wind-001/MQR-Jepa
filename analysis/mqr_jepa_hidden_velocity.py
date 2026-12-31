"""Reconstruct every velocity branch using substep hits, plus fixed-horizon motion."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_hidden_velocity as run


def criterion(task: str, pose: np.ndarray, goal: np.ndarray) -> bool:
    """Use the actual angular rule of each task at each native step."""
    if task == "reacher":
        return bool(np.max(abs(pose-goal)) < .05)
    angle = abs(pose[4]-goal[4])
    return bool(np.linalg.norm(pose[:4]-goal[:4]) < 20. and min(angle, 2*np.pi-angle) < np.pi/9)


def discrepancy(task: str, x: np.ndarray, y: np.ndarray) -> list:
    """Absolute joint error or center displacement and circular orientation error."""
    d = np.abs(x-y)
    if task == "reacher":
        return [float(np.max(d))]
    return [float(np.linalg.norm(d[2:4])), float(min(d[4], 2*np.pi-d[4]))]


def branch(env, task: str, initial: tuple, seed: int, plan: np.ndarray, cut: int,
           value: np.ndarray | None, until: int) -> tuple:
    """Keep the native path until first hit and a separate stream through step 30."""
    env.reset(seed=seed)
    target = initial[-1]
    arm = task == "reacher"
    if arm:
        env.set_state(*initial[:2])
        env.set_target_qpos(target)
        check(env.action_repeat == 2 and env.env.task.qpos_threshold == .05, "Changed DMC timing")
    else:
        env._set_state(initial[0].copy())
        env._set_goal_state(target.copy())
        check(env.space.damping == 0., "PushT damping changed")
    at25, path, natural, success = None, [], [], False
    # The reference env auto-resets after a terminal DM step. Only bypass that test here.
    keep = patch.object(env.env.task, "get_termination", new=lambda physics: None) if arm else nullcontext()
    with keep:
        for t, u in enumerate(plan[:until]):
            if t == cut:
                if arm:
                    import mujoco

                    physics = env.env.physics
                    q, clock = physics.data.qpos.copy(), physics.data.time
                    physics.data.qvel[:] = value
                    mujoco.mj_fwdVelocity(physics.model.ptr, physics.data.ptr)
                    check(np.array_equal(q, physics.data.qpos) and physics.data.time == clock
                          and np.array_equal(physics.data.qvel, value), "Unexpected integration")
                else:
                    env.block.velocity = tuple(value[:-1])
                    env.block.angular_velocity = value[-1]
            active = not success
            for _ in range(2 if arm else 1):
                if arm:
                    tick = env.env.step(u.astype(env.action_spec_dtype))
                    check(not tick.last(), "Unexpected DMC reset")
                    x = env.env.physics.data.qpos.copy()
                else:
                    state, _, ok, truncated, _ = env.step(u.copy())
                    x = np.array(state["state"][:5], dtype=float)
                    check(not truncated and ok == criterion(task, x, target), "Different PushT first hit")
                if not success:
                    success = criterion(task, x, target)
                    sample = x.copy()
            if active:
                natural.append(sample)
            path.append(x.copy())
            if t == 24:
                at25 = (env.env.physics.data.qvel.copy() if arm else
                        np.r_[env.block.velocity.x, env.block.velocity.y, env.block.angular_velocity])
            if success and t >= 29:
                break
    return at25, np.array(path), success, np.array(natural)


def recheck(job: tuple) -> tuple:
    version, task, w, draw, pilot = job
    key = f"{version}-{task}-s{w}-e{draw}"
    rows = read(run.root(pilot)/"submitted.json")["cells"][key]
    checked = []
    with h5py.File(run.home/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as f, run.prior.simulator(task) as env:
        origins, plans, pub = run.source(job, f)
        for i, ((e, j), plan, record) in enumerate(zip(origins, plans, rows, strict=True)):
            p = int(np.asarray(f["ep_offset"][e]).item())+j
            initial = ((f["state"][p], f["state"][p+25]) if task == "pusht" else
                       (f["qpos"][p], f["qvel"][p], f["qpos"][p+25]))
            seed = (draw if task == "pusht" else 11)+i
            stop = record["stop"]
            active = stop > 25
            v, x, hit, path = branch(env, task, initial, seed, plan, -1, None, 50 if active else stop)
            check(record["slot"] == i and record["origin"] == [e, j] and record["hit"] == hit
                  and record["initial"] == [digest(a) for a in initial]
                  and (hit, len(path)) == (pub["hits"][i], stop) and stop == pub["stops"][i]
                  and digest(plan[:stop]) == record["issued"]
                  and np.array_equal(path, pub["positions"][i, :stop])
                  and active == ("arms" in record), "Different reference replay")
            info = dict(slot=i, origin=[e, j], hit=hit, stop=stop, changes={})
            if active:
                check(record["planned"] == digest(plan) and len(x) >= 30 and
                      record["prefix"] == digest(x[:25]), "Different reference boundary")
                expected = {"writeback": v, "zero": np.zeros_like(v)}
                if task == "pusht":
                    expected.update(no_spin=np.r_[v[:2], 0.], no_slide=np.r_[0., 0., v[2]])
                for k in (1, 5, 10, 20):
                    velocity, _, _, _ = branch(env, task, initial, seed, plan, 25-k, np.zeros_like(v), 25)
                    expected["lag"+str(k)] = velocity
                check(record["arms"].keys() == expected.keys(), "Different physical interventions")
                for name, new in expected.items():
                    report = record["arms"][name]
                    check(new.tolist() == report["velocity"], "Incorrect velocity preload")
                    original, points, win, actual = branch(env, task, initial, seed, plan, 25, new, 50)
                    check(np.array_equal(original, v) and np.array_equal(points[:25], x[:25])
                          and win == report["hit"] and len(actual) == report["stop"] and
                          digest(actual[25:]) == report["suffix"], "Physical replay differs")
                    delta = [discrepancy(task, points[t], x[t]) for t in (25, 29)]
                    if np.array_equal(v, new):
                        check(hit == win and np.array_equal(x, points), "Unmodified branch changed")
                    info["changes"][name] = dict(hit=win, stop=len(actual), response=delta,
                                                  error=(new-v).tolist())
            checked.append(info)
    return key, checked


def interval(values: np.ndarray, ids: np.ndarray) -> list:
    """Resample original sources together, retaining all weights and repeated starts."""
    sources, index = np.unique(ids, return_inverse=True)
    total = np.bincount(index, weights=values.astype(float))
    sizes = np.bincount(index)
    picks = np.random.default_rng(79997).integers(len(sources), size=(10000, len(sources)))
    return np.quantile(total[picks].sum(1)/sizes[picks].sum(1), [.025, .975]).tolist()


def summarize(cells: dict, task: str, version: str, pilot: int) -> dict:
    batches = [cells[f"{v}-{t}-s{w}-e{d}"] for v, t, w, d, _ in run.jobs(pilot)
               if t == task and v == version]
    rows = [r for group in batches for r in group]
    n = 100 if pilot else 900
    weights = 1 if pilot else 3
    origins = [x["origin"] for x in rows]
    check(len(rows) == n and origins == origins[:n//weights]*weights, "Unmatched sources")
    ids = np.array(origins)[:, 0]
    live = [x for x in rows if x["stop"] > 25]
    hit = np.array([r["hit"] for r in rows])
    stop = np.array([r["stop"] for r in rows])
    check(all(bool(x["changes"]) == (x["stop"] > 25) for x in rows), "Survivor crossover")
    arms = {}
    names = list(live[0]["changes"]) if live else []
    for key in names:
        obs = [x["changes"].get(key, x) for x in rows]
        ok = np.array([item["hit"] for item in obs])
        first = np.array([item["stop"] for item in obs])
        changed = ok != hit
        movement = np.array([x["changes"][key]["response"] for x in live])
        error = np.array([x["changes"][key]["error"] for x in live])
        check(np.isfinite(movement).all() and np.isfinite(error).all()
              and np.array_equal(first[stop <= 25], stop[stop <= 25]), "Invalid motion trace")
        arms[key] = dict(changed=int(changed.sum()), gained=int(sum(ok & ~hit)),
                         lost=int(sum(hit & ~ok)), changed_time=int(sum(changed | (first != stop))),
                         by_weight=changed.reshape(weights, -1).sum(1).tolist(),
                         interval=interval(changed, ids), velocity_rms=np.sqrt((error**2).mean(0)).tolist(),
                         response=np.quantile(movement, [.5, .9, 1.], axis=0).tolist())
    return dict(rows=n, sources=len(set(ids)), live=len(live), direct=int(hit.sum()),
                failures=int((~hit).sum()), arms=arms)


if __name__ == "__main__":
    args = run.options()
    output = run.root(args.pilot)
    book = run.counts.signed(output/"submitted.json")
    spec = run.design(args.pilot)
    check(read(output/"design.json") == spec and book["design"] == run.sha(output/"design.json")
          and len(book["cells"]) == len(run.jobs(args.pilot)), "Missing or changed controls")
    data = run.mapped(recheck, args.pilot, args.workers)
    check(data.keys() == book["cells"].keys() and spec == run.design(args.pilot)
          and book == run.counts.signed(output/"submitted.json"), "Control source changed")
    summary = {f"{v}-{t}": summarize(data, t, v, args.pilot) for t in run.TASK_BACKENDS for v in run.GROUPS}
    for t in run.TASK_BACKENDS:
        for a, b in zip((x for k, x in sorted(data.items()) if k.startswith("e1-"+t)),
                        (x for k, x in sorted(data.items()) if k.startswith("e5-"+t)), strict=True):
            check([x["origin"] for x in a] == [x["origin"] for x in b], "Different E1/E5 starts")
    run.seal(output/"effects.json", dict(source=run.sha(output/"submitted.json"),
             summary=summary, cells=data), args.verify)
    print("Verified independent velocity intervention", len(data))
