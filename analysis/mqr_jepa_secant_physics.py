"""Reconstruct unissued tails, first hits, native controls and archived image times independently."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_secant_physics as run

sha = run.sha


def layout(data: dict, planned: np.ndarray) -> None:
    """All post-hit fields are storage padding. A hit exactly on a horizon has a frame."""
    stop, hit = data["stop"], data["success"]
    n = len(planned)
    check(stop.shape == hit.shape == (n,5) and hit.dtype == np.bool_
          and np.issubdtype(stop.dtype, np.integer) and np.all((1 <= stop) & (stop <= 25))
          and np.all(hit | (stop == 25)), "Invalid stopping")
    available = np.asarray([5,15,20,25])[None,None] <= stop[...,None]
    live = np.arange(25) < stop[...,None]
    check(np.array_equal(data["present"], available) and data["frames"].dtype == np.uint8
          and data["frames"].shape == (n,5,4,224,224,3) and not np.any(data["frames"][~available]),
          "Synthetic or missing time slot")
    check(data["sent"].dtype == planned.dtype == np.float32 and np.array_equal(data["sent"][live], planned[live])
          and all(not np.any(data[k][~live]) for k in ("position","raw","effective","clipped","inner","sent"))
          and np.all(data["inner"][live] > 0) and all(np.isfinite(v).all() for v in data.values()),
          "Invalid applied command, state, or post-terminal action")
    for a,b in ((1,3),(2,4)):
        check(np.array_equal(planned[:, a, :5], planned[:, b, :5])
              and np.array_equal(data["frames"][:, a, 0], data["frames"][:, b, 0])
              and np.array_equal(data["position"][:, a, :5], data["position"][:, b, :5]),
              "Same first block reached different observations")


def restore(env, f, task: str, slot: int, origin: list) -> np.ndarray:
    """Set raw archive fields directly, without the producer's reset_pair or reset helper."""
    ep,t = origin
    i = int(f["ep_offset"][ep])+int(t)
    seed = 97471+slot if task == "pusht" else 11+slot%100
    if task == "cube":
        run.cube._seeded_reset(env, type(env).reset, 11, seed-11, seed, None)
        env.set_state(f["qpos"][i], f["qvel"][i])
        goal = f["privileged_block_0_pos"][i+25]
        env.set_target_pos(0, goal, f["privileged_block_0_quat"][i+25])
    else:
        env.reset(seed=seed)
        if task == "reacher":
            env.set_state(f["qpos"][i], f["qvel"][i])
            goal = f["qpos"][i+25]
            env.set_target_qpos(goal)
            check(env.action_repeat == 2 and env.env.task.qpos_threshold == .05, "Reacher timing")
        else:
            channel = "state" if task == "pusht" else "proprio"
            goal = f[channel][i+25]
            env._set_state(f[channel][i])
            env._set_goal_state(goal.copy())
    return np.asarray(goal)


def step(env, task: str, goal: np.ndarray, u: np.ndarray) -> tuple:
    """Use the original event inequality at every internal Reacher step and each other command."""
    clipped = np.zeros(4, bool)
    if task == "reacher":
        for internal in (1,2):
            time = env.env.step(u.astype(env.action_spec_dtype))
            pos = env.env.physics.data.qpos.copy()
            hit = bool(np.all(abs(pos-goal) < .05))
            check(hit == bool(time.last()), "Reacher first hit")
            if hit:
                break
        raw = env.env.physics.data.ctrl.copy()
        applied = np.clip(raw,-1.,1.)
        check(np.allclose(raw, u, rtol=0., atol=2.e-7), "Reacher control units")
    else:
        internal = 1
        if task == "cube":
            delta = (u+1)*.5*(env.action_high-env.action_low)+env.action_low
            cur = env._data.site_xpos[env._pinch_site_id].copy()+delta[:3]
            opening = min(1.,max(0.,env._data.qpos[env._gripper_opening_joint_id]/.8))+delta[-1]
            low, high = env._workspace_bounds
            clipped = np.r_[(cur<low)|(cur>high), opening<0. or opening>1.]
        obs,_,done,truncated,_ = env.step(u.copy())
        check(not truncated, "Unexpected timeout")
        if task == "cube":
            pos = env._data.joint("object_joint_0").qpos.copy()
            hit = np.linalg.norm(pos[:3]-goal) <= .04
            raw = env._data.ctrl.copy()
            applied = raw.copy()
            for j,limit in enumerate(env._model.actuator_ctrllimited):
                if limit:
                    lo,hi = env._model.actuator_ctrlrange[j]
                    applied[j] = max(lo,min(hi,raw[j]))
        elif task == "tworoom":
            pos = env.agent_position.numpy().copy()
            hit = np.linalg.norm(pos-goal.astype(np.float32)) < 16.
            raw, applied = u, np.clip(u, -1., 1.)
        else:
            pos = np.asarray(obs["state"][:5]).copy()
            angle = abs(pos[4]-goal[4])
            hit = np.linalg.norm(pos[:4]-goal[:4]) < 20. and min(angle,2*np.pi-angle) < np.pi/9
            raw, applied = u, u
        check(bool(hit) == bool(done), "Native success condition changed")
    return bool(hit), dict(position=pos, inner=internal, raw=raw, effective=applied, clipped=clipped)


def validate(env, camera, f, task: str, starts: list, offset: int, data: dict, planned: np.ndarray) -> None:
    layout(data, planned)
    for i,origin in enumerate(starts):
        for a in (0,1,2,3,4,0):
            goal = restore(env, f, task, offset+i, origin)
            check(np.array_equal(data["restored"][i], run.snapshot(env, task))
                  and np.array_equal(data["origin"][i], camera._get_pixels()[0]["pixels"]),
                  "Wrong restored state or camera")
            stop = int(data["stop"][i,a])
            for j in range(stop):
                won, fields = step(env, task, goal, planned[i,a,j])
                check(won == bool(j+1 == stop and data["success"][i,a]), "Observed past actual first hit")
                for key, value in fields.items():
                    check(np.array_equal(data[key][i,a,j], value), "Changed physical field "+key)
                if j+1 in (5,15,20,25):
                    actual = camera._get_pixels()[0]["pixels"]
                    expected = data["frames"][i,a,(5,15,20,25).index(j+1)]
                    check(np.array_equal(actual, expected), "Wrong native frame")


def worker(item: tuple) -> dict:
    import h5py
    import hdf5plugin  # noqa: F401
    import cv2
    from stable_worldmodel.wrapper.default import AddPixelsWrapper
    cv2.setNumThreads(1)

    args, worker_id = item
    folder, cache = run.roots(args)
    records = read(folder/"submitted.json")["batches"]
    task, batches = run.jobs(args, worker_id)
    result = {}
    with run.native.simulator(task) as env, \
            h5py.File(run.initial.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as f:
        camera = AddPixelsWrapper(env, pixels_shape=(224,224))
        for key, offset, starts, planned in batches:
            expected = records[key]
            with np.load(cache/(key+".npz"), allow_pickle=False) as stored:
                data = {k:stored[k] for k in stored.files}
            check(expected["commands"] == digest(planned) and expected["arrays"] ==
                  {k:digest(v) for k,v in data.items()}, "Uncommitted native data")
            validate(env, camera, f, task, starts, offset, data, planned)
            result[key] = dict(trajectories=6*len(starts), source=digest(np.asarray(starts, np.int64)),
                               replay=digest(data["sent"]), actual=digest(data["frames"]))
            print("Rebuilt native responses", task, key, flush=True)
    return result


def audit(args) -> None:
    folder, _ = run.roots(args)
    path = folder/"submitted.json"
    book = read(path)
    spec = read(folder/"design.json")
    check(run.design(args) == spec and book["design"] == sha(folder/"design.json")
          and (args.pilot or read(folder/"submitted.verified.json") == dict(record=sha(path))),
          "Wrong response set")
    source = sha(path)
    report = run.parallel(args, worker)
    check(report.keys() == book["batches"].keys() and len(report) == spec["batches"]
          and run.design(args) == spec and source == sha(path), "Changed native set")
    run.write(folder/"audit.json", dict(submitted=source, batches=report), args.verify)
    print("Verified independent native responses", args.task, len(report), flush=True)


if __name__ == "__main__":
    audit(run.options(__doc__))
