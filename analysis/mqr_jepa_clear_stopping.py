"""Check the first permitted success step from physical traces, outside policy input.

The simulator still owns termination. A mismatch invalidates a comparison,
never changes an individual score. TwoRoom already exports the whole route.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from analysis.mqr_jepa_intact_audit import TASKS, check


@contextmanager
def record(world_type: type, task: str, level: str, receipt: list):
    """Save completed physical transitions, outside the solver, without extra environment steps."""
    if task == "tworoom":
        yield
        return
    upstream = world_type._run

    def attach(env, slot: int):
        if task == "pusht":
            target = np.asarray(env.goal_state)[:5]
        elif task == "cube":
            i = env._cube_target_mocap_ids[0]
            target = np.r_[env._data.mocap_pos[i], env._data.mocap_quat[i]]
        else:
            q = np.asarray(env.env.task.target_qpos)
            target = np.r_[q, env._clear_lewm_target_finger_pos] if level == "strict" else q
        rows = []
        receipt.append(dict(slot=slot, target=target.tolist(), after=rows))
        if task == "cube":
            receipt[-1]["initial"] = np.r_[env._data.qpos, env._data.qvel].tolist()
        original = env.step

        def step(*args, **kwargs):
            response = original(*args, **kwargs)
            if task == "pusht":
                state = np.asarray(response[0]["state"])[:5]
            elif task == "cube":
                state = np.asarray(env._data.joint("object_joint_0").qpos)
            else:
                physics = env.env.physics
                state = np.r_[physics.data.qpos, physics.named.data.geom_xpos["finger", :2]]
            rows.append(state.tolist())
            return response
        return step

    def observed(world, *args, **kwargs):
        check(not receipt, "Multiple evaluation passes")
        with ExitStack() as stack:
            for i, wrapped in enumerate(world.envs.envs):
                env = wrapped.unwrapped
                stack.enter_context(patch.object(env, "step", attach(env, i)))
            return upstream(world, *args, **kwargs)

    with patch.object(world_type, "_run", observed):
        yield


def first_hit(valid: np.ndarray, hold: int) -> int | None:
    """Return the one-based first successful step, with no initially credited states."""
    ok = np.asarray(valid)
    check(ok.dtype == bool and ok.ndim == 1 and len(ok) > 0 and hold > 0, "Invalid hold")
    if len(ok) < hold:
        return None
    runs = np.convolve(ok.astype(int), np.ones(hold, int), mode="valid")
    hits = np.flatnonzero(runs == hold)
    return int(hits[0]+hold) if len(hits) else None


def physical_hits(task: str, level: str, after: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, int]:
    """Reimplement the v0.8 success conditions for one episode without calling its step method."""
    strict = level == "strict"
    check(level in ("strict", "moderate") and after.ndim == 2 and target.ndim == 1
          and np.isfinite(after).all() and np.isfinite(target).all(), "Malformed physical data")
    if task == "pusht":
        check(after.shape[1] == len(target) == 5, "Wrong PushT coordinates")
        take = slice(2 if strict else 0, 4)
        distance = np.linalg.norm(after[:, take]-target[take], axis=1)
        diff = np.abs(after[:, 4]-target[4])
        angle = np.rad2deg(np.minimum(diff, 2.*np.pi-diff))
        lim = 10. if strict else 20.
        return (distance < lim) & (angle < lim), 3 if strict else 1
    if task == "reacher":
        check(after.shape[1] == 4 and len(target) == (4 if strict else 2), "Wrong Reacher coordinates")
        if strict:
            return np.linalg.norm(after[:, 2:]-target[2:], axis=1) <= .01, 2
        delta = np.abs(after[:, :2]-target[:2])
        delta[:, 0] = np.abs((delta[:, 0]+np.pi) % (2*np.pi)-np.pi)
        return (delta < .05).all(1), 1
    check(task == "cube" and after.shape[1] == len(target) == 7, "Wrong Cube coordinates")
    ok = np.linalg.norm(after[:, :3]-target[:3], axis=1) <= (.03 if strict else .04)
    if strict:
        from scipy.spatial.transform import Rotation
        # Independent reference: closest proper cubic rotation in SO(3).
        actual = Rotation.from_quat(after[:, [4, 5, 6, 3]])
        goal = Rotation.from_quat(target[[4, 5, 6, 3]])
        aligned = (actual.inv()*goal).reduce(right=Rotation.create_group("O"))
        ok &= np.rad2deg(aligned.magnitude()) <= 15.
    return ok, 3 if strict else 1


def room_hits(ep: dict, strict: bool) -> np.ndarray:
    """Replay the published swept-disk segment checks, with an independent stopping condition."""
    from clear_lewm.topology import canonical_tworoom_geometry, point_is_clear, check_route_segment

    g = canonical_tworoom_geometry()
    geom = {**ep["geometry"], "doors": tuple(map(tuple, ep["geometry"]["doors"]))}
    check(geom == g.to_dict(), "Changed room geometry")
    path = np.asarray(ep["positions"], np.float64)
    target = np.asarray(ep["goal_position"], np.float64)
    check(path.ndim == 2 and path.shape[1] == 2 and target.shape == (2,) and np.isfinite(path).all()
          and np.isfinite(target).all(), "Malformed route")
    check(ep["initial_state_clear"] and ep["goal_state_clear"] and ep["cross_room_goal"]
          and point_is_clear(g, path[0]) and point_is_clear(g, target)
          and (path[0, 0]-112.)*(target[0]-112.) < 0, "Invalid TwoRoom start or incorrect goal side")
    valid, crossed = True, 0
    hits = []
    for a, b in zip(path[:-1], path[1:], strict=True):
        valid &= bool(check_route_segment(g, a, b).valid)
        y = g.crossing_coordinate(a, b)
        crossed += int(y is not None and g.crossing_has_full_clearance(y))
        same = (b[0]-112.)*(target[0]-112.) > 0.
        distance = np.linalg.norm(b.astype(np.float32)-target.astype(np.float32))
        hits.append(bool((valid and crossed > 0 and same and distance < 8.) if strict else distance < 16.))
    check(ep["valid_room_crossings"] == crossed and ep["route_valid"] == valid
          and ep["goal_side_reached"] == bool(same) and ep["hold_count"] == int(hits[-1]),
          "Reported route differs from recorded positions")
    return np.array(hits)


def audit(row: dict, home: Path, clear: Path) -> dict:
    """Compare the real task target with the published HDF5 row and each scored stop with the trace."""
    import h5py
    import hdf5plugin  # noqa: F401

    task, level = row["task"], row["protocol"]
    strict = level == "strict"
    room = task == "tworoom"
    upstream = row["upstream"]
    routes = upstream.get("topology")
    if room and str(clear) not in sys.path:
        sys.path.insert(0, str(clear))
    traces = routes["episodes"] if room else row["physical"]
    invalid = 0
    n, steps = row["n_eval"], row["trace"]["live_steps"]
    check(len(traces) == len(steps) == n, "Missing physical episodes")
    with h5py.File(home/"datasets"/(TASKS[task]+".h5"), "r") as f:
        offsets = f["ep_offset"][:].reshape(-1)
        for slot, (trace, duration, start, y) in enumerate(zip(
                traces, steps, row["starts"], row["episode_successes"], strict=True)):
            i = int(offsets[start[0]]) + start[1]
            j = i+25
            if room:
                check(trace["env_index"] == slot and len(trace["positions"]) == duration+1
                      and np.allclose(f["proprio"][i], trace["positions"][0], rtol=0., atol=1.e-5)
                      and np.allclose(f["proprio"][j], trace["goal_position"], rtol=0., atol=1.e-5),
                      "Different restored room start or goal")
                hits, hold = room_hits(trace, strict), 1
                invalid += int(not trace["route_valid"])
            else:
                data = np.asarray(trace["after"], dtype=np.float64)
                goal = np.asarray(trace["target"], dtype=np.float64)
                if task == "pusht":
                    expected = f["state"][j, :5]
                elif task == "cube":
                    expected = np.r_[f["privileged_block_0_pos"][j], f["privileged_block_0_quat"][j]]
                    check(np.array_equal(trace["initial"], np.r_[f["qpos"][i], f["qvel"][i]]),
                          "Cube qpos/qvel differ from the manifest start")
                else:
                    expected = f["qpos"][j]
                    if strict:
                        expected = np.r_[expected, f["finger_pos"][j, :2]]
                check(trace["slot"] == slot and len(data) == duration and
                      np.allclose(goal, expected, rtol=0., atol=5.e-5), f"{task} goal or duration differs")
                hits, hold = physical_hits(task, level, data, goal)
            check(upstream["criterion"]["sustained_steps"] == hold and
                  first_hit(hits, hold) == (duration if y else None), f"{task} stop mismatch in slot {slot}")
    if room:
        check(routes["invalid_routes"] == invalid and routes["route_valid_episodes"] == n-invalid,
              "Inconsistent topology counts")
    return dict(verified=n, transitions=sum(steps), invalid_routes=invalid if room else None)


def prefix(row: dict, base: dict) -> None:
    """Every policy sees the same initial experiment through the end of the first plan."""
    def observed(item: dict) -> list:
        if item["task"] == "tworoom":
            return [(r["goal_position"], r["positions"][:26]) for r in item["upstream"]["topology"]["episodes"]]
        return [(r["target"], r["after"][:25]) for r in item["physical"]]
    check(observed(row) == observed(base), "Physical target or first 25 steps changed")
