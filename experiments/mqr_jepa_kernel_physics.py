"""Counterfactual suffix executions after a verified identical first 35 E1 commands.

Only the native environments see resets, physical state or stopping criteria.
Only the submitted command arrays are used in this module, never a controller.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, executed
from analysis.mqr_jepa_intact_guarded import inverse_transform


@contextmanager
def simulator(task: str):
    """One serial native instance per task. Cube never receives a changed command."""
    if task == "tworoom":
        from stable_worldmodel.envs.two_room.env import TwoRoomEnv
        env = TwoRoomEnv()
    elif task == "reacher":
        from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
        env = ReacherDMControlWrapper(task="qpos_match", seed=0)
    elif task == "pusht":
        from stable_worldmodel.envs.pusht.env import PushT
        env = PushT()
    else:
        check(task == "cube", "Unknown task")
        env = None
    try:
        yield env
    finally:
        if env is not None:
            env.close()


def rollout(env, task: str, initial: tuple, seed: int, commands: np.ndarray) -> tuple:
    """Restore the same t0 and apply primitive commands, stopping at first success."""
    check(commands.shape == (50,2) and np.isfinite(commands).all(), "Incomplete action sequence")
    env.reset(seed=seed)
    start, goal = initial
    if task == "reacher":
        env.set_state(*start)
        env.set_target_qpos(goal)
    else:
        env._set_state(start.copy())
        env._set_goal_state(goal.copy())
    history = []
    for action in commands:
        output, _, hit, truncated, _ = env.step(action.copy())
        check(not truncated, "Unexpected truncation")
        if task == "reacher":
            x = env.env.physics.data.qpos.copy()
        elif task == "tworoom":
            x = env.agent_position.numpy().copy()
        else:
            x = np.asarray(output["state"])[:5].copy()
        history.append(x)
        if hit:
            break
    return bool(hit), np.asarray(history, dtype=np.float64)


def reset_pair(task: str, file, pair: list) -> tuple:
    e, t = pair
    start = int(file["ep_offset"][e])+t
    if task == "reacher":
        return (file["qpos"][start], file["qvel"][start]), file["qpos"][start+25]
    data = file["proprio" if task == "tworoom" else "state"]
    return data[start], data[start+25]


def evidence(commands: np.ndarray, success: bool, path: np.ndarray) -> dict:
    t = len(path)
    check(0 < t <= 50 and (success or t == 50) and np.isfinite(path).all(), "Bad termination")
    return dict(stop=t, success=int(success), issued=digest(commands[:t]), positions=digest(path))


def compare(trials: dict, names: tuple, steps: dict) -> None:
    """Do not count plan differences after one arm has already terminated."""
    for name in names:
        issued, row = trials[name], steps[name]
        change = {}
        for other in ("direct", "ring", "adjoint"):
            old = steps[other]
            n = min(row["stop"], old["stop"])
            d = np.linalg.norm(issued[:n].astype(float)-trials[other][:n], axis=1)
            at = np.flatnonzero(d > 0)
            if not len(at):
                check(all(row[k] == old[k] for k in ("stop","success","issued","positions")),
                      "Changed physical outcome without a changed action")
            else:
                check(at[0] >= 35, "Unprotected physical prefix")
            change[other] = dict(first=int(at[0]+1) if len(at) else 0, peak=float(d.max()))
        row["change"] = change


def branches(archive, env, base: dict, main: dict, plans: dict) -> list:
    """Use World prefix evidence when identical. Otherwise run each distinct sequence from t0."""
    scores = []
    task = main["task"]
    trace = main["trace"]
    direct, active = executed(base), executed(main)
    survivors = np.flatnonzero(np.asarray(trace["live_steps"]) > 25)
    pos = {s:j for j,s in enumerate(survivors)}
    scale = np.asarray(main["scale"])
    issued = {k:inverse_transform(v, scale) for k,v in plans.items()} if len(survivors) else {}
    if issued:
        for k, commands in issued.items():
            check(commands.shape == (len(survivors),25,scale.shape[1])
                  and np.array_equal(commands[:,:10], issued["direct"][:,:10]), "Wrong action prefix")
    for i, pair in enumerate(main["starts"]):
        steps, trials = {}, {}
        t = trace["live_steps"][i]
        success = bool(main["episode_successes"][i])
        path = np.asarray(main["physical"][i]["after"],dtype=np.float64)
        check(t == len(path), "Missing primary trajectory")
        unopened = t <= 35
        if unopened:
            check(base["trace"]["live_steps"][i] == t and bool(base["episode_successes"][i]) == success
                  and np.array_equal(active[:t,i], direct[:t,i]), "Early stop without shared prefix")
        else:
            check(task != "cube" and i in pos, "Unregistered physical branch")
            initial = reset_pair(task, archive, pair)
            seed = main["eval_seed"]+i if task == "pusht" else 11+i
        seen = {}
        for name in plans:
            x = np.concatenate((active[:25,i],issued[name][pos[i]])) if i in pos else active[:t,i]
            trials[name] = x
            if unopened:
                check(np.array_equal(x[:t], active[:t,i]), "Different commands at an early stop")
                result, trajectory = success, path
            else:
                if x.tobytes() not in seen:
                    seen[x.tobytes()] = rollout(env, task, initial, seed, x)
                result, trajectory = seen[x.tobytes()]
                check(np.array_equal(trajectory[:35], path[:35]), "Different physical prefix")
                if name == "ring":
                    check(result == success and np.array_equal(trajectory,path)
                          and np.array_equal(x[:t],active[:t,i]), "Different primary simulation")
                elif name == "direct":
                    n = len(trajectory)
                    check(n == base["trace"]["live_steps"][i] and np.array_equal(x[:n],direct[:n,i])
                          and bool(base["episode_successes"][i]) == result, "Direct simulation drift")
            steps[name] = evidence(x, result, trajectory)
        compare(trials, tuple(plans), steps)
        scores.append(dict(arms=steps, unique=len(seen), shared=unopened))
    return scores
