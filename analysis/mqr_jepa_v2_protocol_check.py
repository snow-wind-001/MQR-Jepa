"""Post hoc Suite A diagnostics on development seeds and a PushCube state pair.

Run with the repository's MuJoCo environment. All three policies use the same
state-space nearest-neighbor controller and store the training demonstrations.
The event rule comes from inspecting the generator. It is a task diagnostic,
with no claim of equal parameter or memory budgets to the learned models.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.mqr_jepa_v2_sota_benchmark import (
    SPLIT_SEEDS, SUITE_A_TASKS, _make_domain_env_and_gen,
)
from mqr.jepa.benchmark_v2 import (
    PushCubeV2Config, PushCubeV2Env, audit_dataset_integrity, rollout_v2_episode,
)


def _first_event(history: np.ndarray) -> int:
    """Return the sign of the first doubly positive tagged value from [T,D]."""
    for value, a, b in history[:, -3:]:
        if a > 0 and b > 0:
            return 1 if value > 0 else -1
    raise ValueError("Suite A episode without a tagged event")


def _policy(states: np.ndarray, actions: np.ndarray):
    def act(obs, step, prev_action):
        dist = np.square(states - obs).sum(axis=1)
        return actions[dist.argmin()]

    return act


def _check_seed(seed: int) -> dict:
    rows = {}
    for i, task in enumerate(SUITE_A_TASKS):
        base = seed * 10000 + 37 * i
        domain, delay = task["domain"], task["train_delay"]
        cfg, _, gen = _make_domain_env_and_gen(domain, mode="po_dynamic", delay=delay)
        train = gen(base + 1, 144, cfg, task_id=task["task_id"])
        # Partition training demonstrations using observations alone.
        policies = {}
        for group in (-1, 0, 1):
            demos = [e for e in train if group == 0 or _first_event(e.obs_seq) == group]
            policies[group] = _policy(
                np.concatenate([e.nav_obs[:-1] for e in demos]),
                np.concatenate([e.nav_actions for e in demos]),
            )
        paths = {(e.nav_obs.tobytes(), e.nav_actions.tobytes()) for e in train}
        for j, d in enumerate(task["eval_delays"]):
            test_cfg, env, _ = _make_domain_env_and_gen(domain, mode="po_dynamic", delay=d)
            test = gen(base + 10 + j, 24, test_cfg, task_id=task["task_id"])
            audit_dataset_integrity(train, test, require_unique_paths=True)
            hits = Counter()
            hits["query"] = len(test)
            hits["path_overlap"] = sum(
                (e.nav_obs.tobytes(), e.nav_actions.tobytes()) in paths for e in test
            )
            for ep in test:
                event = _first_event(ep.obs_seq)
                for key, group in (("first", event), ("blind", 0), ("inverted", -event)):
                    result = rollout_v2_episode(env, ep, policies[group])
                    hits[key] += int(result["reached"] and not result["contact_violation"])
                # Ground truth used for scoring only, after the policy rollouts.
                hits["event_correct"] += int(event == ep.regime)
            suffix = f"L{d}" if d == delay else f"{delay}to{d}"
            rows[f"{task['name']}_{suffix}"] = dict(hits)
    return rows


def _pushcube_hidden_yaw() -> dict:
    """Show a possible Markov-mode observation alias, without estimating prevalence."""
    env = PushCubeV2Env(PushCubeV2Config(mode="markov"))
    action = np.array([1.0, 0.0])
    observations, steps = [], []
    for degrees in (0, 45):
        half = np.deg2rad(degrees) / 2
        q = [-0.184, 0, 0, 0, 0.055, np.cos(half), 0, 0, np.sin(half)]
        observations.append(env.reset(qpos=q, qvel=[0.6] + [0.0] * 7))
        following, info = env.step_physics(action)
        steps.append({
            "yaw_deg": degrees, "cube_speed_m_s": info["cube_speed"],
            "cube_xy_m": following[4:6].tolist(), "contact": info["pusher_cube_contact"],
        })
    return {
        "initial_obs_equal": bool(np.array_equal(*observations)),
        "action": action.tolist(), "step_s": env.cfg.substeps * env.model.opt.timestep,
        "outcomes": steps,
    }


def main() -> None:
    """Print development counts by seed and cell along with the synthetic state pair."""
    seeds = SPLIT_SEEDS["dev"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(zip(seeds, pool.map(_check_seed, seeds)))
    totals = {}
    for name, pattern in (("all", ""), ("order", "t2_order"), ("extrapolated", "16to64")):
        c = Counter()
        for cells in rows.values():
            for cell, result in cells.items():
                if pattern in cell:
                    c.update(result)
        totals[name] = dict(c)
    print(json.dumps({
        "mujoco": mujoco.__version__, "split": "dev", "training_demos_per_cell": 144,
        "counts": totals, "pushcube_synthetic_pair": _pushcube_hidden_yaw(), "by_seed": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
