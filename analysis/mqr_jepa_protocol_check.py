"""Rebuild benchmark episodes and check what a demonstration lookup can solve.

Run from the repository root with the original MuJoCo environment. Prints JSON.
This is a post hoc diagnostic of task difficulty, with no learned world model.
It does not rerun the neural training or use query actions to choose a policy.
"""

from __future__ import annotations

import json
import sys
from dataclasses import fields
from itertools import product
from pathlib import Path
from statistics import mean

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.mqr_jepa_rsi_eval import _eval_go24_seed_worker
from mqr.jepa.mujoco_robotics import (
    MuJoCoPushCubeEnv, MuJoCoReacherEnv, PUSHCUBE_PHYSICS_SHIFTS, PushCubeConfig,
    REACHER_PHYSICS_SHIFTS, ReacherConfig, RoboticsEpisode, generate_pushcube_dataset,
    generate_reacher_dataset, generate_tworoom_robotics_dataset, rollout_robotics_episode,
    tworoom_episode_to_robotics,
)
from mqr.jepa.mujoco_transfer import (
    PRESET_SHIFTS, ShiftedMuJoCoTwoRoomEnv, generate_shifted_quartet_dataset,
)
from mqr.jepa.mujoco_tworoom import MuJoCoTwoRoomEnv, TwoRoomConfig


def _record_key(ep: RoboticsEpisode) -> tuple:
    """Compare all episode fields, including the contents of nested metadata."""
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.dtype.str, value.shape, value.tobytes()
        if isinstance(value, dict):
            return tuple((k, encode(v)) for k, v in sorted(value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(map(encode, value))
        return value

    return tuple(encode(getattr(ep, f.name)) for f in fields(ep))


def _peak(history: np.ndarray) -> np.ndarray:
    """Keep the signed value of largest magnitude in each observed channel."""
    return history[np.abs(history).argmax(axis=0), np.arange(history.shape[1])]


def _lookup(env, demos: list[RoboticsEpisode], query: list[RoboticsEpisode]) -> int:
    keys = np.stack([_peak(ep.obs_seq) for ep in demos])
    successes = 0
    for ep in query:
        nearest = np.square(keys - _peak(ep.obs_seq)).sum(axis=1).argmin()
        demo = demos[nearest]

        def act(obs, step, prev_action):
            # Use only current feedback and a stored demonstration. Ignore time.
            dist = np.square(demo.nav_obs[:-1] - obs).sum(axis=1)
            return demo.nav_actions[dist.argmin()]

        result = rollout_robotics_episode(env, ep, act)
        collided = result.get("hit_closed_gate", False) or result.get("hit_barrier", False)
        successes += int(result["reached"] and not collided)
    return successes


def _cases(seed: int):
    """Follow the task order and seed offsets in mqr_jepa_sota_benchmark.py."""
    base = 100 * seed
    domains = (
        ("tworoom", TwoRoomConfig, MuJoCoTwoRoomEnv, generate_tworoom_robotics_dataset, (16, 64, 128)),
        ("reacher", ReacherConfig, MuJoCoReacherEnv, generate_reacher_dataset, (32, 64)),
        ("pushcube", PushCubeConfig, MuJoCoPushCubeEnv, generate_pushcube_dataset, (32,)),
    )
    for i, (name, cfg, env, generate, delays) in enumerate(domains):
        options = {} if i == 0 else {"mode": "po"}
        for delay in (*delays, None):
            s = base + (delay or 70) + 1 + 2 * i
            src = cfg(delay=delay or 16, distractor_mode="continuous", **options)
            tgt = cfg(delay=delay or 64, distractor_mode="continuous", **options)
            task = f"po_{name}_L{delay}" if delay else f"delay_extrap_{name}_16to64"
            yield task, env(tgt), generate(s, 128, src), generate(s + 1, 24, tgt)
        for rule in {"tworoom": (2, 3), "reacher": (2,)}.get(name, ()):
            s = base + 85 + 3 * i + rule
            conf = cfg(delay=16, distractor_mode="continuous", **options)
            demos = generate(s, 16, conf, task_id=rule)[:4]
            query = generate(s + 10, 24, conf, task_id=rule)
            yield f"{name}_rule_{rule}_K4", env(conf), demos, query

    for shift in ("phys_gear_bias", "geom_asymmetric"):
        conf = PRESET_SHIFTS[shift].with_overrides(delay=16, distractor_mode="silent")
        support = generate_shifted_quartet_dataset(base + 33, 4, conf)
        test = generate_shifted_quartet_dataset(base + 34, 6, conf)
        yield (f"tworoom_{shift}_K4", ShiftedMuJoCoTwoRoomEnv(conf),
               [tworoom_episode_to_robotics(e) for e in support[:4]],
               [tworoom_episode_to_robotics(e) for e in test])

    for names, shifts, cfg, generate, offset in (
        (("coupled_drift", "heavy_damped"), REACHER_PHYSICS_SHIFTS, ReacherConfig, generate_reacher_dataset, 13),
        (("slippery_ice", "heavy_rubber"), PUSHCUBE_PHYSICS_SHIFTS, PushCubeConfig, generate_pushcube_dataset, 23),
    ):
        for shift in names:
            conf = cfg(mode="markov", **shifts[shift])
            demos = generate(base + offset, 16, conf)
            query = generate(base + offset + 1, 24, conf)
            # Only check overlap here. Markov tasks have variable initial states.
            yield f"{shift}_K16", None, demos, query


def _check_archive(bench: dict) -> dict:
    """Recalculate means and two-sided sign flips using seeds as the units."""
    ref = "mqr_intact_jepa"
    po = bench["benchmark2_non_markovian"]
    transfers = bench["benchmark3_fewshot_transfer"]
    tasks = [*bench["benchmark1_markovian"].values(), *po.values()]
    tasks.extend(cell for scenario in transfers.values() for cell in scenario.values())
    n = len(bench["seeds"])
    signs = np.array(list(product((-1, 1), repeat=n)))
    cells = tests = 0
    for task in tasks:
        raw = task["per_seed"]
        for model, records in raw.items():
            assert len(records) == n
            for field in records[0]:
                reported = task["summary"][model][field]["mean"]
                assert abs(mean(r[field] for r in records) - reported) < 1e-9
            cells += 1
            for field, stats in task["paired_vs_mqr"].get(model, {}).items():
                diff = np.array([a[field] - b[field] for a, b in zip(raw[ref], records)])
                p = np.mean(np.abs(signs @ diff) >= abs(diff.sum()) - 1e-12)
                assert abs(p - stats["perm_p_two_sided"]) < 1e-12
                tests += 1

    differences = []
    rule_times = []
    for scenario, by_k in transfers.items():
        for k, task in by_k.items():
            if k == "K=0":
                continue
            s = task["summary"]
            if scenario.startswith("shift_"):
                rates = {model: v["success_rate"]["mean"] for model, v in s.items()}
                ours = rates.pop(ref)
                differences.append(ours - max(rates.values()))
            else:
                rule_times.append([s[m]["adapt_ms"]["mean"] for m in (ref, "jepa_ttt")])
    return {
        "model_cells_checked": cells,
        "paired_p_values_checked": tests,
        "physical_shift_vs_best_local_baseline_nonzero_k": {
            "wins": sum(d > 1e-10 for d in differences),
            "ties": sum(abs(d) <= 1e-10 for d in differences),
            "losses": sum(d < -1e-10 for d in differences),
        },
        "mean_rule_adaptation_ms_nonzero_k": dict(zip((ref, "jepa_ttt"), map(mean, zip(*rule_times)))),
        "po_vs_gru_unadjusted_p": {
            name: task["paired_vs_mqr"]["memjepa_gru"]["success_rate"]["perm_p_two_sided"]
            for name, task in po.items()
        },
    }


def main() -> None:
    """Report overlap separately from the retrieval policy's rollout results."""
    bench = json.loads((ROOT / "analysis/results/mqr_jepa/sota_robotics_benchmark.json").read_text("utf-8"))
    assert bench["config"]["n_eval"] == 24 and max(bench["config"]["k_shots"]) == 16
    rows = {}
    unique = {}
    for seed in bench["seeds"]:
        for name, env, demos, query in _cases(seed):
            keys = set(map(_record_key, demos))
            test = list(map(_record_key, query))
            unique.setdefault(name, set()).update(test)
            row = rows.setdefault(name, {"demo_count_per_seed": len(demos), "query_count": 0,
                                         "exact_matches": 0, "first_demo_matches": 0})
            row["query_count"] += len(query)
            row["exact_matches"] += sum(q in keys for q in test)
            row["first_demo_matches"] += test.count(_record_key(demos[0]))
            if env is not None:
                row.setdefault("unique_demo_paths_by_seed", []).append(
                    len({(e.nav_obs.tobytes(), e.nav_actions.tobytes()) for e in demos})
                )
                count = _lookup(env, demos, query)
                row.setdefault("lookup_success_by_seed", []).append(count)
                row["lookup_success"] = sum(row["lookup_success_by_seed"])
            else:
                row.setdefault("expert_reached_in_support_by_seed", []).append(
                    sum(e.meta["expert_reached"] for e in demos)
                )
            if name in bench["benchmark2_non_markovian"]:
                raw = bench["benchmark2_non_markovian"][name]["per_seed"]["mqr_intact_jepa"]
                row["archived_mqr_success"] = sum(round(r["success_rate"] * 24) for r in raw)
    for name, row in rows.items():
        row["unique_query_records"] = len(unique[name])
    result = {
        "mujoco_version": mujoco.__version__,
        "benchmark_seeds": bench["seeds"],
        "archive_checks": _check_archive(bench),
        "cases": rows,
        "go24_additional_replay": [_eval_go24_seed_worker(s) for s in range(25033, 25040, 2)],
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
