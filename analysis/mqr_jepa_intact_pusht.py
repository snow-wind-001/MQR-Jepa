"""Explain nominal PushT failures by replaying completed development controls.

The decision maker here is a tape recorder. It only emits actions previously
committed to the audited logs. No latent or physical measurement from this
script enters a planner. The diagnostic cannot identify counterfactual causes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, digest, executed, read
from analysis.mqr_jepa_intact_features import unpack
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_observations import RecordedPolicy
from experiments.mqr_jepa_intact_world import close_world


def margins(states: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Return [T,4] ratios to PushT's pusher, object, joint and angle limits."""
    if (states.ndim != 2 or states.shape[1] != 7 or not len(states)
            or goal.shape != (7,) or not np.isfinite(states).all() or not np.isfinite(goal).all()):
        raise ValueError("Expected finite [T,7] states and [7] goal")
    dist = states[:, :4] - goal[:4]
    angle = np.abs(states[:, 4] - goal[4])
    # Keep SWM's exact formula even if an out-of-range goal would yield a
    # negative 'distance'. Report this separately instead of changing scores.
    angle = np.minimum(angle, 2 * np.pi - angle)
    return np.column_stack((np.linalg.norm(dist[:, :2], axis=1) / 20,
                            np.linalg.norm(dist[:, 2:], axis=1) / 20,
                            np.linalg.norm(dist, axis=1) / 20, angle / (np.pi / 9)))


def episode(states: np.ndarray, goal: np.ndarray, success: bool) -> dict:
    """Classify trajectories. The t=25 state is before any intervention."""
    ratios = margins(states, goal)
    duration = len(states)
    score = ratios[:, 2:].max(1)
    hits = np.flatnonzero(score < 1.)
    check(duration <= 50 and (success or duration == 50)
          and hits.tolist() == ([duration-1] if success else []), "Changed stopping rule or outcome")
    wrapped = np.abs(np.angle(np.exp(1j*(states[:, 4]-goal[4]))))
    item = {"steps": duration, "success": bool(success),
            "negative_angle_steps": int((ratios[:, 3] < 0).sum()),
            "different_angle_acceptance": int(np.count_nonzero(
                (ratios[:, 3] < 1) != (wrapped < np.pi/9))),
            "state_digest": digest(states), "target_digest": digest(goal)}
    if duration <= 25:
        return {**item, "group": "early_success"}
    # Ignore the pusher for an *optimistic* object-only test. Reaching
    # that set is necessary, not sufficient, for a feasible full success.
    after = ratios[25:]
    potential = (after[:, [1, 3]] < 1).all(1)
    best = int(np.argmin(score[25:])) + 25
    at_start = bool((ratios[24, [1, 3]] < 1).all())
    if success:
        group = "late_success"
    elif potential.any():
        group = "object_pose_only"
    elif (after[:, 1] < 1).any():
        group = "object_position_without_matching_angle"
    else:
        group = "outside_object_position"
    return {**item, "group": group, "ratios_at_25": ratios[24].tolist(),
            "best_step_after_25": best+1, "best_ratios_after_25": ratios[best].tolist(),
            "object_pose_at_25": at_start, "object_pose_after_25": bool(potential.any()),
            "pusher_position_after_25": bool((after[:, 0] < 1).any()),
            "joint_position_after_25": bool((after[:, 2] < 1).any()),
            "max_object_translation_after_25": float(
                np.linalg.norm(states[25:, 2:4] - states[24, 2:4], axis=1).max()),
            "min_object_angle_ratio_after_25": float(after[:, 3].min()),
            "min_object_position_ratio_after_25": float(after[:, 1].min())}


def summarize(items: list[dict]) -> dict:
    """Preserve all starts. The success criterion is evaluated only once per step."""
    late = [r for r in items if r["steps"] > 25]
    failed = [r for r in late if not r["success"]]
    return {"starts": len(items), "replanned": len(late), "failed": len(failed),
            "groups": dict(Counter(r["group"] for r in items)),
            "rows_with_negative_angle": sum(r["negative_angle_steps"] > 0 for r in items),
            "rows_with_different_angle_acceptance": sum(
                r["different_angle_acceptance"] > 0 for r in items),
            "failed_object_pose_at_25": sum(r["object_pose_at_25"] for r in failed),
            "failed_object_pose_at_25_or_later": sum(
                r["object_pose_at_25"] or r["object_pose_after_25"] for r in failed),
            "failed_with_joint_position": sum(r["joint_position_after_25"] for r in failed),
            "failed_object_moves_less_than_one": sum(
                r["max_object_translation_after_25"] < 1. for r in failed),
            "failed_with_pusher_in_range": sum(r["pusher_position_after_25"] for r in failed)}


def ensure_development(row: dict) -> None:
    check(row["task"] == "pusht" and row["split"] == "dev" and row["actuator"] == "nominal"
          and row["eval_seed"] not in e1.CANONICAL_SEEDS, "Only nominal development PushT supported")


def replay(row: dict, home: Path) -> tuple[list[dict], np.ndarray]:
    """Replay all executed primitives, including on partially terminated batches."""
    ensure_development(row)
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import eval as upstream

    check(Path(upstream.__file__).resolve() == e1.REFERENCE/"eval.py", "Wrong reference")
    n = row["n_eval"]
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name="pusht", overrides=[f"eval.num_eval={n}", f"cache_dir={home}"])
    cfg.world.max_episode_steps = 100
    dataset = upstream.get_dataset(cfg, cfg.eval.dataset_name)
    sent = executed(row)
    live = np.array(row["trace"]["live_steps"])
    ended = np.array(row["episode_successes"], dtype=bool)
    policy = RecordedPolicy(sent, live.tolist())
    states = np.full((n, len(sent), 7), np.nan)
    targets = np.full((n, 7), np.nan)
    world = upstream.swm.World(**cfg.world, image_shape=(224, 224))
    step = world.envs.step

    def record(actions, mask=None):
        t = policy.step
        idx = np.flatnonzero(live >= t)
        active = np.arange(n) if mask is None else np.flatnonzero(mask)
        check(np.array_equal(idx, active) and np.array_equal(sent[t-1, idx], actions[idx]),
              "Different actions in replay")
        result = step(actions, mask=mask)
        _, _, term, trunc, _ = result
        check(not trunc.any() and np.array_equal(term, ended & (live == t)), "Different termination")
        for i in idx:
            env = world.envs.envs[i].unwrapped
            if t == 1:
                targets[i] = env.goal_state
            check(np.array_equal(env.goal_state, targets[i]), "Target drift")
            states[i, t-1] = env._get_obs()
        return result

    try:
        world.set_policy(policy)
        with reset.common_prefix(type(world), row["eval_seed"]) as actual, patch.object(world.envs, "step", record):
            results = world.evaluate(dataset=dataset, episodes_idx=[e for e, _ in row["starts"]],
                                     start_steps=[s for _, s in row["starts"]], eval_budget=50,
                                     goal_offset=25, video=None,
                                     callables=OmegaConf.to_container(cfg.eval.callables, resolve=True))
        reset.validate(row, actual)
        check(np.array_equal(results["episode_successes"], ended) and policy.step == len(sent),
              "Different stop times in replay")
    finally:
        close_world(world)
    rows = [episode(states[i, :live[i]], targets[i], bool(ended[i])) for i in range(n)]
    return rows, states


def forecast_at_25(identity: dict) -> dict[int, dict]:
    """Endpoint errors available before the next command, in the model's own basis."""
    trace = identity["trace"]
    if len(trace["plans"]) == 1:
        return {}
    slots = trace["plans"][1]["slots"]
    x = unpack(trace["identity_latents"][0], identity["n_eval"])[slots]
    y = unpack(trace["identity_latents"][1], len(slots))[:, 0]
    initial, goal, endpoint = x[:, 0], x[:, 1], x[:, -1]
    summary = {"forecast_mse": np.square(endpoint-y).mean(1),
               "remaining_mse": np.square(goal-y).mean(1),
               "predicted_remaining_mse": np.square(goal-endpoint).mean(1),
               "movement_mse": np.square(y-initial).mean(1)}
    return {s: {k: float(v[i]) for k, v in summary.items()} for i, s in enumerate(slots)}


def collect(folder: Path, home: Path, modes: list[str]) -> dict:
    """Aggregate a committed panel without invoking the actor or a new prediction."""
    summary = read(folder/"summary.json")
    check(summary["split"] == "dev" and summary["tasks"] == ["pusht"]
          and summary["actuator"] == "nominal", "Development records only")
    check(summary == audit(folder, home), "Raw controls do not match the audited summary")
    check(modes and len(set(modes)) == len(modes) and "direct" in modes, "Require Direct and unique arms")
    check(all(m == "direct" or m in summary["comparisons"] for m in modes), "Unknown control")
    versions = {k: importlib.metadata.version(k) for k in ("pymunk", "stable-worldmodel", "numpy", "gymnasium")}
    draws = {}
    for path in sorted(folder.glob("dev-pusht-s*-e*-direct.json")):
        key = path.name.removesuffix("-direct.json")
        identity = read(folder/f"{key}-identity.json")
        reset.validate(identity, read(path)["paired_reset"])
        check(identity["versions"]["stable-worldmodel"] == versions["stable-worldmodel"],
              "Use the original environment release")
        errors = forecast_at_25(identity)
        saved = {"starts": identity["starts"], "latent": {str(k): v for k, v in errors.items()}, "arms": {}}
        direct_states = None
        for mode in ["direct", *(m for m in modes if m != "direct")]:
            rows, states = replay(read(folder/f"{key}-{mode}.json"), home)
            if mode == "direct":
                direct_states = states
            check(np.array_equal(states[:, :25], direct_states[:, :25], equal_nan=True),
                  "Physical trajectory changed before feedback")
            check(list(errors) == [i for i, r in enumerate(rows) if r["steps"] > 25], "Wrong latent rows")
            saved["arms"][mode] = {"summary": summarize(rows), "episodes": rows}
            print(key, mode, saved["arms"][mode]["summary"], flush=True)
        draws[key] = saved
    check(len(draws) == summary["n_cells"], "Missing development draw")
    return {"scope": "development_posthoc_tape_replay", "draws": draws, "versions": versions,
            "audit_sha256": e1.sha256_file(folder/"summary.json"), "script_sha256": e1.sha256_file(Path(__file__))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    parser.add_argument("--modes", nargs="+", default=["direct"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.environ.update(STABLEWM_HOME=str(args.home.resolve()), HF_HUB_OFFLINE="1", SDL_VIDEODRIVER="dummy")
    data = collect(args.folder, args.home.resolve(), args.modes)
    if args.verify or args.out.exists():
        check(read(args.out) == data, "Different PushT replay")
    else:
        e1.write_json(args.out, data)


if __name__ == "__main__":
    main()
