"""Offline Cube scheduler equivalence on deterministic actions, no E1 starts.

Use one set of locally initialized MuJoCo states, restore them before both
runs and compare all rendered pixels, plant integration states, rewards and
termination masks at each primitive. No expert archive or model is opened.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_render import gl_info
from experiments.mqr_jepa_intact_eval import REFERENCE, sha256_file, write_json
from experiments.mqr_jepa_intact_world import CubeScheduler, close_world


def compare(count: int, steps: int, workers: int, seed: int,
            saved: list[list[float]] | None = None) -> tuple:
    import mujoco
    import stable_worldmodel as swm
    from hydra import compose, initialize_config_dir

    check(count >= 2 and steps > 1 and workers >= 2, "Need a nontrivial rendering workload")
    with initialize_config_dir(version_base=None, config_dir=str(REFERENCE/"config/eval")):
        cfg = compose(config_name="cube", overrides=[f"eval.num_eval={count}"])
    cfg.world.max_episode_steps = 100
    renderer = gl_info()
    world = swm.World(**cfg.world, image_shape=(224, 224))
    units = [e.unwrapped for e in world.envs.envs]
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    rng = np.random.default_rng(seed)
    cmds = rng.uniform(-.4, .4, (steps, count, 5)).astype(np.float32)
    def measure(obj):
        data = np.empty(mujoco.mj_stateSize(obj.model, spec))
        mujoco.mj_getState(obj.model, obj._data, data, spec)
        return data
    def replay(initial, concurrency):
        world.reset(seed=seed)
        for i, obj in enumerate(units):
            # Keep local experiment independent of unseeded upstream task
            # choices and variation draws before state restoration.
            mujoco.mj_setState(obj.model, obj._data, initial[i], spec)
            mujoco.mj_forward(obj.model, obj._data)
            obj.set_target_pos(0, np.array([.59, .28, .24]), np.array([1., 0., 0., 0.]))
            obj._success = False
        begin = monotonic()
        runner = CubeScheduler(world.envs, concurrency) if concurrency > 1 else None
        out, active = [], np.ones(count, dtype=bool)
        start = digest(np.stack([measure(x) for x in units]))
        try:
            for i, command in enumerate(cmds):
                # Explicitly test the selective mask as well as the all-live case.
                if i == steps//2:
                    active[::3] = False
                _, rewards, terminated, truncated, info = world.envs.step(
                    command, mask=None if active.all() else active)
                check(active.any(), "No environments left before the last step")
                ids = np.flatnonzero(active)
                out.append({"active": ids.tolist(), "state": digest(np.stack([measure(units[j]) for j in ids])),
                            "rgb": digest(info["pixels"][ids]), "reward": digest(rewards),
                            "terminated": digest(terminated), "truncated": digest(truncated)})
                active &= ~(terminated | truncated)
        finally:
            if runner:
                runner.close()
        return {"initial_state": start, "frames": out}, monotonic()-begin
    try:
        world.reset(seed=seed)
        # OGBench can resample a yaw even with a seed. Archive the integration
        # states so validation can use exactly the same states on a rerun.
        initial = np.stack([measure(obj) for obj in units])
        if saved is not None:
            restored = np.asarray(saved, dtype=np.float64)
            check(restored.shape == initial.shape and np.isfinite(restored).all(), "Invalid snapshot")
            initial = restored
        serial, baseline = replay(initial, 1)
        parallel, elapsed = replay(initial, workers)
        check(serial == parallel, "A state, rendered frame, reward or termination mask changed")
        report = {"scope": "local_scheduler_check", "workers": workers, "count": count, "steps": steps,
                  "seed": seed, "threads": os.environ.get("LP_NUM_THREADS"),
                  "renderer": renderer, "command_sha256": digest(cmds),
                  "scheduler_sha256": sha256_file(ROOT/"experiments/mqr_jepa_intact_world.py"),
                  "script_sha256": sha256_file(Path(__file__)),
                  "paired_frames": sum(len(d["active"]) for d in serial["frames"]),
                  "snapshots_sha256": sha256(initial.tobytes()).hexdigest(), "snapshots": initial.tolist(),
                  "serial": serial, "parallel": parallel, "equal": serial == parallel}
        return report, baseline, elapsed
    finally:
        close_world(world)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=72111)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    archived = read(args.out) if args.verify else None
    check(archived is not None or not args.out.exists(), "Preserve an existing run")
    result, baseline, elapsed = compare(args.count, args.steps, args.workers, args.seed,
                                        archived["snapshots"] if archived else None)
    if archived:
        archived.pop("seconds")
        check(archived == result, "Replay from the original integration states diverged")
    else:
        write_json(args.out, {**result, "seconds": {"serial": baseline, "parallel": elapsed}})
    check(read(args.out)["serial"] == result["parallel"], "Unequal archived comparisons")
    print("Equal frames:", result["paired_frames"], "serial / parallel seconds", baseline, elapsed)


if __name__ == "__main__":
    main()
