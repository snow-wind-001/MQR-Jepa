"""Recheck the development PushT reset effect and paired rollout repeatability.

Run this in the pinned INTACT-JEPA environment. No selection or control uses
these physics measurements. The continuation and view diagnostics reuse the
original scripts, which still reproduce their archived TwoRoom results.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, executed, paired, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_reset as reset


def require_paired(row: dict) -> None:
    """Keep this diagnostic separate from the released test records."""
    check(row["task"] == "pusht" and row["split"] == "dev" and row["actuator"] == "nominal"
          and row["eval_seed"] not in e1.CANONICAL_SEEDS, "Nominal development PushT only")
    reset.validate(row)


def compare_repeats(rows: list[dict]) -> dict:
    """Check two independent runs of both the unchanged planner and the logger."""
    check([r["mode"] for r in rows] == ["direct", "identity"] * 2, "Need both duplicate pairs")
    base = rows[0]
    check(len({r["rollout_started_ns"] for r in rows}) == 4, "Duplicated rollout")
    for r in rows:
        require_paired(r)
        reset.validate(r, base["paired_reset"])
        check(r["starts"] == base["starts"] and r["episode_successes"] == base["episode_successes"]
              and all(r["trace"][k] == base["trace"][k] for k in (
                  "solver_calls", "live_steps", "all_actions_sha256")), "Different live execution")
        if r["mode"] == "identity":
            paired(base, r)
    paired(rows[2], rows[3])
    check(rows[1]["trace"]["identity_latents"] == rows[3]["trace"]["identity_latents"],
          "Different recorded latents")
    return {"paired_reset":base["paired_reset"], "starts":base["starts"],
            "actions":base["trace"]["all_actions_sha256"], "live_steps":base["trace"]["live_steps"],
            "successes":base["episode_successes"], "n_success":sum(base["episode_successes"])}


def physical_replay(row: dict, home: Path) -> dict:
    """Compare fixed commands after two specified resets. Keep stopped slots still."""
    import h5py
    from stable_worldmodel.envs.pusht.env import PushT

    require_paired(row)
    actions = executed(row)[:25]
    eps, steps = np.array(row["starts"]).T
    with h5py.File(home/"datasets/pusht_expert_train.h5", "r") as f:
        check("seed" not in f, "The dataset supplies a reset seed")
        indices = f["ep_offset"][:][eps] + steps
        x, y = (np.stack([f["state"][i+dt] for i in indices]) for dt in (0, 25))

    def run(draw: int, clear: bool = False) -> np.ndarray:
        history = np.empty((len(actions)+1, len(x), 10), dtype="<f8")
        for i, (initial, target) in enumerate(zip(x, y)):
            env = PushT()
            try:
                env.reset(seed=draw+i)
                if clear:
                    env.block.velocity, env.block.angular_velocity = (0, 0), 0
                env._set_state(initial)
                env._set_goal_state(target)
                done = False
                for t in range(len(actions)+1):
                    if t and not done and np.isfinite(actions[t-1, i]).all():
                        _, _, done, trunc, _ = env.step(actions[t-1, i])
                        check(not trunc, "Unexpected truncated development episode")
                    a, b = env.agent, env.block
                    history[t, i] = (*a.position, *a.velocity, *b.position,
                                     b.angle, *b.velocity, b.angular_velocity)
            finally:
                env.close()
        check(np.isfinite(history).all(), "Nonfinite physics")
        return history

    def diff(a: np.ndarray, b: np.ndarray) -> dict:
        return {"restored":np.flatnonzero((a[0] != b[0]).any(1)).tolist(),
                "final":np.flatnonzero((a[-1] != b[-1]).any(1)).tolist(),
                "any":np.flatnonzero((a != b).any((0, 2))).tolist(),
                "max":float(np.max(np.abs(a-b)))}

    seed = row["eval_seed"]
    fixed = run(seed)
    receipt = row["paired_reset"]
    check([sha256(a.tobytes()).hexdigest() for a in fixed] ==
          [receipt["restored_sha256"], *receipt["physical_prefix"]], "Physical tape differs")
    same = diff(fixed, run(seed))
    check(not same["any"], "Nondeterministic seeded physical replay")
    return {"same_seed":same, "other_seed":diff(fixed, run(seed+1)),
            "other_seed_zero_velocity":diff(run(seed, True), run(seed+1, True))}


def repeat(folder: Path, second: Path, home: Path) -> dict:
    """Verify complete raw logs, and reject reused paths."""
    check(folder.resolve() != second.resolve(), "Provide another run")
    rows, sources = [], []
    for base in (folder, second):
        summary = read(base/"summary.json")
        check(summary == audit(base, home) and summary["n_cells"] == 1, "Require one verified draw")
        for mode in ("direct", "identity"):
            path, = base.glob(f"dev-pusht-*-{mode}.json")
            sources.append(e1.sha256_file(path))
            rows.append(read(path))
    return {"files":sources, "repeated":compare_repeats(rows), "physics":physical_replay(rows[0], home)}


def continuation(folder: Path, home: Path) -> dict:
    from analysis import mqr_jepa_intact_continuation as cont

    original = cont.replay

    def replay(context: tuple, row: dict) -> dict:
        require_paired(row)
        with reset.common_prefix(context[0].swm.World, row["eval_seed"]) as receipt:
            result = original(context, row)
        reset.validate(row, receipt)
        return result

    check(read(folder/"summary.json")["tasks"] == ["pusht"], "PushT only")
    for path in folder.glob("dev-pusht-s*-e*-direct.json"):
        base = read(path)
        require_paired(base)
        for mode in ("identity", "frame_ring"):
            reset.validate(read(folder/path.name.replace("-direct.", f"-{mode}.")), base["paired_reset"])
    with patch.object(cont, "replay", replay):
        data = cont.collect(folder, home)
    return data


def render(home: Path) -> dict:
    from analysis import mqr_jepa_intact_render as views
    import stable_worldmodel as swm

    with reset.fixed_start(swm.World, 32601) as receipt:
        data = views.collect(home, "pusht", 3072, 16)
    check(data["seed"] == receipt["seeds"][0], "Draw mismatch")
    return {**data, "reset":receipt}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("repeat", "render", "continuation"))
    p.add_argument("folders", type=Path, nargs="*")
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(len(args.folders) == {"repeat":2, "render":0, "continuation":1}[args.mode], "Wrong folder count")
    os.environ.update(STABLEWM_HOME=str(args.home.resolve()), HF_HUB_OFFLINE="1", SDL_VIDEODRIVER="dummy")
    result = {"repeat":repeat, "continuation":continuation, "render":render}[args.mode](
        *args.folders, home=args.home.resolve())
    result["reset_sources"] = {"runner":reset.implementation(), "audit":e1.sha256_file(Path(__file__))}
    if args.verify or args.out.exists():
        check(result == read(args.out), "Replay changed")
    else:
        e1.write_json(args.out, result)
    if args.mode == "continuation":
        for k, record in result["cells"].items():
            for h, v in record["horizons"].items():
                print(k, h, v["n"], v["mse"])
    elif args.mode == "render":
        print(result["pixels"]["mae"], result["relative_mse"], result["encoding"]["strict_top1"])
    else:
        print(result["repeated"]["n_success"], result["physics"])


if __name__ == "__main__":
    main()
