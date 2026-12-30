"""Pair unspecified PushT reset randomness across unchanged upstream E1 calls.

The archive contains no environment seed column. In the pinned SWM revision
a random reset precedes _set_state and the latter runs a physical step. Bind
only that randomness to the draw. Record hashes out of band. No planner receives
the simulator state, seed, or extra pixels. Non-PushT tasks are untouched.
"""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_intact_eval as e1

RULE = "pusht_no_dataset_seed_use_draw_plus_slot"


def implementation() -> str:
    return sha256(Path(__file__).read_bytes()).hexdigest()


def physics(world) -> bytes:
    """Digest inputs only. The Pymunk quantities below have read-only getters."""
    units = [env.unwrapped for env in world.envs.envs]
    if not all(type(u).__name__ == "PushT" for u in units):
        raise ValueError("Only upstream PushT may use this reset rule")
    state = np.array([[*u.agent.position, *u.agent.velocity, *u.block.position,
                       u.block.angle, *u.block.velocity, u.block.angular_velocity] for u in units], dtype="<f8")
    if state.shape != (world.num_envs, 10) or not np.isfinite(state).all():
        raise ValueError("Malformed PushT audit state")
    return state.tobytes()


@contextmanager
def fixed_start(cls: type, draw: int):
    """Supply a missing seed only, never overwrite an archive-provided one."""
    if draw < 0:
        raise ValueError("Invalid reset seed")
    original = cls.reset
    receipt = {}

    def reset(world, seed=None, options=None):
        if receipt or seed is not None:
            raise ValueError("Expected a single PushT reset with no dataset seed")
        result = original(world, seed=int(draw), options=options)
        seeds = list(range(draw, draw + world.num_envs))
        if not np.array_equal(seeds, world.envs.seeds):
            raise RuntimeError("SWM reset did not apply draw plus slot")
        receipt.update(rule=RULE, seeds=seeds, reset_sha256=sha256(physics(world)).hexdigest(),
                       implementation=implementation())
        return result

    with patch.object(cls, "reset", reset):
        yield receipt


@contextmanager
def common_prefix(cls: type, draw: int):
    """Audit the restored physical state and each completed step up to replan."""
    original = cls._run
    with fixed_start(cls, draw) as receipt:
        def run(world, *args, **kwargs):
            if not receipt or "restored_sha256" in receipt:
                raise ValueError("Missing or repeated PushT dataset evaluation")
            receipt["restored_sha256"] = sha256(physics(world)).hexdigest()
            prefix = []
            step = world.envs.step

            def observe(*a, **kw):
                output = step(*a, **kw)
                if len(prefix) < 25:
                    prefix.append(sha256(physics(world)).hexdigest())
                return output

            with patch.object(world.envs, "step", observe):
                result = original(world, *args, **kwargs)
            receipt["physical_prefix"] = prefix
            return result

        with patch.object(cls, "_run", run):
            yield receipt


def validate(row: dict, expect: dict | None = None) -> None:
    """Require an identical paired reset record for a given training weight and draw."""
    if row["task"] != "pusht":
        if "paired_reset" in row:
            raise ValueError("Unexpected reset intervention outside PushT")
        return
    receipt = row.get("paired_reset", {})
    draw = int(row["eval_seed"])
    if (row.get("environment_seeds") is not None or receipt.get("rule") != RULE
            or receipt.get("implementation") != implementation()
            or receipt.get("seeds") != list(range(draw, draw + row["n_eval"]))
            or len(receipt.get("physical_prefix", [])) != min(25, row["trace"]["primitive_steps"])):
        raise ValueError("Wrong or missing PushT reset record")
    for digest in [receipt.get("reset_sha256", ""), receipt.get("restored_sha256", ""),
                   *receipt["physical_prefix"]]:
        if len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
            raise ValueError("Malformed physics digest")
    if expect is not None and receipt != expect:
        raise ValueError("Different initial physics or common prefix")


@contextmanager
def registered():
    """Use as the outermost cell dispatch, including mixed adapter groups."""
    original, writer = e1.run_cell, e1.write_json
    initial = implementation()

    def dispatch(evaluator, args, task, train_seed, seed, mode, *rest):
        if task != "pusht":
            return original(evaluator, args, task, train_seed, seed, mode, *rest)
        reference = args.out / f"{args.split}-pusht-s{train_seed}-e{seed}-direct.json"
        prior = None
        if mode != "direct":
            import json
            direct = json.loads(reference.read_text())
            validate(direct)
            prior = direct["paired_reset"]

        def save(path, row):
            if row.get("task") != task or implementation() != initial:
                raise RuntimeError("Unexpected write inside paired reset")
            row["paired_reset"] = dict(receipt)
            validate(row, prior)
            return writer(path, row)

        with common_prefix(evaluator.swm.World, seed) as receipt, patch.object(e1, "write_json", save):
            return original(evaluator, args, task, train_seed, seed, mode, *rest)

    with patch.object(e1, "run_cell", dispatch):
        yield


if __name__ == "__main__":
    from experiments import mqr_jepa_intact_inverse as inverse
    from experiments import mqr_jepa_intact_replan as replan

    with inverse.registered(), replan.registered(), registered():
        e1.main()
