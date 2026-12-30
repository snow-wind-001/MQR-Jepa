"""Pair missing Cube reset randomness without writing to the simulator state.

SWM Cube discards the supplied seed, samples its variation space with None,
and the environment constructs a new Box for each of two settling actions.
Restoring qpos/qvel from the archive does not restore ctrl or warmstart.
Only the sequential reset is instrumented. The planner never sees these data.
"""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

RULE = "cube_missing_reset_seed_draw_slot_four_streams_v1"


def seeds(draw: int, slot: int) -> list[int]:
    """Separate legacy task selection, Gym environment, variations, and settling actions."""
    if draw < 0 or slot < 0:
        raise ValueError("Negative draw or slot")
    return np.random.SeedSequence([draw, slot]).generate_state(4).tolist()


def _implementation() -> str:
    return sha256(Path(__file__).read_bytes()).hexdigest()


def _physics(world) -> str:
    """Digest the complete MuJoCo integration state in fixed environment order."""
    import mujoco

    h = sha256()
    fields = mujoco.mjtState.mjSTATE_INTEGRATION
    for wrapped in world.envs.envs:
        env = wrapped.unwrapped
        state = np.empty(mujoco.mj_stateSize(env._model, fields), np.float64)
        mujoco.mj_getState(env._model, env._data, state, fields)
        if not np.isfinite(state).all():
            raise ValueError("Nonfinite Cube integration state")
        h.update(state.astype("<f8", copy=False).tobytes())
    return h.hexdigest()


def _seeded_reset(env, original, draw: int, slot: int, seed: int, options):
    """Use the original reset and original action distribution with local RNGs."""
    if seed != draw + slot or env._mode != "task":
        raise ValueError("Expected ordered SWM Cube task reset")
    legacy, gym, variation, settling = seeds(draw, slot)
    action_box = env.action_space
    action_box.seed(settling)
    getter = type(env).action_space
    seed_space = env.variation_space.seed

    def fixed_variation(seed=None):
        if seed is not None:
            raise ValueError("Cube now provides its own variation seed")
        return seed_space(variation)

    def box(obj):
        return action_box if obj is env else getter.__get__(obj, type(obj))

    state = np.random.get_state()
    try:
        np.random.seed(legacy)
        env.np_random = np.random.default_rng(gym)
        with patch.object(type(env), "action_space", property(box)), \
                patch.object(env.variation_space, "seed", fixed_variation):
            return original(env, seed=seed, options=options)
    finally:
        np.random.set_state(state)


@contextmanager
def common_prefix(cls: type, draw: int):
    """Require exactly one original reset and hash each pre-intervention state."""
    entry, evaluate = cls.reset, cls._run
    receipt = {}

    def reset(world, seed=None, options=None):
        units = [wrapped.unwrapped for wrapped in world.envs.envs]
        if receipt or seed is not None or not units or not all(
                type(u).__name__ == "CubeEnv" and type(u) is type(units[0]) for u in units):
            raise ValueError("Expected one unseeded Cube dataset reset")
        cube = type(units[0])
        original = cube.reset
        streams = []

        def paired(env, seed=None, options=None):
            i = len(streams)
            if i >= len(units) or env is not units[i]:
                raise ValueError("Unexpected Cube reset order")
            streams.append(seeds(draw, i))
            return _seeded_reset(env, original, draw, i, seed, options)

        with patch.object(cube, "reset", paired):
            response = entry(world, seed=int(draw), options=options)
        if len(streams) != len(units):
            raise ValueError("Incomplete Cube reset")
        receipt.update(rule=RULE, streams=streams, implementation=_implementation(),
                       reset_sha256=_physics(world))
        return response

    def run(world, *args, **kwargs):
        if not receipt or "restored_sha256" in receipt:
            raise ValueError("Missing or repeated Cube dataset evaluation")
        receipt["restored_sha256"] = _physics(world)
        prefix = []
        step = world.envs.step

        def observe(*a, **kw):
            output = step(*a, **kw)
            if len(prefix) < 25:
                prefix.append(_physics(world))
            return output

        with patch.object(world.envs, "step", observe):
            result = evaluate(world, *args, **kwargs)
        receipt["physical_prefix"] = prefix
        return result

    with patch.object(cls, "reset", reset), patch.object(cls, "_run", run):
        yield receipt


def validate(row: dict, expect: dict | None = None) -> None:
    """Reject missing or different reset evidence, including solver warmstart."""
    if row["task"] != "cube":
        if "cube_reset" in row:
            raise ValueError("Unexpected Cube reset data")
        return
    receipt = row.get("cube_reset", {})
    if (receipt.get("rule") != RULE or receipt.get("implementation") != _implementation()
            or receipt.get("streams") != [seeds(row["eval_seed"], i) for i in range(row["n_eval"])]
            or len(receipt.get("physical_prefix", [])) != min(25, row["trace"]["primitive_steps"])):
        raise ValueError("Wrong or missing Cube reset")
    for digest in [receipt.get("reset_sha256", ""), receipt.get("restored_sha256", ""),
                   *receipt["physical_prefix"]]:
        if len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
            raise ValueError("Malformed Cube state digest")
    if expect is not None and receipt != expect:
        raise ValueError("Different Cube integration state during common prefix")
