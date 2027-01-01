"""Development-only first intervention audit on the frozen Route A policy.

Every fork starts *before* navigation. Only the prefix of applied commands
changes. Keep the remaining horizon, goal, physical state and policy fixed,
updating recurrent state from each branch's own observations and commands.
"""
from __future__ import annotations

import argparse
from copy import copy
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from experiments import mqr_jepa_route_a_p1 as p1


def source(seed: int, cache: Path) -> tuple[p1.BidirectionalMQRJEPAWorldModel, str]:
    """Reuse the original raw P1 source cache or build it on physical GPU 0."""
    if seed not in p1.DEV_SEEDS:
        raise ValueError("Only P1 development seeds are available")
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    _, records, cf = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    device = p1.validate_compute_device("cuda:0", 1)
    model, info = p1.source_model(records, p1.RouteAP1Config(), cf, seed=seed, steps=160,
                                  device=device, cache=cache)
    return model.cpu().eval().requires_grad_(False), info["source_key"]


def episode(env: p1.PushCubeV4Env, seed: int, setting: str, index: int,
            *, split: str = "audit") -> p1.ContactEpisodeV4:
    """Create a test fixture. Never expose episode metadata or references to a policy."""
    if seed not in p1.DEV_SEEDS or not 0 <= index < 1000:
        raise ValueError("Bad development seed or index")
    if split == "audit":
        if index >= 8 or setting not in p1.ALL_REGIMES:
            raise ValueError("Expected an original P1 audit case")
        offset = 41000 if setting == "nominal" else 31000 + 8 * p1.TARGET_REGIMES.index(setting)
        geom = seed * 100000 + offset + index
        jitter = geom + 4000
    else:
        stage = ("support", "anchor", "validation", "test", "transfer").index(split)
        key = np.random.SeedSequence([20270101, seed, stage, index]).generate_state(2, np.uint64)
        geom, jitter = map(int, key)
    return p1._build_probe_dynamics_episode(
        env, regime_name=setting, geom_seed=geom, phys_jitter_seed=jitter,
        shift_split="nominal" if setting == "nominal" else "heldout_unseen")


def start_id(ep: p1.ContactEpisodeV4) -> str:
    """Physical start and goal only. Matched hidden shifts share this key."""
    return sha256(ep.obs_seq[-1].tobytes() + ep.goal_obs.tobytes()).hexdigest()


def forks(env: p1.PushCubeV4Env, ep: p1.ContactEpisodeV4, count: int) -> list:
    """Clone mjSTATE_INTEGRATION including warm starts. Share only immutable model data."""
    obs = env.reset(goal_xy=ep.goal_xy, qpos=ep.init_qpos, qvel=ep.init_qvel, env_params=ep.env_params)
    p1._stationary_reading(obs, ep.obs_seq[-1])
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    initial = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, env.data, initial, spec)
    branches = []
    for _ in range(count):
        branch = copy(env)
        branch.data = mujoco.MjData(env.model)
        mujoco.mj_setState(env.model, branch.data, initial, spec)
        branches.append(branch)
    return branches


def advance(env: p1.PushCubeV4Env, action: np.ndarray) -> tuple[np.ndarray, bool, bool]:
    """Use the original speed bound and collision-first termination."""
    obs, info = env.step_physics(action)
    collision = bool(info["hit_wall"])
    return obs, bool(not collision and info["reached"] and info["cube_speed"] < .40), collision


def coverage(wins: np.ndarray, best: int) -> dict:
    """Compare chosen to best available, keeping the continuation identical."""
    wins = np.asarray(wins, dtype=bool)
    if wins.shape != (13,) or not 0 <= best < 13:
        raise ValueError("Expected all thirteen modes and a valid choice")
    return dict(chosen=int(wins[best]), available=int(wins.any()),
                missed=int(wins.any() and not wins[best]), empty=int(not wins.any()))


@torch.no_grad()
def audit_start(model: p1.BidirectionalMQRJEPAWorldModel, env: p1.PushCubeV4Env,
                ep: p1.ContactEpisodeV4) -> dict:
    """Try all 13 first actions and all 13 initial blocks plus an untreated MPC arm."""
    width = 27
    pool = forks(env, ep, width)
    state = model.reset_online_state(width)
    goal = model.encode(torch.tensor(ep.goal_obs).expand(width, -1))[1]
    prev = torch.zeros(width, 2)
    for frame, act in zip(ep.obs_seq[:-1], ep.hist_actions, strict=True):
        _, _, state, _ = model.step_online_rings(torch.tensor(frame).expand(width, -1), prev, state)
        prev = torch.tensor(act).expand(width, -1)
    mpc = p1.CandidateMPCController(model)
    obs = np.tile(ep.obs_seq[-1], (width, 1))
    wins, hits = np.zeros((2, width), bool)
    traces = [sha256() for _ in pool]
    for t in range(p1.MAX_NAV_STEPS):
        _, z, state, _ = model.step_online_rings(obs, prev, state)
        prev, info = mpc.evaluate_candidates(z, state.m_t, goal, prev, ring_readouts=state.ring_readouts)
        if t == 0:
            plan = info["candidates"][0].clone()
            best = int(info["best_idx"][0])
            prev[1:14] = plan[:, 0]
        if t < mpc.horizon:
            prev[14:] = plan[:, t]
        commands = prev.numpy()
        for i in np.flatnonzero(~(wins | hits)):
            obs[i], wins[i], hits[i] = advance(pool[i], commands[i])
            traces[i].update(commands[i].tobytes() + obs[i].tobytes())
        if (wins | hits).all():
            break
    if traces[0].digest() != traces[best + 1].digest():
        raise RuntimeError("Chosen first-action fork did not reproduce the untreated arm")
    return dict(start=start_id(ep), mpc=int(wins[0]), wall=int(hits[0]),
                unique=len(torch.unique(plan[:, 0], dim=0)),
                first=coverage(wins[1:14], best), block=coverage(wins[14:], best),
                digest=sha256(b"".join(h.digest() for h in traces) + wins.tobytes() + hits.tobytes()).hexdigest())


def run(seed: int, cache: Path) -> dict:
    model, key = source(seed, cache)
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    rows, starts = {}, set()
    for name in p1.ALL_REGIMES:
        runs = [audit_start(model, env, episode(env, seed, name, i)) for i in range(8)]
        starts.update(r["start"] for r in runs)
        row = {k: sum(r[k] for r in runs) for k in ("mpc", "wall", "unique")}
        for arm in ("first", "block"):
            row[arm] = {k: sum(r[arm][k] for r in runs) for k in runs[0][arm]}
        row["digest"] = sha256("".join(r["start"] + r["digest"] for r in runs).encode()).hexdigest()
        rows[name] = row
    if len(starts) != 32:
        raise ValueError("Repeated audit start")
    return dict(seed=seed, source=key, per_setting=8, settings=rows)


def emit(result: dict, output: Path, verify: bool) -> None:
    """A rerun can verify existing summaries, never overwrite a checkpoint."""
    if verify:
        if json.loads(output.read_text()) != result:
            raise ValueError(f"Replay differs from {output}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".external/jepa-study/cache/p1"))
    parser.add_argument("--seed", type=int, choices=p1.DEV_SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    row = run(args.seed, args.cache)
    emit(row, args.out, args.verify)
    print("Verified" if args.verify else "Saved", args.out)


if __name__ == "__main__":
    main()
