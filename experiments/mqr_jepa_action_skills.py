"""Learn and validate small skills in real MuJoCo rollouts on development seeds.

Support is blocked by the experimenter. Every policy sees public observations
and the same frozen neural MPC. Only evaluation code holds regime labels.
Never use the diagnostic counterfactual branches to train a skill.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from experiments import mqr_jepa_skill_forks as f
from experiments import mqr_jepa_route_a_p1 as p1
from mqr.jepa.action_skill import ActionBatch, BASE, Head, Library, Search, signature
from mqr.jepa.skill_lifecycle import SkillBank, Trial


MODES = ("static", "decay", "phase")
OPS = ("calibrate", "fixed", "grow")
BATCH, ROUNDS, VALID, ANCHOR, TEST = 16, 4, 12, 8, 12


@torch.no_grad()
def innovations(model: p1.BidirectionalMQRJEPAWorldModel, obs: np.ndarray,
                commands: np.ndarray) -> np.ndarray:
    """Use the ten real probe transitions only, excluding fixture resets."""
    if obs.shape != (len(obs), 11, 16) or commands.shape != (len(obs), 10, 2):
        raise ValueError("Expected complete ten-transition probe")
    state = model.reset_online_state(len(obs))
    prev = np.zeros((len(obs), 2), np.float32)
    _, _, state, _ = model.step_online_rings(obs[:, 0], prev, state)
    trace = []
    for i in range(10):
        _, _, state, info = model.step_online_rings(obs[:, i+1], commands[:, i], state)
        trace.append(info["delta_jepa"].numpy())
    return np.stack(trace, 1)


def keys(model: p1.BidirectionalMQRJEPAWorldModel, eps: list, mode: str) -> np.ndarray:
    obs = np.stack([ep.obs_seq[:11] for ep in eps])
    cmd = np.stack([ep.hist_actions[:10] for ep in eps])
    return signature(innovations(model, obs, cmd), mode)


def utility(success: np.ndarray, collision: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Outcome rewards plus dense feedback from visible goal gap and cube speed."""
    gap = np.linalg.norm(last[:, 10:12], axis=1)
    speed = 2*np.linalg.norm(last[:, 6:8], axis=1)
    return 2.*success - collision.astype(float) - gap - .12*np.minimum(speed, 4.)


@torch.no_grad()
def execute(model: p1.BidirectionalMQRJEPAWorldModel, eps: list, heads: list[Head],
            *, lateral_sign: np.ndarray | None = None) -> dict:
    """Execute each head once, optionally using an inferred lateral motor frame.

    Re-express the observed probe commands and physical outputs in opposite
    directions. The self-inverse sign map leaves observations untouched.
    """
    n = len(eps)
    if n != len(heads) or not n or model.training:
        raise ValueError("Expected one head per episode and a frozen model")
    frame = None
    if lateral_sign is not None:
        sign = np.asarray(lateral_sign)
        if sign.shape != (n,) or not np.isin(sign, (-1, 1)).all():
            raise ValueError("Expected one lateral sign per rollout")
        frame = np.column_stack((np.ones(n), sign)).astype(np.float32)
    batch = ActionBatch(heads)
    envs = [p1.PushCubeV4Env(p1.make_p1_env_config()) for _ in eps]
    for env, ep in zip(envs, eps, strict=True):
        x = env.reset(goal_xy=ep.goal_xy, qpos=ep.init_qpos, qvel=ep.init_qvel, env_params=ep.env_params)
        p1._stationary_reading(x, ep.obs_seq[-1])
    obs = np.stack([ep.obs_seq for ep in eps])
    actions = np.stack([ep.hist_actions for ep in eps])
    if frame is not None:
        actions *= frame[:, None]
    state = model.reset_online_state(n)
    prev = np.zeros((n, 2), np.float32)
    for t in range(p1.STAGE_STEPS):
        _, _, state, _ = model.step_online_rings(obs[:, t], prev, state)
        prev = actions[:, t]
    current = obs[:, -1].copy()
    goal = model.encode(torch.tensor(np.stack([ep.goal_obs for ep in eps])))[1]
    mpc = p1.CandidateMPCController(model)
    wins, walls = np.zeros((2, n), bool)
    steps = np.zeros(n, int)
    hashes = [sha256() for _ in eps]
    for _ in range(p1.MAX_NAV_STEPS):
        _, z, state, _ = model.step_online_rings(current, prev, state)
        nominal, _ = mpc.evaluate_candidates(z, state.m_t, goal, torch.from_numpy(prev),
                                              ring_readouts=state.ring_readouts)
        prev = batch.step(nominal.numpy(), current)
        sent = prev if frame is None else prev * frame
        for i in np.flatnonzero(~(wins | walls)):
            current[i], wins[i], walls[i] = f.advance(envs[i], sent[i])
            steps[i] += 1
            hashes[i].update(sent[i].tobytes())
        if (wins | walls).all():
            break
    return dict(success=wins, collision=walls, utility=utility(wins, walls, current),
                steps=steps, commands=np.array([h.hexdigest() for h in hashes]))


def outcomes(eps: list, result: dict) -> dict:
    """Key outcomes by observed start & goal. Fail closed on duplicate keys."""
    rows = {f.start_id(ep): (ok, wall) for ep, ok, wall in
            zip(eps, result["success"], result["collision"], strict=True)}
    if len(rows) != len(eps):
        raise ValueError("Duplicate geometry in a scored panel")
    return rows


def routed(model: p1.BidirectionalMQRJEPAWorldModel, library: Library, eps: list,
           *, mode: str = "ring", mask: int | None = None) -> tuple[dict, np.ndarray]:
    # No score, task name, true actuator state or stage number enters route().
    index = library.route(keys(model, eps, mode))
    heads = [BASE if i == mask else library.heads[i] for i in index]
    return execute(model, eps, heads), index


def fit(model: p1.BidirectionalMQRJEPAWorldModel, support: list, seed: int) -> tuple[dict, list]:
    if len(support) != BATCH * ROUNDS:
        raise ValueError("Unexpected support budget")
    learners = {k: Search(k, seed) for k in MODES}
    trace, fitted = [], {}
    for start in range(0, len(support), BATCH):
        eps = support[start:start+BATCH]
        proposals = [h for learner in learners.values() for h in learner.propose(BATCH)]
        result = execute(model, eps * len(MODES), proposals)
        feedback = {}
        for i, (name, learner) in enumerate(learners.items()):
            section = slice(i*BATCH, (i+1)*BATCH)
            fitted[name] = learner.update(result["utility"][section])
            feedback[name] = [int(result[k][section].sum()) for k in ("success", "collision", "steps")]
        trace.append(feedback)
    return fitted, trace


def paired(reference: dict, result: dict) -> dict:
    ok, base = result["success"], reference["success"]
    return dict(success=int(ok.sum()), collisions=int(result["collision"].sum()),
                saved=int((ok & ~base).sum()), lost=int((base & ~ok).sum()),
                changed=int((result["commands"] != reference["commands"]).sum()),
                steps=int(result["steps"].sum()),
                digest=sha256(result["commands"].tobytes() + ok.tobytes()
                              + result["collision"].tobytes()).hexdigest())


def run(seed: int, cache: Path) -> dict:
    model, source = f.source(seed, cache)
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    seen = set()

    def panel(setting: str, split: str, n: int, offset: int) -> list:
        eps = [f.episode(env, seed, setting, offset+i, split=split) for i in range(n)]
        ids = {f.start_id(e) for e in eps}
        if len(ids) != n or ids & seen:
            raise ValueError("Geometry reused between stages")
        seen.update(ids)
        return eps

    reference = panel("nominal", "support", 12, 0)
    old = panel("nominal", "anchor", ANCHOR, 0)
    center = tuple(keys(model, reference, "ring").mean(0).tolist())
    initial = Library((center,), (BASE,))
    bank = SkillBank(initial.pack())
    alternatives = dict.fromkeys(MODES, initial)
    accepted = [reference]
    log = []
    order = np.random.default_rng(seed).permutation(p1.TARGET_REGIMES).tolist()
    for j, setting in enumerate(order, 1):
        support = panel(setting, "support", BATCH*ROUNDS, j*100)
        validation = panel(setting, "validation", VALID, j*100)
        heads, trace = fit(model, support, seed*10+j)
        key = keys(model, support, "ring").mean(0)
        prior = Library.unpack(bank.active.payload)
        menu = {"keep": ("keep", prior.pack())}
        for name, op in zip(MODES, OPS, strict=True):
            alternatives[name] = alternatives[name].extend(key, heads[name])
            menu[name] = (op, prior.extend(key, heads[name]).pack())
        bank.stage(menu, support_ids=map(f.start_id, reference + support),
                   target_ids=map(f.start_id, validation), old_ids=map(f.start_id, old))
        trials = []
        for name, (op, payload) in menu.items():
            lib = Library.unpack(payload)
            target = outcomes(validation, routed(model, lib, validation)[0])
            anchor = outcomes(old, routed(model, lib, old)[0])
            trials.append(Trial(name, op, target, anchor, payload))
        decision = bank.commit(trials, min_gain=2)
        if decision.operation != "keep":
            accepted.append(support)
        log.append(dict(setting=setting, rounds=trace, decision=asdict(decision),
                        version=bank.active.version, digest=sha256(bank.active.payload).hexdigest()))
        if j < len(order):
            old += panel(setting, "anchor", ANCHOR, j*100)
        print(seed, setting, decision.winner, decision.counts, flush=True)

    live = Library.unpack(bank.active.payload)
    mean_keys = tuple(tuple(keys(model, x, "mean").mean(0).tolist()) for x in accepted)
    avg = Library(mean_keys, live.heads)
    start = bank.active.payload
    evaluation = {}
    for k, setting in enumerate(p1.ALL_REGIMES):
        eps = panel(setting, "test", TEST, k*100)
        base = execute(model, eps, [BASE]*TEST)
        rows = {"base": paired(base, base)}
        result, idx = routed(model, live, eps)
        rows["selected"] = paired(base, result)
        rows["mean_key"] = paired(base, routed(model, avg, eps, mode="mean")[0])
        for name, lib in alternatives.items():
            rows[name] = paired(base, routed(model, lib, eps)[0])
        for i in range(1, len(live.heads)):
            rows[f"mask_{i}"] = paired(base, routed(model, live, eps, mask=i)[0])
        evaluation[setting] = dict(routes=np.bincount(idx, minlength=len(live.heads)).tolist(),
                                   methods=rows)
        print(seed, setting, {k: v['success'] for k, v in rows.items()}, flush=True)
    if start != bank.active.payload:
        raise RuntimeError("Evaluation mutated a skill")
    return dict(seed=seed, source=source, adaptation=log, settings=evaluation,
                support_per_method=BATCH*ROUNDS, validation=VALID, anchors_per_setting=ANCHOR,
                test_per_setting=TEST, distinct_starts=len(seen), policy_bytes=len(start),
                policy=json.loads(start))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".external/jepa-study/cache/p1"))
    parser.add_argument("--seed", type=int, choices=p1.DEV_SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    f.emit(run(args.seed, args.cache), args.out, args.verify)


if __name__ == "__main__":
    main()
