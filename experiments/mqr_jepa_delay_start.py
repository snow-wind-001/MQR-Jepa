"""Evaluate the neural queue rollout with matched empty-buffer treatment.

State-based development test. The control horizon is hidden from all arms
except declared references. No neural weights, source demonstrations or
high-level decisions are changed.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_neural_delay as first
from mqr.jepa import delay_start as policy

OUT = first.low.OUT / "delay_start"
CACHE = first.low.CACHE / "delay_start"
SEEDS = first.SEEDS
BLOCKS = first.BLOCKS
LAGS = (0, 1, 3, 5, 2, 4)
REPEAT = {"direct": "direct", "full_jepa": "known", "blind_jepa": "ridge_velocity"}
B, T = first.low.BATCH, first.low.STEPS
digest = first.digest


def sources(seed: int) -> dict:
    return {**first.sources(seed), **{str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(policy.__file__), ROOT/"analysis/mqr_jepa_delay_start_protocol.md")}}


def delayed_action(commands: np.ndarray, index: np.ndarray, t: int, lag: int) -> np.ndarray:
    """Read the simulator-only buffer of already issued physical commands."""
    if type(lag) is not int or lag not in LAGS or not 0 <= t < commands.shape[1]:
        raise ValueError("Unexpected transport or step")
    if t < lag:
        return np.zeros((len(index), 2), dtype=commands.dtype)
    return commands[index, t-lag]


@torch.inference_mode()
def trial(envs: list, physical: dict, fields: list[str], signs: np.ndarray,
          model, ref: policy.Reference, lag: int, mode: str) -> tuple[dict, dict]:
    """Apply one control at each real step, keeping the 75-step deadline."""
    n = len(signs)
    issued = np.zeros((n, T, 2), np.float32)
    applied = np.zeros_like(issued)
    duration = np.zeros(n, np.int16)
    wall, contact, success = [np.zeros(n, bool) for _ in range(3)]
    obs = np.zeros((n, T+1, 23), np.float32)
    error = np.full((n, T), -1., np.float32)
    estimate = np.full((n, T), -1, np.int8)
    cost = {k: 0 for k in ("calls", "rows", "encodes", "linear_rows", "steps")}
    for start in range(0, n, B):
        rows = np.arange(start, min(n, start+B))
        body = np.zeros((B, 23), np.float32)
        side = torch.ones(B)
        side[:len(rows)] = torch.from_numpy(signs[rows])
        for j, i in enumerate(rows):
            body[j] = first.low.init(envs[j], physical, i, fields)
            obs[i, 0] = body[j]
        visible = physical["obs_goal_xy"][rows]
        first.low.policy.assert_neutral(body[:len(rows)], visible)
        extra = {"known": lag} if mode.startswith(("warm_", "full_")) else {}
        actor = policy.Executor(model, ref, side, mode, **extra)
        active = np.arange(len(rows))
        for t in range(T):
            ix = rows[active]
            cmd, guess = actor.issue(torch.from_numpy(body))
            check(torch.isfinite(cmd).all() and cmd.norm(dim=1).max() < 1.00001, "Illegal action")
            issued[ix, t] = cmd.numpy()[active]
            estimate[ix, t] = guess.numpy()[active]
            applied[ix, t] = delayed_action(issued, ix, t, lag)
            for i, j in zip(ix, active, strict=True):
                out, info = envs[j].step_physics(applied[i, t])
                body[j] = out[:23]
                contact[i] |= info["pusher_cube_contact"]
                wall[i] = info["contact_violation"]
                success[i] = info["reached"] and not wall[i]
            duration[ix] = t+1
            obs[ix, t+1] = body[active]
            first.low.policy.assert_neutral(body[:len(rows)], visible)
            error[ix, t] = actor.observe(torch.from_numpy(body)).numpy()[active]
            active = active[~(success[ix] | wall[ix])]
            if not len(active):
                break
        for key in cost:
            cost[key] += getattr(actor, key)
    return dict(success=success, wall=wall, contact=contact, duration=duration, states=obs, actions=issued,
                applied=applied, error=error, estimate=estimate), cost


def run(seed: int, verify: bool) -> None:
    before = sources(seed)
    arrays, meta = first.low.starts.load(seed)
    net = first.live.options.frozen(seed, "jepa")
    weights = net.fingerprint()
    ref = policy.Reference.fit(net, first.low.source_data(arrays))
    envs = [first.low.starts.environment() for _ in range(B)]
    for label in BLOCKS:
        side, block = first.committed(seed, label, net)
        physical = first.low.subset(arrays, block["block"])
        for lag in LAGS:
            cells = {}
            prior = None
            if lag in first.LAGS:
                prior = read(first.OUT/f"cell-{seed}-{label}-{lag}.json")
                check(prior["sources"] == first.sources(seed) and prior["model"] == weights,
                      "Reference changed")
            for mode in policy.ARMS:
                data, cost = trial(envs, physical, meta["fields"], side, net, ref, lag, mode)
                hashes = {k: digest(v) for k, v in data.items()}
                if prior is not None and mode in REPEAT:
                    check(hashes == prior["results"][REPEAT[mode]]["sha256"], "Did not reproduce "+mode)
                if mode.endswith("_fifo"):
                    other = mode.removesuffix("fifo")+"jepa"
                    check(hashes == cells[other]["sha256"] and cost == cells[other]["cost"], "FIFO differs")
                if mode.startswith("warm_") and lag == 0:
                    check(hashes == cells["direct"]["sha256"], "No-delay schedule should do nothing")
                name = f"{seed}-{label}-{lag}-{mode}.npz"
                first.save(CACHE/name, data, verify)
                cells[mode] = {"cost": cost, "sha256": hashes}
            check(sources(seed) == before and weights == net.fingerprint(), "Sources or model changed")
            receipt = dict(scope="state_simulated_queue_startup_development", seed=seed, panel=label, lag=lag,
                           starts=meta["sha256"], signs=digest(side), sources=before, model=weights,
                           ref={k: digest(v.numpy()) for k, v in vars(ref).items()}, arms=cells)
            first.low.write(OUT/f"cell-{seed}-{label}-{lag}.json", receipt, verify)
            print("VERIFIED" if verify else "SAVED", seed, label, lag, len(cells), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", required=True, choices=SEEDS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        run(seed, args.verify)
