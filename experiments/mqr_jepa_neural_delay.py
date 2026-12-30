"""Delayed actuation after the committed P0 neural decisions, development only.

The simulation alone applies the physical queue. Candidates see the frozen
decision, public state and their own commands. Only reference arms receive a
delay. No additional observations are taken after time runs out.
"""
from __future__ import annotations

import argparse
from collections import deque
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_neural_live as live
from mqr.jepa import delay_observer as observer

low = live.low
OUT, CACHE = low.OUT / "delay", low.CACHE / "delay"
SEEDS = live.SEEDS
LAGS = (0, 1, 3, 5)
BLOCKS = {"T1": "T1.tests.t1_paired_eval", "L96": "T2.tests.t2_eval_L96"}
digest = low.starts.tape.array_digest


def sources(seed: int) -> dict:
    result = live.sources(seed)
    for f in (Path(__file__), Path(observer.__file__), ROOT/"analysis/mqr_jepa_delay_protocol.md",
              live.OUT/f"chosen-{seed}.json", low.OUT/f"probe-{seed}.json"):
        result[str(f.relative_to(ROOT))] = sha256(f.read_bytes()).hexdigest()
    return result


def committed(seed: int, panel: str, model) -> tuple[np.ndarray, dict]:
    """Validate the previously frozen complete set of signs before any rollout."""
    prior = read(live.OUT/f"chosen-{seed}.json")
    check(prior["sources"] == live.sources(seed) and prior["seed"] == seed
          and prior["model"] == model.fingerprint(), "History or source changed")
    block = prior["blocks"][BLOCKS[panel]]
    text = block["positive"]
    check(len(text) == block["n"] == 96 and set(text) <= {"0", "1"}
          and block["before"] == block["after"] and block["order_seed"] is not None,
          "Require a complete frozen evaluation")
    return np.asarray([1 if c == "1" else -1 for c in text], dtype=np.float32), block


def compare_live(seed: int, panel: str, baseline: dict, block: dict) -> None:
    """Read old actions only for a reproduction check after the nominal run."""
    with np.load(live.CACHE/f"chosen-{seed}.npz", allow_pickle=False) as data:
        for k in ("success", "wall", "contact", "duration", "actions"):
            x = data[BLOCKS[panel]+"."+k]
            check(digest(x) == block["sha256"][k] == digest(baseline[k]), "Changed nominal "+k)


class PhysicalQueue:
    """Simulator-only transport in world coordinates, independent of the actor."""

    def __init__(self, lag: int, batch: int):
        if lag not in LAGS or batch < 1:
            raise ValueError("Invalid actuation delay")
        self.queue = deque(np.zeros((batch, 2), dtype=np.float32) for _ in range(lag))

    def apply(self, issued: np.ndarray) -> np.ndarray:
        self.queue.append(issued.copy())
        return self.queue.popleft()


@torch.inference_mode()
def execute(envs: list, block: dict, fields: list[str], side: np.ndarray, model,
            source: observer.SourceTransition, lag: int, mode: str) -> tuple[dict, dict]:
    """Step masked, constant-width batches. Retain the full causal audit trail."""
    cfg = observer.CONTROLS[mode]
    n, steps, batch = len(side), low.STEPS, low.BATCH
    check(len(envs) == batch and n == len(block["init_qpos"]), "Incorrect panel alignment")
    actions = np.zeros((n, steps, 2), np.float32)
    applied = np.zeros_like(actions)
    estimate = np.full((n, steps), -1, np.int8)
    error = np.full((n, steps), -1., np.float32)
    states = np.zeros((n, steps+1, 23), np.float32)
    success, wall, contact = [np.zeros(n, bool) for _ in range(3)]
    duration = np.zeros(n, np.int16)
    calls, rows, forwards = 0, 0, 0
    for base in range(0, n, batch):
        ix = np.arange(base, min(n, base+batch))
        length = len(ix)
        signs = torch.ones(batch)
        signs[:length] = torch.from_numpy(side[ix])
        body = np.zeros((batch, 23), np.float32)
        visible = block["obs_goal_xy"][ix]
        for j, i in enumerate(ix):
            body[j] = low.init(envs[j], block, i, fields)
            states[i, 0] = body[j]
        low.policy.assert_neutral(body[:length], visible)
        plant = PhysicalQueue(lag, batch)
        kwargs = {"known": lag} if cfg.evidence == "known" else {}
        controller = observer.DelayObserver(model, source, signs, cfg, **kwargs)
        active = np.arange(length)
        for t in range(steps):
            u, chosen = controller.issue(torch.from_numpy(body))
            cmd = u.numpy()
            check(np.isfinite(cmd).all() and np.square(cmd).sum(1).max() < 1.00001,
                  "Unbounded command")
            forwarded = plant.apply(cmd)
            idx = ix[active]
            actions[idx, t] = cmd[active]
            applied[idx, t] = forwarded[active]
            estimate[idx, t] = chosen.numpy()[active]
            for j in active:
                i = ix[j]
                nxt, info = envs[j].step_physics(forwarded[j])
                body[j] = nxt[:23]
                contact[i] |= info["pusher_cube_contact"]
                wall[i] = info["contact_violation"]
                success[i] = info["reached"] and not wall[i]
            duration[idx] = t+1
            states[idx, t+1] = body[active]
            low.policy.assert_neutral(body[:length], visible)
            error[idx, t] = controller.observe(torch.from_numpy(body)).numpy()[active]
            active = active[~(wall[idx] | success[idx])]
            if not len(active):
                break
        calls += controller.calls
        rows += controller.rows
        forwards += controller.steps
    arrays = dict(actions=actions, applied=applied, estimate=estimate, error=error, states=states,
                  success=success, wall=wall, contact=contact, duration=duration)
    return arrays, dict(batches=forwards, predictor_calls=calls, predictor_rows=rows)


def save(path: Path, data: dict, verify: bool) -> None:
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as f:
            check(set(data) == set(f) and all(digest(f[k]) == digest(v) for k, v in data.items()),
                  "Changed execution "+path.name)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            np.savez(f, **data)


def run(seed: int, verify: bool) -> None:
    before = sources(seed)
    arrays, meta = low.starts.load(seed)
    model = live.options.frozen(seed, "jepa")
    weights = model.fingerprint()
    source = observer.SourceTransition.fit(model, low.source_data(arrays))
    envs = [low.starts.environment() for _ in range(low.BATCH)]
    for panel in BLOCKS:
        side, block = committed(seed, panel, model)
        physical = low.subset(arrays, block["block"])
        for lag in LAGS:
            result = {}
            baseline = None
            ring = None
            for mode, cfg in observer.CONTROLS.items():
                data, cost = execute(envs, physical, meta["fields"], side, model, source, lag, mode)
                if mode == "direct":
                    baseline = data
                    if lag == 0:
                        compare_live(seed, panel, data, block)
                if cfg.evidence != "known" or not lag:
                    check(np.array_equal(data["actions"][:, 0], baseline["actions"][:, 0]),
                          "First command depended on hidden latency")
                if mode == "ring":
                    ring = data
                if mode == "fifo":
                    check(all(digest(v) == digest(ring[k]) for k, v in data.items()),
                          "Circular shift must match FIFO")
                check(np.array_equal(data["states"][:, 0], baseline["states"][:, 0]), "Different physics")
                key = f"{seed}-{panel}-{lag}-{mode}"
                save(CACHE/(key+".npz"), data, verify)
                result[mode] = dict(cost=cost, sha256={k: digest(v) for k, v in data.items()},
                                    successes=int(data["success"].sum()), walls=int(data["wall"].sum()),
                                    steps=int(data["duration"].sum()))
            check(model.fingerprint() == weights and before == sources(seed), "Base or sources changed")
            descriptor = dict(scope="local_P0_neural_actuation_delay_dev", seed=seed, sources=before,
                              label=panel, stage=block["block"], delay=lag, side_sha256=digest(side),
                              source_sha256={k: digest(v.numpy()) for k, v in vars(source).items()},
                              model=weights, starts=meta["sha256"], n=len(side), results=result)
            low.write(OUT/f"cell-{seed}-{panel}-{lag}.json", descriptor, verify)
            print("VERIFIED" if verify else "SAVED", seed, panel, lag, len(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", required=True, choices=SEEDS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        run(seed, args.verify)
