"""Apply delayed, history-conditioned forecasts to the frozen local push actor."""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_delay_start as baseline
from mqr.jepa import contact_memory as memory

low = baseline.first.low
OUT = low.OUT/"contact_memory"
CACHE = low.CACHE/"contact_memory"
DIGEST = baseline.digest
B, T = low.BATCH, low.STEPS
SEEDS, PANELS = baseline.SEEDS, tuple(baseline.BLOCKS)
LAGS = (0, 2, 4, 5)
SCHEDULES = ("blind", "warm")


def sources(seed: int) -> dict:
    refs = (Path(__file__), Path(memory.__file__), ROOT/"analysis/mqr_jepa_contact_memory_protocol.md")
    return {**baseline.sources(seed), **{str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in refs}}


def prepare(seed: int, verify: bool) -> None:
    arrays, meta = low.starts.load(seed)
    model = baseline.first.live.options.frozen(seed, "jepa")
    fingerprint = model.fingerprint()
    src = low.source_data(arrays)
    ref = memory.Reference.fit(model, src)
    device = "cuda:0"
    gpu_ref = memory.Reference(*(v.to(device) for v in vars(ref).values()))
    prior = memory.fit(model.to(device), gpu_ref, {k: v.to(device) for k, v in src.items()})
    check(model.cpu().fingerprint() == fingerprint, "Source weights changed")
    lengths = np.diff(arrays["source.offsets"])
    expected = [int(np.sum(np.maximum(lengths-k, 0))) for k in range(5)]
    priors = {}
    for name, state in prior.items():
        p = state.cpu()
        check(p.counts.view(2, 5).sum(0).tolist() == expected, "Cross-episode interval")
        priors[name] = {k: v.tolist() for k, v in vars(p).items() if k != "mode"}
    check(priors["frozen"] == priors["ring"], "Unequal online and frozen priors")
    it = dict(seed=seed, sources=sources(seed), model=fingerprint, starts=meta["sha256"], priors=priors,
              terms=expected, ref={k: DIGEST(v.numpy()) for k, v in vars(ref).items()},
              device=os.environ["CUDA_VISIBLE_DEVICES"])
    low.write(OUT/f"source-{seed}.json", it, verify)
    print("FITTED", seed, len(priors), expected, flush=True)


def retrieve(seed: int, model, ref, meta: dict) -> dict:
    earlier = read(OUT/f"source-{seed}.json")
    check(earlier["sources"] == sources(seed) and earlier["model"] == model.fingerprint()
          and earlier["starts"] == meta["sha256"] and earlier["seed"] == seed and
          earlier["ref"] == {k: DIGEST(v.numpy()) for k, v in vars(ref).items()}, "New source model")
    return {k: memory.Prior(k, torch.tensor(p["scale"]), torch.tensor(p["gram"], dtype=torch.float64),
                            torch.tensor(p["rhs"], dtype=torch.float64), torch.tensor(p["counts"]))
            for k, p in earlier["priors"].items()}


@torch.inference_mode()
def trial(envs: list, physical: dict, fields: list[str], signs: np.ndarray, model,
          ref: memory.Reference, prior: memory.Prior, schedule: str, lag: int) -> tuple[dict, dict]:
    """Simulate an independent closed loop, including active per-row target counts."""
    n = len(signs)
    state = np.zeros((n, T+1, 23), np.float32)
    issued = np.zeros((n, T, 2), np.float32)
    applied = np.zeros_like(issued)
    duration = np.zeros(n, np.int16)
    hit, wall, contact = [np.zeros(n, bool) for _ in range(3)]
    forecast_error = np.zeros((n, T), np.float32)
    counts = np.zeros((n, T), np.int8)
    estimate = np.full((n, T), -1, np.int8)
    costs = dict(calls=0, encodes=0, linear_rows=0, rows=0, steps=0)
    peak = 0
    for start in range(0, n, B):
        rows = np.arange(start, min(start+B, n))
        body = np.zeros((B, 23), np.float32)
        side = torch.ones(B)
        side[:len(rows)] = torch.from_numpy(signs[rows])
        for j, i in enumerate(rows):
            body[j] = low.init(envs[j], physical, i, fields)
            state[i, 0] = body[j]
        visible = physical["obs_goal_xy"][rows]
        low.policy.assert_neutral(body[:len(rows)], visible)
        extra = {"known": lag} if schedule == "warm" else {}
        policy = memory.ContactExecutor(model, ref, side, prior, **extra)
        active = np.arange(len(rows))
        for t in range(T):
            ix = rows[active]
            cmd, chosen = policy.issue(torch.from_numpy(body))
            check(torch.isfinite(cmd).all() and cmd.norm(dim=1).max() < 1.00001, "Invalid command")
            issued[ix, t] = cmd.numpy()[active]
            estimate[ix, t] = chosen.numpy()[active]
            applied[ix, t] = baseline.delayed_action(issued, ix, t, lag)
            for i, j in zip(ix, active, strict=True):
                out, info = envs[j].step_physics(applied[i, t])
                body[j] = out[:23]
                wall[i] = info["contact_violation"]
                contact[i] |= info["pusher_cube_contact"]
                hit[i] = info["reached"] and not wall[i]
            duration[ix] = t+1
            state[ix, t+1] = body[active]
            low.policy.assert_neutral(body[:len(rows)], visible)
            policy.observe(torch.from_numpy(body))
            forecast_error[ix, t] = policy.latest_sse.numpy()[active]
            counts[ix, t] = policy.latest_count.numpy()[active]
            active = active[~(wall[ix] | hit[ix])]
            if not len(active):
                break
        for name in costs:
            costs[name] += getattr(policy, name)
        peak = max(peak, policy.peak_pending)
    costs.update(prior_bytes=prior.bytes, stats_bytes=policy.stats.state_bytes,
                 history_bytes=policy.residuals[0].numel()*policy.residuals.element_size(),
                 peak_pending_bytes=peak)
    return dict(success=hit, wall=wall, contact=contact, duration=duration, states=state,
                actions=issued, applied=applied, estimate=estimate, matured=counts, sse=forecast_error), costs


def run(seed: int, verify: bool) -> None:
    before = sources(seed)
    arrays, meta = low.starts.load(seed)
    net = baseline.first.live.options.frozen(seed, "jepa")
    ref = memory.Reference.fit(net, low.source_data(arrays))
    priors = retrieve(seed, net, ref, meta)
    weights = net.fingerprint()
    envs = [low.starts.environment() for _ in range(B)]
    for panel in PANELS:
        side, item = baseline.first.committed(seed, panel, net)
        physical = low.subset(arrays, item["block"])
        for lag in LAGS:
            original = read(baseline.OUT/f"cell-{seed}-{panel}-{lag}.json")
            check(original["sources"] == baseline.sources(seed) and original["signs"] == DIGEST(side)
                  and original["starts"] == meta["sha256"] and original["model"] == weights, "Wrong controls")
            for schedule in SCHEDULES:
                tag = f"{seed}-{panel}-{lag}-{schedule}"
                arms = {}
                for mode in memory.MODES:
                    if mode in ("body", "jepa"):
                        key = schedule+"_"+mode
                        data, cost = baseline.trial(envs, physical, meta["fields"], side, net, ref, lag, key)
                        check(original["arms"][key] == dict(cost=cost, sha256={k: DIGEST(v) for k, v in data.items()}),
                              "Different baseline")
                    else:
                        data, cost = trial(envs, physical, meta["fields"], side, net, ref, priors[mode], schedule, lag)
                        if schedule == "warm" and lag == 0:
                            for field in ("actions", "applied", "states", "wall", "duration", "success"):
                                check(DIGEST(data[field]) == original["arms"]["direct"]["sha256"][field],
                                      "Zero delay changed actor")
                        baseline.first.save(CACHE/f"{tag}-{mode}.npz", data, verify)
                    arms[mode] = dict(cost=cost, sha256={k: DIGEST(v) for k, v in data.items()})
                check(before == sources(seed) and net.fingerprint() == weights, "Unfrozen base")
                receipt = dict(scope="development_six_seeds_neural_control", seed=seed, label=panel,
                               lag=lag, schedule=schedule, sources=before, weights=weights,
                               priors=sha256((OUT/f"source-{seed}.json").read_bytes()).hexdigest(),
                               starts=meta["sha256"], sides=DIGEST(side), arms=arms)
                low.write(OUT/f"cell-{tag}.json", receipt, verify)
                print("VERIFIED" if verify else "SAVED", tag, len(arms), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run"))
    p.add_argument("--seeds", nargs="+", type=int, required=True, choices=SEEDS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command == "prepare":
        low.bind()
    for seed in args.seeds:
        (prepare if args.command == "prepare" else run)(seed, args.verify)
