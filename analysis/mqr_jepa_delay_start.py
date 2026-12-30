"""Reconstruct neural actions from the measured bodies and already submitted commands.

No calls to Executor, DelayObserver, policy, issue, observe or their queue
implementations. Include fixed-width padded slots in the audit of call counts.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_neural_delay import active, compare, metrics, tally, validate_arrays
from experiments import mqr_jepa_delay_start as exp
from mqr.jepa.neural_push import MIRRORED

B, T = exp.B, exp.T
ARMS = exp.policy.ARMS
CONTRASTS = (("warm_jepa", "full_jepa"), ("blind_jepa", "warm_jepa"),
             ("blind_jepa", "direct"), ("warm_jepa", "direct")) + tuple(
    (p+"_jepa", p+"_"+name) for p in ("warm", "blind")
    for name in ("ridge", "sham", "fifo", "zero", "last", "reverse", "mean", "drift", "body"))


def command_queue(commands: torch.Tensor, lag: torch.Tensor, t: int, kind: str) -> torch.Tensor:
    """Index historical commands in their original forward-time sequence."""
    slots = torch.arange(5)[None]
    select = slots < lag[:, None]
    time = t - lag[:, None] + slots
    if kind == "reverse":
        time = (t-1-slots).expand(len(lag), -1)
    if kind == "last":
        time = torch.full_like(time, t-1)
    result = commands[torch.arange(len(lag))[:, None], time.clamp(0, commands.shape[1]-1)]
    result = torch.where((select & (time >= 0))[:, :, None], result, 0.)
    if kind == "zero":
        return torch.zeros_like(result)
    if kind == "mean":
        ave = result.sum(1)/lag[:, None].clamp_min(1)
        return torch.where(select[:, :, None], ave[:, None], 0.)
    return result


def score_next(forecasts: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Rescore a bank of velocity predictions, independent of controller state."""
    err = (forecasts-target[:, None]).square().sum(-1)
    spread = (forecasts-forecasts.mean(1, keepdim=True)).square().sum(-1).mean(1, keepdim=True)
    dist = (err-err.amin(1, keepdim=True))/spread.clamp_min(1.e-8)
    return torch.where(spread > 1.e-8, torch.minimum(dist, torch.ones_like(dist)), 0.)


@torch.inference_mode()
def actor(data: dict, arm: str, signs: np.ndarray, model, ref, delay: int) -> dict:
    """Independently generate actions before reading each real next state."""
    mode, _, kind = arm.partition("_")
    calls = rows = encodes = linear_rows = steps = 0
    error_max = 0.
    n = data["duration"]

    def constrain(value: torch.Tensor) -> torch.Tensor:
        return value / torch.maximum(value.norm(dim=1, keepdim=True), torch.ones_like(value[:, :1]))

    def forecast(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        nonlocal calls, rows
        calls += 1
        rows += x.numel()//32
        return x + model.forward_model(torch.cat([x, u], -1).reshape(-1, 34)).reshape_as(x)

    def encode(x: torch.Tensor) -> torch.Tensor:
        nonlocal encodes
        encodes += 1
        return model.encoder(((x-model.mean)/model.scale).clamp(-6., 6.))

    def affine(x: torch.Tensor, u: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        nonlocal linear_rows
        linear_rows += x.numel()//x.shape[-1]
        return x + torch.cat([x, u], -1) @ matrix[:-1] + matrix[-1]

    for start in range(0, len(n), B):
        ix = np.arange(start, min(len(n), start+B))
        width = len(ix)
        side = torch.ones(B)
        side[:width] = torch.from_numpy(signs[ix])
        queue = torch.zeros(B, T, 2)
        cost = torch.zeros(B, 6)
        idx = torch.arange(B)
        lasts = prior = None
        raw = torch.zeros(B, 23)
        raw[:width] = torch.from_numpy(data["states"][ix, 0])
        raw[:, MIRRORED] *= side[:, None]
        for t in range(int(n[ix].max())):
            steps += 1
            use = np.flatnonzero(n[ix] > t)
            live = ix[use]
            if mode == "blind":
                lag = cost.argmin(1)
            else:
                length = {"warm": min(t, delay), "full": delay, "direct": 0}[mode]
                lag = torch.full((B,), length)
            check(np.array_equal(lag[use].numpy(), data["estimate"][live, t]), "Wrong lag")
            z = encode(raw)
            value = z
            if int(lag.max()) > 0:
                u = command_queue(queue, lag, t, kind)
                if kind == "drift":
                    value = z if lasts is None else z + lag[:, None]*(z-lasts)
                else:
                    value = raw if kind == "body" else z
                    for j in range(int(lag.max())):
                        if kind in ("ridge", "body"):
                            y = affine(value, u[:, j], ref.body if kind == "body" else ref.latent)
                        else:
                            y = forecast(value, u[:, j])
                        value = torch.where(lag[:, None] <= j, value, y)
                    if kind == "sham":
                        value = z
                    if kind == "body":
                        value = encode(value)
            a = constrain(model.propose(value))
            d = model.forward_model(torch.cat([value, a], 1))
            calls += 1
            rows += B
            e = torch.zeros_like(z)
            if prior is not None:
                e[lag == 0] = (value-prior)[lag == 0]
            local = constrain(a+model.correct(torch.cat([value, d, e], dim=1)))
            out = torch.stack([local[:, 0], local[:, 1]*side], dim=1)
            check(out[use].numpy().tobytes() == data["actions"][live, t].tobytes(), "Issued command mismatch")
            queue[:, t] = local
            zero = forecast(value, local)
            if mode == "direct":
                predicted = zero[:, None]
            else:
                choices = torch.zeros(B, 6, 2)
                for j in range(min(6, t+1)):
                    choices[:, j] = queue[:, t-j]
                predicted = forecast(z[:, None].expand(-1, 6, -1), choices)
                predicted[lag == 0, 0] = zero[lag == 0]
                if mode == "blind":
                    speed = affine(raw[:, None, 2:4].expand(-1, 6, -1), choices, ref.velocity)
            # Access to the actual next response begins here.
            nxt = torch.from_numpy(data["states"][live, t+1])
            nxt[:, MIRRORED] *= side[use, None]
            raw[use] = nxt
            truth = encode(raw)
            err = (truth-predicted[idx, lag]).square().mean(1)
            diff = np.abs(err[use].numpy()-data["error"][live, t])
            check(not np.any(diff), "Invalid pre-feedback error")
            error_max = max(error_max, float(diff.max()))
            if mode == "blind":
                cost += score_next(speed, raw[:, 2:4])
                prior = predicted[idx, cost.argmin(1)]
            else:
                prior = predicted[idx, lag]
            lasts = z
    return dict(calls=calls, rows=rows, encodes=encodes, linear_rows=linear_rows, steps=steps,
                max_error=error_max)


def applied_change(a: dict, b: dict) -> None:
    common = active(np.minimum(a["duration"], b["duration"]))
    different = np.any((a["applied"] != b["applied"]).any(-1) & common, axis=1)
    outcomes = (a["success"] != b["success"]) | (a["wall"] != b["wall"]) | (a["duration"] != b["duration"])
    check(not (outcomes & ~different).any(), "Different outcomes despite identical applied commands")


def schedules(d: dict, lag: int) -> dict:
    mask = active(d["duration"])
    warm = np.minimum(lag, np.arange(T))[None]
    mismatch = mask & (d["estimate"] != warm)
    return {"schedule_matches": int((~mismatch.any(1)).sum()), "schedule_errors": int(mismatch.sum())}


def record(seed: int, verify: bool) -> dict:
    inputs = exp.sources(seed)
    arrays, meta = exp.first.low.starts.load(seed)
    model = exp.first.live.options.frozen(seed, "jepa")
    ref = exp.policy.Reference.fit(model, exp.first.low.source_data(arrays))
    checks = {}
    for panel in exp.BLOCKS:
        signs, block = exp.first.committed(seed, panel, model)
        anchor = None
        for lag in exp.LAGS:
            receipt = exp.OUT/f"cell-{seed}-{panel}-{lag}.json"
            fact = read(receipt)
            check(fact["seed"] == seed and fact["panel"] == panel and fact["lag"] == lag
                  and fact["signs"] == exp.digest(signs) and fact["starts"] == meta["sha256"]
                  and fact["model"] == model.fingerprint() and fact["sources"] == inputs
                  and fact["ref"] == {k: exp.digest(v.numpy()) for k, v in vars(ref).items()}
                  and set(fact["arms"]) == set(ARMS), "Stale arms")
            costs, results, raw = {}, {}, {}
            for mode in ARMS:
                details = fact["arms"][mode]
                with np.load(exp.CACHE/f"{seed}-{panel}-{lag}-{mode}.npz", allow_pickle=False) as f:
                    d = dict(f)
                check(details["sha256"] == {k: exp.digest(v) for k, v in d.items()}, "Wrong recorded actions")
                validate_arrays(d, lag)
                if anchor is None:
                    anchor = d
                    exp.first.compare_live(seed, panel, d, block)
                check(np.array_equal(d["states"][:, 0], anchor["states"][:, 0]), "Unequal initial body")
                if mode != "full_jepa" or not lag:
                    check(np.array_equal(d["actions"][:, 0], anchor["actions"][:, 0]), "Startup differs")
                if mode.endswith("_fifo"):
                    check(fact["arms"][mode.removesuffix("fifo")+"jepa"] == details, "FIFO and ring diverged")
                if mode in exp.REPEAT and lag in exp.first.LAGS:
                    old = read(exp.first.OUT/f"cell-{seed}-{panel}-{lag}.json")
                    check(details["sha256"] == old["results"][exp.REPEAT[mode]]["sha256"], "Stale reference")
                cost = actor(d, mode, signs, model, ref, lag)
                err = cost.pop("max_error")
                check(cost == details["cost"] and err == 0., "Changed model cost or prediction")
                costs[mode] = cost
                results[mode] = dict(metrics(d, lag), **schedules(d, lag), max_error=err)
                raw[mode] = d
            contrasts = {}
            for a, b in CONTRASTS:
                applied_change(raw[a], raw[b])
                contrasts[a+"-"+b] = compare(raw[a], raw[b])
            same = ~(active(raw["blind_jepa"]["duration"]) &
                     (raw["blind_jepa"]["estimate"] != np.minimum(lag, np.arange(T))[None])).any(1)
            for k in ("actions", "applied", "states", "duration", "wall", "success"):
                check(np.array_equal(raw["blind_jepa"][k][same], raw["warm_jepa"][k][same]),
                      "Schedule-equivalent observations diverged")
            checks[f"{panel}_{lag}"] = dict(receipt=sha256(receipt.read_bytes()).hexdigest(),
                                             arms=results, effects=contrasts, cost=costs)
            print("RECONSTRUCT", seed, panel, lag, len(results), flush=True)
    row = dict(seed=seed, sources=inputs, auditor=sha256(Path(__file__).read_bytes()).hexdigest(), cells=checks)
    exp.first.low.write(exp.OUT/f"audit-{seed}.json", row, verify)
    return row


def paired(groups: list[list[dict]], label: str) -> dict:
    rows = [v["effects"][label] for group in groups for v in group]
    nets = np.asarray([sum(v["effects"][label]["net"] for v in group) for group in groups])
    counts = tally(rows)
    n = sum(v["arms"]["direct"]["n"] for group in groups for v in group)
    flips = np.asarray(list(product((-1, 1), repeat=len(nets))))
    p = float((np.abs(flips @ nets) >= abs(nets.sum())).mean())
    check(counts["net"] == nets.sum() == counts["rescued"]-counts["harmed"], "Incorrect rescue tally")
    return dict(counts, per_seed=nets.tolist(), p_two=p, n=n, delta=float(nets.sum()/n))


def aggregate() -> dict:
    rows, hashes, tables = [], {}, {}
    for seed in exp.SEEDS:
        cache = exp.OUT/f"audit-{seed}.json"
        record = read(cache)
        check(record["seed"] == seed and record["sources"] == exp.sources(seed)
              and record["auditor"] == sha256(Path(__file__).read_bytes()).hexdigest(),
              "Stale independent audit")
        for panel, lag in product(exp.BLOCKS, exp.LAGS):
            path = exp.OUT/f"cell-{seed}-{panel}-{lag}.json"
            check(record["cells"][f"{panel}_{lag}"]["receipt"] == sha256(path.read_bytes()).hexdigest(),
                  "Receipt changed")
        hashes[str(seed)] = sha256(cache.read_bytes()).hexdigest()
        rows.append(record["cells"])
    for scope, panels in [("T1", ["T1"]), ("L96", ["L96"]), ("pooled", list(exp.BLOCKS))]:
        for suffix, delays in [*((str(v), [v]) for v in sorted(exp.LAGS)), ("new", [2, 4])]:
            groups = [[r[f"{p}_{lag}"] for p, lag in product(panels, delays)] for r in rows]
            flat = [v for group in groups for v in group]
            arms = {m: tally([v["arms"][m] for v in flat]) for m in ARMS}
            cost = {m: tally([v["cost"][m] for v in flat]) for m in ARMS}
            effects = {a+"-"+b: paired(groups, a+"-"+b) for a, b in CONTRASTS}
            tables[scope+"_"+suffix] = dict(arms=arms, cost=cost, effects=effects)
    family = [tables["pooled_new"]["effects"][a+"_jepa-"+a+"_"+b]
              for a, b in product(("warm", "blind"), ("sham", "ridge"))]
    family.append(tables["pooled_5"]["effects"]["warm_jepa-full_jepa"])
    high = 0.
    for i, r in enumerate(sorted(family, key=lambda x: x["p_two"])):
        high = min(1., max(high, r["p_two"]*(len(family)-i)))
        r["p_holm"] = high
    return dict(scope="state_development_same_six_networks_and_existing_signs", files=hashes,
                seeds=list(exp.SEEDS), panels=tables,
                comparisons="pooled L5 warm vs full, pooled L2/4 warm or blind vs sham and latent ridge")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_mutually_exclusive_group(required=True)
    p.add_argument("--seeds", type=int, nargs="+", choices=exp.SEEDS)
    p.add_argument("--summary", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.seeds:
        for s in args.seeds:
            record(s, args.verify)
    else:
        report = aggregate()
        exp.first.low.write(exp.OUT/"summary.json", report, args.verify)
        for name, r in report["panels"].items():
            if name.startswith("pooled"):
                print(name, {k: v["success"] for k, v in r["arms"].items()})
