"""Which arrival forecasts preserve the frozen policy's eventual action?"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_delay_factual as factual
from analysis.mqr_jepa_intact_audit import check, read
from mqr.jepa.neural_push import mirror, motor

exp = factual.exp
OUT = factual.OUT / "actions"


def inputs(data: dict, signs: np.ndarray, lag: int) -> tuple:
    """Keep the active prefix and the history before, but excluding, the submitted action."""
    x = data["states"]
    rows, t = np.where(factual.active(data["duration"]) &
                       (np.arange(exp.T)[None] + lag <= data["duration"][:, None]))
    side = torch.from_numpy(signs[rows])
    current = mirror(torch.from_numpy(x[rows, t]), side)
    previous = mirror(torch.from_numpy(x[rows, np.maximum(t-1, 0)]), side)
    history = torch.zeros(len(t), 5, 2)
    for j in range(5):
        mask = t >= 5-j
        moves = torch.from_numpy(data["actions"][rows[mask], t[mask]+j-5])
        history[mask, j] = motor(moves, side[mask])
    shift = np.linalg.norm(x[:, :, 4:6]-x[:, :1, 4:6], axis=-1)
    moved = np.maximum.accumulate(shift, axis=1)[rows, t] > .001
    head = torch.as_tensor(data["estimate"][rows, t], dtype=torch.long)
    return rows, t, side, current, previous, history, head, moved


@torch.inference_mode()
def inspect(data: dict, signs: np.ndarray, net, ref, lag: int) -> dict:
    rows, t, side, x, prev, history, blind, moved = inputs(data, signs, lag)
    predicted = {}
    for mode in factual.ARRIVAL:
        if mode == "full":
            length = torch.full_like(blind, lag)
        elif mode == "warm":
            length = torch.as_tensor(np.minimum(t, lag))
        else:
            length = blind
        queue = factual.command_queue(history, length, 5, mode)
        value = factual.arrive(x, prev, queue, length, mode, net, ref)
        predicted[mode] = (value, net.policy(value, None, "jepa").action.double())
    # The labels below never enter the queue, source model or horizon selection.
    y = mirror(torch.from_numpy(data["states"][rows, t+lag]), side)
    truth = net.encode(y)
    reference = net.policy(truth, None, "jepa").action.double()
    metrics = {}
    for name, (z, a) in predicted.items():
        distances = (z-truth).double().square().mean(1)
        action = (a-reference).square().sum(1)
        cosine = torch.nn.functional.cosine_similarity(a, reference)
        metrics[name] = np.stack([distances.numpy(), action.numpy(), cosine.numpy()], 1)
    return {name: {"n": int(mask.sum()), "sums": {k: errors[mask].sum(0).tolist()
                                                   for k, errors in metrics.items()}}
            for name, mask in (("all", np.ones(len(t), bool)), ("startup", t < lag), ("moving", t >= lag),
                               ("object_moved", moved), ("object_static", ~moved))}


def record(seed: int) -> dict:
    baseline = read(factual.OUT/f"seed-{seed}.json")
    check(baseline["seed"] == seed and baseline["sources"] == factual.sources(seed), "Stale diagnostics")
    model = exp.first.live.options.frozen(seed, "jepa")
    arrays, meta = exp.first.low.starts.load(seed)
    ref = exp.policy.Reference.fit(model, exp.first.low.source_data(arrays))
    cells = {}
    for panel in exp.BLOCKS:
        signs, _ = exp.first.committed(seed, panel, model)
        for lag in exp.LAGS:
            key = f"{panel}_{lag}"
            audit = read(exp.OUT/f"audit-{seed}.json")["cells"][key]
            path = exp.OUT/f"cell-{seed}-{panel}-{lag}.json"
            check(audit["receipt"] == sha256(path.read_bytes()).hexdigest(), "Different execution metadata")
            actual = read(path)
            check(actual["starts"] == meta["sha256"] and actual["signs"] == exp.digest(signs), "New start")
            with np.load(exp.CACHE/f"{seed}-{panel}-{lag}-blind_jepa.npz", allow_pickle=False) as f:
                data = dict(f)
            check({k: exp.digest(v) for k, v in data.items()} == actual["arms"]["blind_jepa"]["sha256"],
                  "Altered history")
            cells[key] = inspect(data, signs, model, ref, lag)
            row = cells[key]["all"]
            earlier = baseline["cells"][key]["arrival"]
            check(row["n"] == sum(v["n"] for v in earlier.values()), "Mismatched windows")
            for m, (err, _, _) in row["sums"].items():
                previous = sum(v["sse"][m] for v in earlier.values())
                check(np.isclose(err, previous, rtol=1.e-10, atol=1.e-10), "Latent error changed")
    return {"source": sha256((factual.OUT/f"seed-{seed}.json").read_bytes()).hexdigest(), "cells": cells}


def aggregate(records: dict) -> dict:
    result = {}
    for label, lags in [*((str(l), [l]) for l in exp.LAGS), ("new", (2, 4))]:
        items = [r["cells"][f"{p}_{l}"] for r in records.values() for p in exp.BLOCKS for l in lags]
        result[label] = {}
        for condition in items[0]:
            count = sum(r[condition]["n"] for r in items)
            if not count:
                continue
            means = {m: np.sum([r[condition]["sums"][m] for r in items], 0)/count for m in factual.ARRIVAL}
            result[label][condition] = dict(n=count, values={k: dict(mse_latent=float(v[0]),
                    squared_action_distance=float(v[1]), action_cosine=float(v[2])) for k, v in means.items()})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    seeds = {}
    for seed in exp.SEEDS:
        seeds[str(seed)] = record(seed)
        print("ACTOR", seed, flush=True)
    results = dict(scope="frozen_actor_reference_not_expert_or_success", inputs=seeds, means=aggregate(seeds),
                   protocol=sha256((ROOT/"analysis/mqr_jepa_delay_actions_protocol.md").read_bytes()).hexdigest(),
                   source=sha256(Path(__file__).read_bytes()).hexdigest())
    exp.first.low.write(OUT/"summary.json", results, args.verify)
    print(results["means"]["new"]["all"])
