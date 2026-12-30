"""Measure batch-one CPU time using the same states, decisions and frozen actors.

Each recorded value is a control call with its required feedback processing.
The terminal receive of the stream is charged to its last command.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product, permutations
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_delay_runtime as run
from analysis.mqr_jepa_intact_audit import check, read
from mqr.jepa.delay_observer import evidence
from mqr.jepa.neural_push import mirror

exp = run.original
NAMES = ("audit", "no_loss", "stream")
ORDER = tuple(permutations(NAMES))
RAW = run.OUT/"latency_raw.json"
SUMMARY = run.OUT/"latency_summary.json"


class NoDiagnostics(exp.policy.Executor):
    """Same predictions and feedback, skip the otherwise unused diagnostic loss."""

    @torch.no_grad()
    def observe(self, state: torch.Tensor) -> None:
        if self.pending is None or not torch.isfinite(state).all():
            raise ValueError("A response must follow exactly one committed command")
        _, predicted, velocity = self.pending
        self.score += evidence(velocity, mirror(state, self.side)[:, 2:4])
        self.previous = predicted[torch.arange(len(state)), self.estimate()]
        self.pending = None
        self.steps += 1


@torch.inference_mode()
def measure(inputs: list, model, ref, arm: str, side: torch.Tensor, name: str) -> tuple:
    if name == "stream":
        actor = run.runtime.DelayAwarePolicy(model, ref, side, rollout=arm.removeprefix("blind_"))
    else:
        actor = (NoDiagnostics if name == "no_loss" else exp.policy.Executor)(model, ref, side, arm)
    times, moves = [], []
    for index in range(len(inputs)-1):
        x, y = inputs[index:index+2]
        begin = perf_counter_ns()
        if name == "stream":
            u = actor.step(x)
            if index+2 == len(inputs):
                actor.observe(y)
        else:
            u, _ = actor.issue(x)
            actor.observe(y)
        elapsed = perf_counter_ns()-begin
        times.append(elapsed)
        moves.append(u)
    return torch.cat(moves, dim=0), times


def capture() -> dict:
    if RAW.exists():
        raise FileExistsError("Measurements are not deterministic. Preserve the original timing samples.")
    selected = np.random.default_rng(818923)
    records = []
    for seed in exp.SEEDS:
        arrays, _ = run.low.starts.load(seed)
        net = exp.first.live.options.frozen(seed, "jepa")
        ref = exp.policy.Reference.fit(net, run.low.source_data(arrays))
        for block, lag, arm in product(exp.BLOCKS, exp.LAGS, run.MODES):
            sides, _ = exp.first.committed(seed, block, net)
            meta = read(exp.OUT/f"cell-{seed}-{block}-{lag}.json")
            with np.load(exp.CACHE/f"{seed}-{block}-{lag}-{arm}.npz", allow_pickle=False) as f:
                data = dict(f)
            check({k: exp.digest(v) for k, v in data.items()} == meta["arms"][arm]["sha256"]
                  and meta["signs"] == exp.digest(sides) and meta["model"] == net.fingerprint(),
                  "Changed input")
            row = int(selected.integers(len(sides)))
            n = int(data["duration"][row])
            side = torch.from_numpy(sides[row:row+1])
            states = [torch.from_numpy(data["states"][row:row+1, t]) for t in range(n+1)]
            moves = []
            for name in NAMES:
                result, _ = measure(states, net, ref, arm, side, name)
                moves.append(result)
            check(all(torch.equal(moves[0], a) for a in moves[1:]), "Non-equivalent policy")
            samples = {name: [] for name in NAMES}
            for order in ORDER:
                for name in order:
                    result, cost = measure(states, net, ref, arm, side, name)
                    check(torch.equal(result, moves[0]), "Nondeterministic evaluation")
                    samples[name].append(cost)
            delta = np.abs(moves[0].numpy()-data["actions"][row, :n])
            records.append(dict(seed=seed, panel=block, delay=lag, arm=arm, n=n, index=row, times_ns=samples,
                                max_vs_batch64=float(delta.max()), commands=exp.digest(moves[0].numpy())))
        print("MEASURED", seed, flush=True)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(records=records, cpu=cpu, affinity=sorted(os.sched_getaffinity(0)),
                torch=str(torch.__version__), threads=torch.get_num_threads(), order=[list(p) for p in ORDER],
                parent=sha256((run.OUT/"summary.json").read_bytes()).hexdigest(),
                source=sha256(Path(__file__).read_bytes()).hexdigest())


def aggregate(raw: dict) -> dict:
    check(raw["threads"] == 1 and raw["order"] == [list(s) for s in ORDER]
          and raw["parent"] == sha256((run.OUT/"summary.json").read_bytes()).hexdigest()
          and raw["source"] == sha256(Path(__file__).read_bytes()).hexdigest(), "Unexpected setup")
    records = raw["records"]
    group = [tuple(row[k] for k in ("seed", "panel", "delay", "arm")) for row in records]
    check(group == list(product(exp.SEEDS, exp.BLOCKS, exp.LAGS, run.MODES)), "Missing runs")
    for r in records:
        check(0 < r["n"] <= exp.T and set(r["times_ns"]) == set(NAMES)
              and all(np.shape(v) == (len(ORDER), r["n"]) and np.min(v) > 0 for v in r["times_ns"].values()),
              "Missing time samples")
    tables = {}
    for arm in run.MODES:
        for label, lags in (("all", exp.LAGS), ("nonzero", range(1, 6)), ("no_delay", [0])):
            rows = [r for r in records if r["arm"] == arm and r["delay"] in lags]
            methods = {}
            for name in NAMES:
                us = np.concatenate([np.array(r["times_ns"][name]).ravel() for r in rows])/1000.
                methods[name] = dict(mean_us=float(us.mean()), median_us=float(np.median(us)),
                                     p95_us=float(np.quantile(us, .95)), steps=len(us))
            tables[f"{arm}_{label}"] = dict(latency=methods, n=len(rows),
                    max_command_change_vs_batch64=max(r["max_vs_batch64"] for r in rows))
    return dict(scope="batch_one_cpu_policy_only_with_shared_machine_load", tables=tables,
                sha256=sha256(RAW.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if not args.verify:
        run.low.write(RAW, capture(), False)
    data = aggregate(read(RAW))
    run.low.write(SUMMARY, data, args.verify)
    for arm, row in data["tables"].items():
        print(arm, row)
