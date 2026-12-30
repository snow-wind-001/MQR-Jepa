"""Replay one marker adapter at a time on already audited, score-free wiring inputs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_marker_control as control
from mqr.jepa import marker_runtime as live

policy, sha = control.policy, control.sha
OUT = policy.src.OUT/"marker_cost"
MODES = ("ring", "uniform")
WARMUP, RUNS = 4, 24


def design() -> dict:
    files = (Path(__file__), Path(live.__file__), Path(policy.__file__), Path(policy.net.__file__),
             ROOT/"analysis/mqr_jepa_marker_cost.py", ROOT/"analysis/mqr_jepa_marker_cost_protocol.md",
             ROOT/"test_mqr_jepa_marker_runtime.py", ROOT/"experiments/mqr_jepa_marker_live.py")
    return dict(code={str(f.relative_to(ROOT)):sha(f) for f in files},
                pilots={k:sha(policy.src.CACHE/"marker1"/k/"audit.json") for k in TASKS},
                modes=list(MODES), warmup=WARMUP, runs=RUNS, torch=str(torch.__version__))


def batches(task: str):
    opts = argparse.Namespace(task=task, pilot=1, nvidia=False)
    folder, cache, book = control.validated.source(opts)
    check(read(folder/"audit.json")["source"] == sha(folder/"requests.json"), "Unaudited wiring requests")
    _, inputs, issued = policy.sim.inputs(opts)
    (key, active, data, prev, scale), = policy.cases(opts)
    fields = policy.fit.retrieve(cache/(key+".npz"), book["batches"][key])
    check(np.array_equal(active, fields["live"]), "Changed live inputs")
    if not active.any():
        return
    history = policy.src.load(inputs, key, issued["batches"][key])["history"][active]
    check(np.array_equal(history[:, -1], prev), "Wrong pre-start history")
    for n in sorted({1, int(active.sum())}):
        select = slice(None, n)
        yield (n, policy.inputs.Inputs(*(x[select] for x in data)), history[select], scale,
               fields["command"][select], fields["eligible"][select])


def measure(args: tuple) -> dict:
    n, sample, history, scale, expected, mask = args
    paths = [live.Path(*(torch.as_tensor(x[:, j], device="cuda:0") for x in
                         (sample.start, sample.predictions, sample.actions))) for j in (0, 1)]
    baseline = policy.src.inverse_transform(sample.actions, scale)
    current, target, actual = sample.pixels.transpose(1, 0, 2, 3, 4)
    slots = list(range(n))
    result = {}
    for turn in range(-WARMUP, RUNS):
        for mode in (MODES if turn % 2 == 0 else reversed(MODES)):
            j = policy.net.MODES.index(mode)
            torch.cuda.synchronize()
            start = perf_counter_ns()
            session = live.MarkerRuntime(scale, n, mode)
            session.plan(slots, paths[0], history, current, target)
            torch.cuda.synchronize()
            first = perf_counter_ns()-start
            state = session.storage()
            start = perf_counter_ns()
            before = [session.send(x, slots) for x in baseline[:, 0].transpose(1, 0, 2)]
            fifo = perf_counter_ns()-start
            torch.cuda.synchronize()
            start = perf_counter_ns()
            changed = session.plan(slots, paths[1], baseline[:, 0, -5:], actual, target)
            torch.cuda.synchronize()
            second = perf_counter_ns()-start
            start = perf_counter_ns()
            after = [session.send(x, slots) for x in baseline[:, 1].transpose(1, 0, 2)]
            fifo += perf_counter_ns()-start
            sent = np.stack(after, 1)
            check(np.array_equal(np.stack(before, 1), baseline[:, 0])
                  and np.array_equal(sent, expected[:, j]) and np.array_equal(changed.eligible.cpu(), mask[:, j]),
                  "Different action in one-method live path")
            static = dict(n=n, d=history.shape[-1], scale=scale.nbytes, inputs=digest(sample.pixels),
                          history=digest(history), output=digest(sent), first=state, second=session.storage())
            if mode not in result:
                result[mode] = dict(static=static, ns=[])
            check(result[mode]["static"] == static, "Changing memory use")
            if turn >= 0:
                result[mode]["ns"].append([first, second, fifo])
    return result


def run(verify: bool) -> None:
    gpu = policy.fit.bind()
    config = design()
    name = OUT/("second.json" if verify else "first.json")
    check(not name.exists(), "Preserve cost samples")
    results = {}
    for task in TASKS:
        results[task] = {str(batch[0]):measure(batch) for batch in batches(task)}
        print("Checked single-method queues", task, list(results[task]), flush=True)
    if verify:
        first = read(OUT/"first.json")
        check(first["gpu"] == gpu and first["design"] == config, "Different timing setups")
        for task, rows in results.items():
            for batch, modes in rows.items():
                for k, row in modes.items():
                    check(row["static"] == first["results"][task][batch][k]["static"], "Changed outputs")
    check(config == design(), "Changed timing code")
    policy.sim.save(name, dict(design=config, gpu=gpu, results=results, load=os.getloadavg()), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
