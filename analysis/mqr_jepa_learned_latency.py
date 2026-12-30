"""Time the actual instrumented development replay, validating every recorded plan."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, read, check, digest
from experiments import mqr_jepa_learned_control as run

OUTPUT = run.frames.OUT/"learned_latency.json"
METHODS = ("frozen", "ring", "unprotected", "gru", "query_cache")
WARMUP = 3
REPETITIONS = 15


def report(a: list) -> dict:
    return dict(median=float(np.median(a)), p10=float(np.quantile(a, .10)),
                p90=float(np.quantile(a, .90)), count=len(a))


def audit(data: dict, parent: dict) -> None:
    check((data["code"], data["source"], data["arms"], data["repeats"]) ==
          (run.e1.sha256_file(Path(__file__)), run.e1.sha256_file(run.OUTPUT), list(METHODS), REPETITIONS),
          "Timing protocol changed")
    for w in TRAIN:
        key = f"dev-pusht-s{w}-e32501"
        cell = parent["panels"][key]
        arrays = run.load(key, cell["arrays"])
        d = data["observations"][key]
        for name in METHODS:
            seq = [v for v in d["measurements"] if v["arm"] == name]
            check(len(seq) == REPETITIONS and all(v["elapsed_ms"] > 0 and v["extra_peak"] >= 0
                  and v["signature"] == digest(arrays["commands"][run.ARMS.index(name)]) for v in seq)
                  and d["times"][name] == report([v["elapsed_ms"] for v in seq])
                  and d["memory"][name] == report([v["extra_peak"] for v in seq]), "Unverified timing")
        check(d["slots"] == cell["replanned"] and d["order"] == [v["arm"] for v in d["measurements"]],
              "Unpaired observation")


def profile(parent: dict) -> dict:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = run.e1.bind_gpu()
    training = read(run.train.OUTPUT)
    check(parent["code"] == run.versions() and parent["gpu"] == gpu, "Wrong plan files")
    records = {}
    inputs = run.train.prior.inputs()[0]
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            key = f"dev-pusht-s{w}-e32501"
            checkpoint = run.e1.checkpoint(run.enc.HOME, "pusht", w)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(run.DEVICE)
            nets = run.train.restore(w, training["weights"][str(w)])
            data = run.enc.load(key, inputs[key])
            first = run.lh.Plan(*(torch.as_tensor(data[k][:100], device=run.DEVICE)
                                  for k in ("start", "goal", "path", "commands")))
            prev = [torch.as_tensor(data[k][100:], device=run.DEVICE) for k in ("slots", "start", "goal", "previous")]
            order, measurements = [], []
            rng = np.random.default_rng(68791)
            for j in range(WARMUP+REPETITIONS):
                for m in rng.permutation(METHODS):
                    with patch.object(run, "ARMS", (str(m),)):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        base = torch.cuda.memory_allocated()
                        start = time.perf_counter_ns()
                        values, _ = run.decide(model, nets, first, *prev)
                        torch.cuda.synchronize()
                        elapsed = (time.perf_counter_ns()-start)/1.e6
                        peak = torch.cuda.max_memory_allocated()-base
                    if j >= WARMUP:
                        order.append(str(m))
                        measurements.append(dict(arm=str(m), elapsed_ms=elapsed,
                                                 signature=digest(values["commands"][0]), extra_peak=peak))
            records[key] = dict(slots=len(prev[0]), order=order, measurements=measurements,
                                times={m: report([r["elapsed_ms"] for r in measurements if r["arm"] == m])
                                       for m in METHODS},
                                memory={m: report([r["extra_peak"] for r in measurements if r["arm"] == m])
                                        for m in METHODS})
            del model, nets
            torch.cuda.empty_cache()
            gc.collect()
    return dict(observations=records, gpu=gpu, arms=list(METHODS), repeats=REPETITIONS,
                warmup=WARMUP, code=run.e1.sha256_file(Path(__file__)), source=run.e1.sha256_file(run.OUTPUT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    parent = read(run.OUTPUT)
    summary = read(OUTPUT) if opts.verify else profile(parent)
    audit(summary, parent)
    run.frames.save(OUTPUT, summary, opts.verify)
    print("Verified timing records", len(summary["observations"]))
