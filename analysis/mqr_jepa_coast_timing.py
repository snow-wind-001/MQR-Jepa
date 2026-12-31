"""Bind the two live World timing logs to the independently replayed Reacher traces.

These are retrospective host timings under concurrent load. They are not
a serial single-robot benchmark and they do not enter any success statistic.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_temporal_counts import BASE, DRAWS, WEIGHTS, check, read, sha, signed
from experiments.mqr_jepa_hidden_velocity import seal


def paired_times(version: str, trace: dict, timing: list[dict]) -> list[dict]:
    """Validate stage boundaries and all FIFO calls, without comparing noisy timestamps."""
    steps = trace["live_steps"]
    check(version in ("e1", "e5") and len(steps) == 100 and all(type(x) is int and 1 <= x <= 50 for x in steps)
          and trace["primitive_steps"] == max(steps), "Incomplete World")
    active = [[i for i,t in enumerate(steps) if t > k] for k in range(0, max(steps), 25)]
    check(len(trace["updates"]) == len(timing) == len(active), "Missing active solve")
    out = []
    for j, (u, record) in enumerate(zip(trace["updates"], timing, strict=True)):
        check(u["slots"] == active[j] and u.get("step", j*25) == j*25, "Changed planning batch")
        fields = {"direct_ms"} if version == "e1" else {"forward_ms", "extra_ms"}
        check(record.keys() == fields | {"coast_ms", "fifo_ns"}, "Different timers")
        fifo = record["fifo_ns"]
        check(len(fifo) == min(25, max(steps)-25*j) and all(type(x) is int and x > 0 for x in fifo)
              and all(type(record[k]) in (int, float) and math.isfinite(record[k]) and record[k] > 0
                      for k in fields | {"coast_ms"}), "Invalid host timing")
        out.append(dict(stage=j, slots=len(active[j]), direct_ms=sum(record[k] for k in sorted(fields)),
                        coast_ms=record["coast_ms"], fifo_us=[f/1000. for f in fifo]))
    return out


def summarize(rows: list[dict]) -> dict:
    def stats(data: list[float]) -> dict:
        return dict(n=len(data), median=float(np.median(data)), p95=float(np.quantile(data, .95)),
                    total=math.fsum(data))
    return dict(slots=sum(t["slots"] for t in rows),
                direct_ms=stats([t["direct_ms"] for t in rows]),
                coast_ms=stats([t["coast_ms"] for t in rows]),
                fifo_us=stats([x for t in rows for x in t["fifo_us"]]))


def collect(version: str) -> dict:
    cache = ROOT/".external/jepa-study/cache/coast-public/formal"/version
    folder = BASE/"coast_public"/version
    record = signed(folder/"world.json")
    audit = signed(folder/"audit.json")
    keys = {f"reacher-s{w}-e{d}" for w in WEIGHTS for d in DRAWS}
    check(record["cells"].keys() == keys == audit["cells"].keys() and
          audit["parents"]["world"] == sha(folder/"world.json"), "Stale World timing inputs")
    rows, evidence = [], {}
    for key, stamp in sorted(record["cells"].items()):
        path = cache/"world"/(key+".json")
        check(sha(path) == stamp, "Changed live trace")
        cell = signed(path)
        check(cell["nominal_version"] == version and cell["method"] == "coast-ring" and
              key == f'reacher-s{cell["train_seed"]}-e{cell["eval_seed"]}', "Changed timing cell")
        evidence[key] = dict(world=stamp)
        for i in (1, 2):
            log = cache/f"timing{i}"/path.name
            times = read(log)
            evidence[key][f"timing{i}"] = sha(log)
            rows.extend(dict(key=key, run=i, **t) for t in paired_times(version, cell["trace"], times))
    return dict(evidence=evidence, world=sha(folder/"world.json"), audit=sha(folder/"audit.json"),
                stages=[summarize([t for t in rows if t["stage"] == j]) for j in range(2)], samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    results = {v:collect(v) for v in ("e1", "e5")}
    seal(BASE/"coast_public/timing.json", dict(inspector=sha(Path(__file__)), versions=results), args.verify)
    print("Verified the timing logs of both releases and their queues")
