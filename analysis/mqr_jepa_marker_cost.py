"""Verify the adapter's issued bytes against the sealed proposals and audit live numeric storage."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_marker_cost as cost


def audit(verify: bool) -> None:
    sessions = [cost.OUT/(k+".json") for k in ("first", "second")]
    a, b = map(read, sessions)
    check(a["gpu"] == b["gpu"] and a["design"] == b["design"] == cost.design(), "Mismatched timing data")
    output = {}
    for task in TASKS:
        profile = output[task] = {}
        for n, raw, history, scale, expected, _ in cost.batches(task):
            group = profile[str(n)] = {}
            d = scale.shape[1]
            fixed = scale.nbytes+9*n
            for k in cost.MODES:
                x, y = (s["results"][task][str(n)][k] for s in (a, b))
                motors = expected[:, cost.policy.net.MODES.index(k)]
                meta = x["static"]
                check(meta == y["static"] and meta["n"] == n and meta["d"] == d
                      and meta["inputs"] == digest(raw.pixels) and meta["history"] == digest(history)
                      and meta["output"] == digest(motors), "Different control signature")
                first, second = sum(meta["first"].values()), sum(meta["second"].values())
                check(first == fixed+n*(160+4*(6*192+51*d)) and second == fixed+n*200*d,
                      "Numeric buffer sizes do not match the live plan")
                series = np.asarray([x["ns"], y["ns"]])
                check(series.shape == (2, 24, 3) and (series > 0).all() and series.dtype.kind == "i",
                      "Missing measurements")
                ms = series.reshape(-1, 3)/1.e6
                times = np.column_stack((ms, ms.sum(1)))
                group[k] = dict(first_bytes=first, second_bytes=second, samples=len(ms),
                                p50_ms=np.median(times, axis=0).tolist(),
                                p95_ms=np.percentile(times, 95, axis=0).tolist())
        check(set(a["results"][task]) == set(b["results"][task]) == set(profile), "Unpaired sizes")
    cost.policy.sim.write(cost.OUT/"costs.json", dict(records=[cost.sha(p) for p in sessions],
                          columns=["initial", "replan", "dispatch_50", "total"], results=output), verify)
    print("Verified single-method additional costs", len(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    audit(p.parse_args().verify)
