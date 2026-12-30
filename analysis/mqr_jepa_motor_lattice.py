"""Check the controller against an independent CPU convolution and least-squares replay."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_lattice_reference as ref
from analysis.mqr_jepa_motor_memory import gap
from analysis.mqr_jepa_intact_audit import check
from experiments import mqr_jepa_motor_lattice as study

NAMES = ("lattice", "static", "one", "fixed", "ema", "exact", "cache", "parallel", "slow", "recent",
         "last_grid", "history")
SCALE = 17.79997728263376


def banks() -> dict:
    return {name: ref.Replay(name) for name in NAMES}


def compare(a: dict, b: dict) -> float:
    check(set(a) == set(b), "Changed decision history")
    error = 0.
    for k in a:
        if k in ("existing", "validation", "loss", "appended", "poles"):
            error = max(error, gap(a[k], b[k]))
        elif k == "fit":
            check(a[k][:2] == b[k][:2], "Different response or history depth")
            error = max(error, gap(a[k][2], b[k][2]))
        else:
            check(a[k] == b[k], "Changed decision, byte count or active version: " + k)
    check(error <= 1.e-7, f"Changed response calculation {error}")
    return error


def rebuild(streams: dict, data: dict, unit: float, arrays: dict, events: dict) -> dict:
    """Use the full requested commands only in the evaluator. Compare every branch and update."""
    check(set(streams) == set(events) == set(NAMES) and all(len(x) == 4 for x in events.values()),
          "Lost learner or batch")
    expected = set(study.ARMS) | {"slots", "route_limited"} | {"pred_"+k for k in NAMES} | {
        "route_"+k for k in NAMES}
    check(set(arrays) == expected, "Missing prediction, command or route")
    for name in ("direct", "late", "slots"):
        check(np.array_equal(arrays[name], data[name]), "Different base policy or survivor list")
    rows = arrays["slots"]
    maxima = dict(update=0., forecast=0., request=0.)
    for i in range(4):
        t = i*25
        start, end = rows.searchsorted([t, t+25])
        sl = slice(start, end)
        batch = slice(t, t+25)
        x = data["first"][batch].astype(float)/unit
        old = data["prior"][batch].astype(float)*ref.R/unit
        live = rows[sl]-t
        truth = data["delta"][sl].astype(float)/(unit*SCALE) - old[live]
        valid = data["valid"][sl]
        plan = data["late"][sl].astype(float)/unit
        predictions = {name: bank.begin(x) for name, bank in streams.items()}
        submitted = {"late", "direct"}
        routed = set()
        for name, bank in streams.items():
            px = (predictions[name]+old)*(unit*SCALE)
            maxima["forecast"] = max(maxima["forecast"], gap(arrays["pred_"+name][batch], px))
            proposals, ids = bank.issue(live, truth, valid, plan)
            for key, indices in ids.items():
                real = arrays["route_"+key][sl]
                check(real.dtype == np.int64 and np.array_equal(indices, real), "Changed routing")
                routed.add(key)
            for key, u in proposals.items():
                check(key not in submitted, "Duplicate arm")
                submitted.add(key)
                sent = arrays[key][sl]
                check(sent.dtype == np.float32, "Invalid control precision")
                maxima["request"] = max(maxima["request"], gap(sent, np.float32(u*unit)))
                keep = ids.get(key, ids[name]) == 0
                check(np.array_equal(sent[keep], data["late"][sl][keep]), "Different nominal fallback")
        check(submitted == set(study.ARMS) and routed == set(NAMES) | {"limited"}, "Lost control")
        for name, bank in streams.items():
            maxima["update"] = max(maxima["update"], compare(events[name][i], bank.finish()))
    check(maxima["forecast"] <= 1.e-7 and maxima["request"] <= 1.e-6,
          f"Incorrect forecast or request {maxima}")
    return maxima


if __name__ == "__main__":
    study.run(study.source.options(), sys.modules[__name__])
