"""Recompute every pre-reveal prediction, late request and delayed update without torch fits."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motor_reference as ref
from analysis.mqr_jepa_intact_audit import check
from experiments import mqr_jepa_motor_memory as study


NAMES = ("dynamic", "one_slot", "recent", "total", "static", "ring1", "ring3",
         "ema", "recent3", "all", "pole")


def banks() -> dict:
    return {name: ref.Stream(name) for name in NAMES}


def gap(a, b) -> float:
    aa, bb = np.asarray(a), np.asarray(b)
    check(aa.shape == bb.shape and np.isfinite(aa).all() and np.isfinite(bb).all(), "Invalid statistic")
    return float(np.max(np.abs(aa.astype(float)-bb), initial=0.))


def compare(a: dict, b: dict) -> float:
    check(a.keys() == b.keys(), "Changed sequence of operations")
    maximum = 0.
    for k in a:
        if k in ("scores", "validation"):
            maximum = max(maximum, gap(a[k], b[k]))
        elif k == "coefficients":
            for stored, recomputed in zip(a[k], b[k], strict=True):
                check(stored[:2] == recomputed[:2], "Wrong basis selection")
                maximum = max(maximum, gap(stored[2], recomputed[2]))
        else:
            check(a[k] == b[k], "Different decision or accounting for " + k)
    check(maximum <= 1.e-7, f"Different routing calculation {maximum}")
    return maximum


def rebuild(streams: dict, data: dict, unit: float, arrays: dict, events: dict) -> dict:
    """Independent NumPy implementation using augmented least squares and long convolution."""
    rows = data["slots"]
    for name in ("slots", "direct", "late"):
        check(np.array_equal(data[name], arrays[name]), "Changed baseline or survivor identity")
    plan_keys = set(study.ARMS) - {"direct", "late"}
    route_keys = {"route_"+k for k in (*NAMES, "limited", "active")}
    expected = {"pred_"+k for k in NAMES} | route_keys | set(study.ARMS) | {"slots"}
    check(arrays.keys() == expected and streams.keys() == events.keys() == set(NAMES)
          and all(len(x) == 4 for x in events.values()), "Missing or extra policy rows")
    maxima = {"update": 0., "forecast": 0., "request": 0.}
    for j in range(4):
        t = 25*j
        start, end = rows.searchsorted([t, t+25])
        sl, batch = slice(start, end), slice(t, t+25)
        live = rows[sl] - t
        x = data["first"][batch].astype(float) / unit
        old = data["prior"][batch].astype(float) * ref.R / unit
        truth = data["delta"][sl].astype(float) / (unit * 17.79997728263376) - old[live]
        valid = data["valid"][sl]
        late = data["late"][sl].astype(float) / unit
        direct = data["direct"][sl].astype(float) / unit
        checked, routed = set(), set()
        for name, stream in streams.items():
            forecast, plans, routes, info = stream.batch(x, live, truth, valid, late, direct)
            maxima["update"] = max(maxima["update"], compare(events[name][j], info))
            px = (forecast+old) * (unit * 17.79997728263376)
            maxima["forecast"] = max(maxima["forecast"], gap(arrays["pred_"+name][batch], px))
            for arm, route in routes.items():
                actual = arrays["route_"+arm][sl]
                check(actual.dtype == np.int64 and np.array_equal(route, actual), "Different version selected")
                routed.add("route_"+arm)
            for arm, u in plans.items():
                issued = arrays[arm][sl]
                check(issued.dtype == np.float32, "Invalid control precision")
                maxima["request"] = max(maxima["request"], gap(issued, np.float32(unit * u)))
                if arm != "instant":
                    key = arm if arm in routes else name
                    origin = routes[key] == 0
                    nominal = data["direct" if arm == "no_late" else "late"][sl]
                    check(np.array_equal(issued[origin], nominal[origin]), "Nominal fallback changed")
                checked.add(arm)
        check(checked == plan_keys and routed == route_keys, "Lost live plan or route")
    check(maxima["forecast"] <= 1.e-7 and maxima["request"] <= 1.e-6, f"Prediction or plan mismatch {maxima}")
    return maxima


if __name__ == "__main__":
    study.run(study.source.options(), sys.modules[__name__])
