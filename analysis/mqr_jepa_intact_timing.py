"""Preserve a nominal prefix and test which signals can gate visual feedback.

The alternative tail is chosen at t=25. No images from the preserved prefix
are observed until after the decision. All tests are PushT development only.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_appearance import images_at_decision, measured_direction, moments
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_recovery import Inputs, draws, progress, score
from analysis.mqr_jepa_intact_replan import axis
from analysis.mqr_jepa_intact_transport import plan
from experiments import mqr_jepa_intact_eval as e1

MODES = ("ring", "swap", "sum", "last", "observed", "endpoint", "total", "both",
         "predicted", "image", "local", "local_both")
PREFIXES = (0, 5, 10)


def region_energy(images: tuple, channel: int) -> float:
    """Fraction of visual change inside the mobile region. No physical coordinates."""
    a, b = images[1:]
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3 or not 0 <= channel < 3:
        raise ValueError("Expected two registered RGB images")
    yy, xx = np.indices(a.shape[:2])
    region = np.zeros_like(xx, dtype=bool)
    for rgb in (a,b):
        x = rgb.astype(np.float64)/255.
        w = np.maximum(x[:,:,channel] - np.maximum(x[:,:,(channel+1)%3], x[:,:,(channel+2)%3]), 0.)**4
        if w.sum() <= 1e-10:
            return 0.
        w /= w.sum()
        r2 = (xx - (w*xx).sum())**2 + (yy - (w*yy).sum())**2
        region |= r2 <= 9.*(w*r2).sum()
    energy = np.square(a.astype(np.float64)-b).sum(2)
    return float(energy[region].sum()/max(1.,energy.sum()))


def exposure(x: Inputs, image: dict, mode: str) -> tuple[bool,float]:
    """Accept stall only if it exceeds unexplained directional error energy."""
    check(mode in MODES, "Undefined risk gate")
    real, forecast = progress(x)
    if mode in ("local", "image"):
        trigger = True
    elif mode == "predicted":
        trigger = forecast
    else:
        trigger = real and forecast
    if mode in ("local", "local_both"):
        trigger = trigger and image["local_fraction"] >= .5
    error = x.first[-1]-x.second[0]
    gain = 0.
    if mode in ("ring","swap","sum","endpoint","observed","last","total"):
        if mode == "total":
            h = np.zeros_like(error)
        elif mode == "observed":
            h = x.second[0]-x.first[0]
        elif mode == "last":
            h = x.first[-1]-x.first[-2]
        else:
            h = axis(x.first, "replan_"+mode)
        width = np.linalg.norm(h)
        explained = float(error@h/width)**2 if width > 1e-6 else 0.
        gain = max(float(error@error)-explained, 0.)
        future = x.second[2:]-x.second[1]
        trigger = trigger and gain <= np.square(future).sum(1).min()
    return bool(trigger and image["reliable"]), gain


def corrected(x: Inputs, image: dict, prefix: int, mode: str) -> tuple[np.ndarray,dict]:
    """Align the sum after reserving a fixed number of original commands."""
    check(prefix in PREFIXES, "Use only recorded intervention times")
    active, error = exposure(x, image, mode)
    nominal = x.b.copy()
    log = {"active":active, "unexplained":error, "prefix":prefix}
    if not active:
        return nominal, log
    start, end = np.array(image["source"]), np.array(image["remaining"])
    u = np.array(image["excitation"])
    v = np.array([-u[1], u[0]])
    total = (u*(start@end) + v*(start[0]*end[1]-start[1]*end[0])) / (start@start)
    remainder = (total-nominal[:prefix].sum(0))/(len(nominal)-prefix)
    nominal[prefix:] = remainder * min(1., image["limit"]/max(np.linalg.norm(remainder), 1e-10))
    return nominal, log


def exact_blocks(base: dict, anchor: dict, data: dict[int, Inputs]) -> dict[int, Inputs]:
    """Round multiply and add separately, like in-place StandardScaler.inverse_transform."""
    if not data:
        return {}
    logged = anchor["trace"]
    units = np.asarray(logged["primitive_mean_scale"])
    check(digest(units) == base["trace"]["action_statistics_sha256"], "Different action units")
    nominal = plan(logged["plans"][1]["unmodified_plan"], base["trace"]["solver_calls"][1]).copy()
    nominal *= units[1]
    nominal += units[0]
    check(list(data) == base["trace"]["solver_calls"][1]["slots"], "Mismatched live order")
    received = executed(base)
    result = {}
    for j, (slot, row) in enumerate(data.items()):
        length = base["trace"]["live_steps"][slot] - 25
        check(np.array_equal(nominal[j,:length], received[25:25+length,slot]), "Nominal action bits changed")
        result[slot] = replace(row, b=nominal[j].astype(np.float64))
    return result


def report(folder: Path, home: Path) -> dict:
    appearance = read(folder/"appearance_screen.json")
    check(appearance["summary_sha256"] == e1.sha256_file(folder/"summary.json"), "Different prior screening")
    result = {}
    for key, base, anchor, rows in draws(folder, home):
        data = exact_blocks(base, anchor, rows)
        views = images_at_decision(base, home)
        sensor = {}
        prior = appearance["draws"][key]
        for i, rgb in views.items():
            fresh = measured_direction(tuple(moments(v) for v in rgb), data[i].a)
            check(prior["rgb"][str(i)] == [digest(v) for v in rgb] and prior["slots"][str(i)] == fresh,
                  "Appearance evidence changed")
            sensor[i] = {**fresh, "local_fraction":region_energy(rgb, fresh["channel"])}
        proposed = {f"{mode}_{prefix}":{i:corrected(x, sensor[i], prefix, mode) for i,x in data.items()}
                    for mode in MODES for prefix in PREFIXES
                    if not (mode in ("local","local_both") and prefix==10)}
        for arm in proposed.values():
            for i, (actions, info) in arm.items():
                n = info["prefix"]
                check(np.array_equal(actions[:n], data[i].b[:n]), "Earlier than specified intervention")
        evaluated = {name:score(home, base, rows) for name, rows in proposed.items()}
        for name, comp in (("both","image"), ("image","no_gate"), ("predicted","no_progress_gate")):
            now, old = evaluated[name+"_0"], prior["arms"][comp+"_1.0"]
            for field in ("active", "rescued", "harmed", "adapted", "exposed_successes"):
                check(now[field] == old[field], "Intervention timing baseline changed")
        result[key] = {"nominal_plans":{str(i):digest(x.b) for i,x in data.items()},
                       "slots":{str(i):v for i,v in sensor.items()}, "arms":evaluated}
        for name, item in evaluated.items():
            print(key, name, item["active"], item["exposed_successes"], item["adapted"],
                  item["rescued"], item["harmed"], flush=True)
    return {"scope":"development_timing_probe", "draws":result,
            "summary_sha256":e1.sha256_file(folder/"summary.json"),
            "appearance":e1.sha256_file(folder/"appearance_screen.json"),
            "sources":{p.name:e1.sha256_file(p) for p in (
                Path(__file__), ROOT/"analysis/mqr_jepa_intact_recovery.py",
                ROOT/"analysis/mqr_jepa_intact_appearance.py", ROOT/"analysis/mqr_jepa_intact_replan.py")}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    out = args.folder/"timing_screen.json"
    result = report(args.folder, args.home)
    if args.verify or out.exists():
        check(read(out) == result, "Timing replay changed")
    else:
        e1.write_json(out, result)


if __name__ == "__main__":
    main()
