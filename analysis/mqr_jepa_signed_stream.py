"""Reconstruct past-only action estimates from scratch and re-execute frozen PushT plans."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_late_control as late
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_signed_stream as plans

OUTPUT = frames.OUT/"signed_stream.json"


def equivalent_rows(z: np.ndarray, path: np.ndarray, a: np.ndarray, scale: float, mode: str) -> tuple:
    """Independent trigonometric construction. Preserve shared row weights in physical units."""
    delta = np.diff(np.concatenate((z[:, None], path), 1).astype(float), axis=1)
    D = z.shape[1]
    u = a.astype(float).reshape(-1, 5, 5, 2).sum(2)
    if mode == "unpaired":
        u = u[:, ::-1]
    unit = np.r_[np.full(D, np.sqrt(D)), np.full(2, 5*np.sqrt(2.)*scale)]
    x = np.concatenate((delta, u), axis=2)/unit
    length = np.linalg.norm(x, axis=2, keepdims=True)
    if mode == "fifo":
        h = x
    elif mode == "endpoint":
        h = x.sum(1, keepdims=True)
    elif mode == "sum":
        h = (x/np.hypot(1., length)).sum(1, keepdims=True)
    elif mode == "last":
        h = x[:, -1:]
    else:
        check(mode in ("ring", "swap", "unpaired"), "Unexpected memory")
        h = np.zeros_like(x[:, 0])
        extra = np.ones_like(h[:, :1])
        for i in ((0, 2, 1, 3, 4) if mode == "swap" else range(5)):
            direction = x[:, i]/np.maximum(length[:, i], 1.e-30)
            angle = np.arctan(length[:, i])
            c, s = np.cos(angle), np.sin(angle)
            along = (h*direction).sum(1, keepdims=True)
            h, extra = h+(along*(c-1.)+s*extra)*direction, c*extra-s*along
        check(np.max(np.abs((h*h).sum(1)+extra[:, 0]**2-1.)) < 1.e-12, "Rotation norm changed")
        h = h[:, None]
    v = h*unit
    total = (delta**2).sum((1, 2))
    used = (v[:, :, :D]**2).sum((1, 2))
    adjust = np.sqrt(total/np.maximum(used+.01*total, 1.e-30))
    v = (v*np.where(used > 0., adjust, 0.)[:, None, None]).reshape(-1, D+2)
    return v[:, :D], v[:, D:]


def training_rows(name: str, number: int, data: dict, commands: np.ndarray,
                  scale: float, slots: np.ndarray) -> tuple:
    z = data["start"]
    x, y = [], []
    if name != "measured":
        mode = "ring" if name in ("first", "recent", "imagined", "random_sign") else name
        f, t = equivalent_rows(z[:100], data["path"][:100], commands[:100], scale, mode)
        if name == "random_sign":
            generator = torch.Generator(device="cpu").manual_seed(71171+number)
            keep = torch.randperm(len(t), generator=generator).numpy() % 2 == 0
            t = np.where(keep[:, None], t, -t)
        nonzero = np.any(f != 0., axis=1)
        x.append(f[nonzero])
        y.append(t[nonzero])
    if name != "imagined":
        x.append(z[100:].astype(float)-z[slots])
        y.append(commands[slots].astype(float).sum(1))
    return np.vstack(x), np.vstack(y)


def fit(history: list[tuple]) -> np.ndarray | None:
    """Directly solve the stacked design with diagonal energy penalty, not saved statistics."""
    if not history:
        return None
    x, y = [np.vstack(part) for part in zip(*history, strict=True)]
    gram = x.T@x
    active = gram.diagonal() > 0.
    gram += np.diag(.01*gram.diagonal())
    w = np.zeros((x.shape[1], y.shape[1]))
    w[active] = np.linalg.solve(gram[np.ix_(active, active)], x[:, active].T@y)
    return w


def audit_inputs(archive: dict) -> dict:
    inputs, _ = plans.old.regression.prior.inputs()
    prior, old = read(plans.old.regression.OUTPUT), read(plans.old.OUTPUT)
    checks = {}
    for label in ("validation", "replication"):
        for weight in TRAIN:
            keys = sorted((k for k, a in inputs.items() if a["weight"] == weight and a["panel"] == label),
                          key=lambda k: inputs[k]["draw"])
            histories = {k: [] for k in plans.ARMS if k not in ("support", "frozen")}
            last = None
            support = np.array(prior["heads"][str(weight)]["main"]["coefficients"])
            for number, key in enumerate(keys):
                info, meta = archive["panels"][key], inputs[key]
                check(info["batch"] == number and info["draw"] == meta["draw"]
                      and info["panel"] == label and info["weight"] == weight
                      and (last == info["before"] if number else
                           all(not v["statistics"] for v in info["before"].values())), "History gap")
                last = info["after"]
                expected = {"support": support, "frozen": None, **{k: fit(h) for k, h in histories.items()}}
                data = plans.source(key, meta)
                arrays = plans.load(key, info["arrays"])
                slots, commands = plans.old.before(key, data, meta)
                check(np.array_equal(arrays["slots"], slots), "Displaced replan evidence")
                z = data["start"]
                h = z[100:].astype(float)-z[slots]
                target = commands[slots].astype(float).sum(1)
                query = data["goal"][100:].astype(float)-z[100:]
                sigma = np.sqrt(np.square(meta["scaler"][1]).mean())
                base = commands[100:].astype(float)
                errors = []
                for j, name in enumerate(plans.ARMS):
                    w = expected[name]
                    check(arrays["available"][j] == (w is not None), "Incorrect warm state")
                    revised = base.copy()
                    if w is None:
                        check(np.array_equal(arrays["physical"][j], base), "Changed before fitting")
                        w = np.zeros_like(support)
                    else:
                        residual = query@w-base.sum(1)
                        revised[:, 10:] += (residual/np.maximum(15., np.linalg.norm(
                            residual, axis=1, keepdims=True)/sigma))[:, None]
                    errors.append([np.abs(arrays["heads"][j]-w).max(),
                                   np.abs(arrays["estimates"][j]-h@w).max(),
                                   np.abs(arrays["physical"][j]-revised).max()])
                worst = np.max(errors, axis=0)
                check((worst < (1.e-8, 1.e-7, 1.e-5)).all(), "Future data or different control")
                original = plans.old.load(key, old["panels"][key]["arrays"])
                check(np.array_equal(arrays["physical"][-1], original["physical"][
                    plans.old.ARMS.index("fixed_15")]), "Old support not reproduced")
                checks[key] = dict(batch=number, weight=weight, panel=label, draw=meta["draw"],
                                   max_errors=worst.tolist(), live=len(slots),
                                   energy=float(np.square(target).sum()),
                                   squared_error=np.square(arrays["estimates"]-target).sum((1, 2)).tolist())
                for name, history in histories.items():
                    if name == "first" and number:
                        continue
                    if name == "recent":
                        history.clear()
                    history.append(training_rows(name, number, data, commands, sigma, slots))
                    before, after = info["before"][name], info["after"][name]
                    check(after["imagined"]+after["measured"] == sum(len(x) for x, y in history)
                          and after["statistic_bytes"] == 192*(192+2)*8
                          and before["used_batches"] == (min(number, 1) if name == "first" else number),
                          "Incorrect timing or state size")
                check(last["random_sign"]["statistics"][0] == last["ring"]["statistics"][0],
                      "Unmatched visual Gram")
    check(len(checks) == len(archive["panels"]) == 36, "Incomplete streams")
    return checks


def summarize(result: dict, checks: dict) -> dict:
    reports = {}
    for panel in result["summary"]:
        group = [r for r in checks.values() if r["panel"] == panel]
        rows = [r for r in result["rows"] if r["panel"] == panel]
        sections = {}
        for label, numbers in [("all", range(6)), ("warm", range(1, 6))]+[(str(i), [i]) for i in range(6)]:
            parts = [c for c in group if c["batch"] in numbers]
            draws = {c["draw"] for c in parts}
            trials = [r for r in rows if r["draw"] in draws]
            check(len(trials) == len(numbers)*300 and len(parts) == len(numbers)*3, "Missing source")
            normalized = np.sum([c["squared_error"] for c in parts], axis=0)/sum(c["energy"] for c in parts)
            methods = {}
            for name, error in zip(plans.ARMS, normalized, strict=True):
                delta = np.array([int(r["results"][name]["success"])-int(r["direct"]) if r["steps"] > 25
                                  else 0 for r in trials])
                methods[name] = dict(relative_error=float(error), net=int(delta.sum()),
                                     rescued=int((delta == 1).sum()), harmed=int((delta == -1).sum()),
                                     issued_changes=sum(r["steps"] > 25 and
                                         r["results"][name]["first_change"] is not None for r in trials))
            sections[label] = dict(n=len(trials), live=sum(c["live"] for c in parts),
                                   direct=sum(r["direct"] for r in trials), methods=methods)
        reports[panel] = sections
    return reports


def run(workers: int, verify: bool) -> None:
    archive = read(plans.OUTPUT)
    check(archive["code"] == plans.versions(), "Changed stream definition")
    checks = audit_inputs(archive)
    earliest = {k: 51 if k == "frozen" else 36 for k in plans.ARMS}
    result = late.replay(plans, earliest, ("frozen", "ring", "first", "measured"), workers)
    result.update(audit=checks, by_batch=summarize(result, checks),
                  code=plans.e1.sha256_file(Path(__file__)), parent=plans.e1.sha256_file(plans.OUTPUT))
    frames.save(OUTPUT, result, verify)
    print("Checked signed stream", len(result["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.workers, args.verify)
