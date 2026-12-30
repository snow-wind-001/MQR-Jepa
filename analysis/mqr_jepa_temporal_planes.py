"""Audit time subspaces, fit projected observations independently, and replay their commands."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_late_control as late
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_temporal_planes as plans

OUTPUT = frames.OUT/"planes_control.json"


def first(x: np.ndarray, mode: str) -> np.ndarray:
    """Recover time coefficients with trigonometric rotations in the augmented space."""
    if mode == "endpoint":
        return np.ones(x.shape[:2])
    radius = np.linalg.norm(x, axis=2)
    if mode == "sum":
        return np.cos(np.arctan(radius))
    h, s = np.zeros_like(x[:, 0]), np.ones(len(x))
    weights = np.zeros_like(radius)
    for t in ((0, 2, 1, 3, 4) if mode == "swap" else range(5)):
        r = radius[:, t]
        u = x[:, t]/np.maximum(r[:, None], 1.e-30)
        a = np.arctan(r)
        c, b = np.cos(a), np.sin(a)
        d = (h*u).sum(1)
        increment = s*b+(c-1.)*d
        weights[:, t] = np.where(r > 1.e-25, increment/np.maximum(r, 1.e-30), s)
        h, s = h+increment[:, None]*u, c*s-b*d
    check(np.max(np.abs((h*h).sum(1)+s*s-1.)) < 1.e-12, "Invalid augmented norm")
    return weights


def extend(p: np.ndarray, vector: np.ndarray) -> np.ndarray:
    v = vector-(p@vector[:, :, None])[:, :, 0]
    fallback = np.eye(5)[p.diagonal(axis1=1, axis2=2).argmin(1)]
    v = np.where(np.linalg.norm(v, axis=1)[:, None] > 1.e-10, v,
                 fallback-(p@fallback[:, :, None])[:, :, 0])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return p+v[:, :, None]*v[:, None, :]


def options(x: np.ndarray, a: np.ndarray, scale: float) -> dict:
    """Use full projectors instead of the production basis and SVD instead of eigendecomposition."""
    joint = np.concatenate((x/np.sqrt(x.shape[2]), a/(5*np.sqrt(2.)*scale)), axis=2)
    ids = np.arange(len(x))
    out = {"full": np.broadcast_to(np.eye(5), (len(x), 5, 5))}
    total = (a*a).sum((1, 2))
    for mode in ("adaptive", "recurrent", "swap", "sum", "endpoint"):
        p = extend(np.zeros_like(out["full"]), first(joint, mode))
        candidates = [p]
        for _ in range(2):
            rem = a-p@a
            pivot = (rem*rem).sum(1).argmax(1)
            v = first(joint-p@joint, "ring") if mode == "recurrent" else rem[ids, :, pivot]/np.maximum(
                np.sqrt(total[:, None]), 1.e-30)
            p = extend(p, v)
            candidates.append(p)
        indices = sum((((m@a)**2).sum((1, 2)) < .95*(1.-1.e-12)*total).astype(int)
                      for m in candidates[:2])
        out[mode] = np.stack(candidates)[indices, ids]
        if mode == "adaptive":
            out.update(zip(("single", "two", "three"), candidates))
            out["rolled"] = np.stack(candidates)[np.roll(indices, len(indices)//2), ids]
            matched = indices
    u, v, _ = np.linalg.svd(a, full_matrices=False)
    p = np.zeros_like(out["full"])
    key = []
    for j in range(3):
        item = np.linalg.svd(x-p@x, full_matrices=False)[0][:, :, 0]
        if j < 2:
            item = np.where((v[:, j:j+1] > 1.e-8*np.sqrt(total)[:, None]), u[:, :, j], item)
        p = extend(p, item)
        key.append(p)
    out["action_matched"] = np.stack(key)[matched, ids]
    out["action_two"] = key[1]
    return out


def check_cell(key, meta, row, statistics, number):
    data = plans.history.source(key, meta)
    slots, raw = plans.history.old.before(key, data, meta)
    sigma = np.sqrt(np.square(meta["scaler"][1]).mean())
    x = np.diff(np.concatenate((data["start"][:100, None], data["path"][:100]), 1).astype(float), axis=1)
    a = raw[:100].astype(float).reshape(-1, 5, 5, 2).sum(2)
    truth = data["start"][100:].astype(float)-data["start"][slots]
    y = raw[slots].astype(float).sum(1)
    queries = data["goal"][100:].astype(float)-data["start"][100:]
    plans_now = plans.load(key, row["arrays"])
    check(np.array_equal(plans_now["slots"], slots), "Slot mapping")
    # Independently solve using only the previous cells' projected normal equations.
    errors, mse = [], {}
    for i, name in enumerate(plans.ARMS):
        pred = raw[100:].astype(float)
        w = np.zeros((x.shape[-1], 2))
        if name != "frozen" and number:
            gram, rhs, count = statistics[name]
            check(count == row["before"][name], "Wrong previous batch")
            w = np.linalg.solve(gram+np.diag(.01*gram.diagonal()), rhs)
            correction = queries@w-pred.sum(1)
            amount = correction/np.maximum(15., np.linalg.norm(correction, axis=1, keepdims=True)/sigma)
            pred[:, 10:] += amount[:, None]
        else:
            check(np.array_equal(pred, plans_now["physical"][i]), "No prior, but plan altered")
        errors.append([np.max(np.abs(w-plans_now["heads"][i])),
                       np.max(np.abs(truth@w-plans_now["estimates"][i])),
                       np.max(np.abs(pred-plans_now["physical"][i]))])
        mse[name] = float(np.square(plans_now["estimates"][i]-y).sum())
    worst = np.max(errors, axis=0)
    check(np.all(worst < (1.e-8, 1.e-7, 1.e-5)), f"Unreproducible pre-update decision {key}: {worst}")
    expected = options(x, a, sigma)
    summary = {}
    with np.load(plans.CACHE/(key+"-projectors.npz"), allow_pickle=False) as saved:
        check({k: digest(saved[k]) for k in saved.files} == row["projectors"]
              and set(expected) == set(saved.files), "Incorrect projector records")
        for name, p in expected.items():
            diff = float(np.max(np.abs(saved[name]-p)))
            check(diff < 1.e-8 and np.abs(p@p-p).max() < 1.e-10, f"Unmatched {key} {name} {diff}")
            counts = np.rint(np.trace(p, axis1=1, axis2=2)).astype(int)
            info = row["evidence"][name]
            check(np.bincount(counts, minlength=6).tolist() == info["ranks"] and
                  info["rows"] == int(counts.sum()), "Budget mismatch")
            f, t = (p@x).reshape(-1, x.shape[2]), (p@a).reshape(-1, 2)
            fx, ta = float((f*f).sum()), float((t*t).sum())
            check(abs(fx/np.square(x).sum()-info["visual"]) < 1.e-9 and
                  abs(ta/np.square(a).sum()-info["command"]) < 1.e-9, "Energy mismatch")
            g, b = f.T@f+truth.T@truth, f.T@t+truth.T@y
            count = info["rows"]+len(y)
            if name in statistics:
                gs, bs, n = statistics[name]
                g, b, count = g+gs, b+bs, count+n
            check(count == info["total_rows"], "Learning row mismatch")
            statistics[name] = g, b, count
            summary[name] = dict(projector_error=diff, rows=info["rows"], visual=fx, command=ta)
    return dict(panel=meta["panel"], weight=meta["weight"], draw=meta["draw"], batch=number,
                max_errors=worst.tolist(), command_energy=float(np.square(a).sum()),
                visual_energy=float(np.square(x).sum()), retained=summary,
                live=len(y), target=float(np.square(y).sum()), error=mse)


def summarize(checks: dict) -> dict:
    report = {}
    for panel in ("validation", "replication"):
        group = [k for k in checks.values() if k["panel"] == panel]
        warm = [k for k in group if k["batch"]]
        info = {}
        for name in plans.ARMS:
            info[name] = dict(
                relative_error=sum(c["error"][name] for c in warm)/sum(c["target"] for c in warm),
                cold_included=sum(c["error"][name] for c in group)/sum(c["target"] for c in group))
            if name != "frozen":
                info[name].update(
                    mean_rows=sum(c["retained"][name]["rows"] for c in group)/1800,
                    visual=sum(c["retained"][name]["visual"] for c in group)/sum(c["visual_energy"] for c in group),
                    command=sum(c["retained"][name]["command"] for c in group)/sum(c["command_energy"] for c in group))
        report[panel] = info
    return report


def run(workers: int, verify: bool) -> None:
    receipt = read(plans.OUTPUT)
    inputs, _ = plans.history.old.regression.prior.inputs()
    check(receipt["code"] == plans.versions(), "Changed trial definition")
    checked = {}
    for panel, weight, keys in plans.history.batches(inputs):
        statistics = {}
        for j, key in enumerate(keys):
            record = receipt["panels"][key]
            check((record["panel"], record["weight"], record["batch"], record["draw"]) ==
                  (panel, weight, j, inputs[key]["draw"]), "Different ordering")
            checked[key] = check_cell(key, inputs[key], record, statistics, j)
    earliest = {k: 51 if k == "frozen" else 36 for k in plans.ARMS}
    results = late.replay(plans, earliest, ("frozen", "adaptive", "action_matched", "full", "single"), workers)
    results.update(audit=checked, memory=summarize(checked), code=plans.e1.sha256_file(Path(__file__)),
                   parent=plans.e1.sha256_file(plans.OUTPUT))
    frames.save(OUTPUT, results, verify)
    print("Checked temporal projections", len(results["rows"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    run(args.workers, args.verify)
