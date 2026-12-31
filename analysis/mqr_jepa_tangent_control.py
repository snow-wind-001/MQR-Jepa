"""Reconstruct all first-stage contact columns and re-execute native PushT decisions."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_joint_control as audit
from analysis import mqr_jepa_object_gradient as gradient
from analysis import mqr_jepa_state_reference as reference
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_tangent_control as run

archive, base, old = run.archive, run.base, run.old
patch, replay, geo = audit.patch, audit.replay, gradient.ref


def columns(b: dict, before: np.ndarray, limit: float, weights: dict, kind: str, method: str,
            response: list) -> dict:
    """Eight independent fourth-order finite differences with frozen FP32 JEPA increments."""
    initial, goal = b["cls_late"], b["goal_cls_late"]
    u = b["plan_off"].astype(float)
    dz = np.diff(np.concatenate((b["start"][:, None], b["path"]), 1), axis=1)
    valid = geo.valid(initial) & geo.valid(goal)
    desired = geo.relative(initial, goal[:, None])[0][:, 0]

    def predict(v):
        x = geo.inputs(initial, before, v, *response)
        q = reference.forward(weights, kind, x, dz, method)[0][:, -1]
        return np.where(valid[:, None], q, 0.)

    h = 1.e-4
    estimates = []
    for axis in gradient.columns():
        shift = h * limit * axis
        fine = predict(u + shift / 2.) - predict(u - shift / 2.)
        coarse = predict(u + shift) - predict(u - shift)
        estimates.append((8. * fine - coarse) / (6. * h))
    return dict(pose=predict(u), derivative=np.stack(estimates, 2),
                desired=np.where(valid[:, None], desired, 0.), valid=valid)


def linear_error(actual: dict, expected: dict) -> dict:
    check(np.array_equal(actual["valid"], expected["valid"]), "Incorrect visibility")
    gaps = {}
    for k in ("pose", "desired", "derivative"):
        v, y = actual[k], expected[k]
        check(v.shape == y.shape and np.isfinite(v).all() and np.isfinite(y).all(),
              "Bad geometric prediction")
        diff = np.abs(v - y)
        scaled = float((diff / (1. + abs(y))).max())
        check(scaled < (1.e-5 if k == "derivative" else 1.e-8), f"Incorrect {k} {scaled}")
        gaps[k] = [float(diff.max()), scaled]
    return gaps


def verify(key: str, prior: dict, a: dict, b: dict, before: np.ndarray, stats: np.ndarray,
           limit: float, data: dict, nets: dict) -> dict:
    u, g, step = (a[k] for k in ("first_proposed", "first_gradient", "first_step"))
    audit.adjoint.independent_steps(g, a["first_loss"], "blocks", step)
    plans = run.prior_plans(key, prior, a, b, stats)
    expected, checks = {}, {}
    keys = {"motor_" + k for k in run.PREFIXES}
    for k, (arm, method) in run.panel.MODES.items():
        _, params, coeff = nets[arm]
        expected[k] = columns(b, before, limit, params, run.panel.train.VARIANTS[arm], method, coeff)
    for k, (p, j) in run.MIX.items():
        expected[k] = {**expected[p], "derivative": expected[j]["derivative"]}
    for k in run.MODELS:
        local = {f: data[k + "_local_" + f] for f in run.cp.Linearization._fields}
        report = {f: data[k + "_solve_" + f] for f in old.control.Joint._fields}
        keys.update(k + "_local_" + f for f in local)
        keys.update(k + "_solve_" + f for f in report)
        errors = linear_error(local, expected[k])
        summary = audit.verify_one(g, step, u, stats[1], local, report, k)
        plans[k] = old.inverse_transform(report["actions"], stats)
        delta = plans[k].astype(float) - plans["backward"].astype(float)
        check(not delta[:, 20:].any(), "Changed last block")
        physical = np.linalg.norm(delta.sum(1), axis=1)
        check(physical.max() < 1.e-5, "Physical endpoint drift")
        checks[k] = dict(linear=errors, physical_max=float(physical.max()), **summary)
    check(set(data) == keys and all(np.array_equal(data["motor_" + k], v) for k, v in plans.items()),
          "Incorrect physical commands")
    return checks


def samples(results: dict, errors: dict, meta: dict, starts: list) -> list:
    rows = [dict(source=s, start=t, weight=meta["weight"], draw=meta["draw"], slot=i, arms={})
            for i, (s, t) in enumerate(starts)]
    for k, item in results.items():
        first, peak, rms = replay.difference(item, results["frozen"])
        when, size, _ = replay.difference(item, results["ring"])
        for i, row in enumerate(rows):
            stop = int(item["stops"][i])
            row["arms"][k] = dict(stop=stop, success=int(item["success"][i]),
                first=int(first[i]), peak=float(peak[i]), rms=float(rms[i]),
                first_to_primary=int(when[i]), peak_to_primary=float(size[i]),
                issued=digest(item["sent"][i, :stop]), final_error=errors[k][i].tolist())
    same = replay.difference(results["ring"], results["ring_only"])[0]
    check(((same == 0) | (same > 25)).all(), "Late stage changed prefix")
    return rows


@torch.no_grad()
def rebuild(model, processor, readers, scale, database, pool, key: str, meta: dict,
            folder: Path, cell: dict, previous: dict, nets: dict) -> tuple:
    raw, _, a, _, b = old.initial(key)
    run.compare(cell, previous)
    starts = cell["origins"]
    rgb, goal, private, history = replay.reconstruct(old.restricted.selected(database, starts), starts)
    baseline = base.physical.baseline(key, meta)
    stats, limit = base.checked_input(baseline, scale, history)
    check(np.array_equal(stats, raw["scale"]) and limit == raw["limit"]
          and baseline["starts"] == raw["origins"] == starts, "Incorrect first observation")
    views = {k: b[k] for k in raw["initial"]}
    direct, vision = patch.vision.verify(model, processor, scale, rgb, goal, history, raw["call"], views,
                                         readers.readers, old.previous.STAGES)
    data = archive.retrieve(folder / "plans.npz", cell["decision"])
    check(np.array_equal(direct, data["motor_frozen"]), "Different initial actor")
    checks = verify(key, previous, a, b, history[:, -1], stats, limit, data, nets)
    coefficients = base.motion.inputs()["coefficients"]
    results, errors = {}, {}
    late = 0.
    for prefix, stage in cell["prefixes"].items():
        issued = data["motor_" + prefix]
        live = archive.retrieve(folder / ("after_" + prefix + ".npz"), stage["after"])
        slots, calls = live["slots"], stage["calls"]
        check(calls[0] == raw["call"] and len(calls) == 1 + bool(len(slots)), "Wrong solve count")
        seen = None
        for name, (kind, enabled) in run.ARMS.items():
            if prefix != kind:
                continue
            item = results[name] = archive.retrieve(folder / (name + ".npz"), cell["arms"][name])
            images, errors[name] = patch.delivery(private, meta["draw"], pool, issued, live, item)
            if name == "frozen":
                base.physical.check_baseline(baseline, stage, dict(item, slots=slots, prefix=live["prefix"]))
            if not len(slots):
                continue
            past = issued[slots, -5:].copy()
            if seen is None:
                nominal, gap = patch.vision.verify(model, processor, scale, images, goal[slots], past, calls[1],
                                                    live, readers.readers, old.previous.STAGES)
                vision = max(vision, gap)
                seen = images
            check(np.array_equal(seen, images), "Different image for identical first stage")
            gap, _ = patch.validate_plan(live, "late" if enabled else "off", past, nominal, item["plan"],
                                         coefficients, {}, limit)
            late = max(late, gap)
    return samples(results, errors, meta, starts), dict(methods=checks, vision=vision, late=late)


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Fixed weights share their origins, so flip the three differences together."""
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != 3 or not a.shape[1]:
        raise ValueError("Need three fixed weights and matched sources")
    if not (np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all()):
        raise ValueError("Need binary terminal observations")
    delta = a.astype(int) - b.astype(int)
    return dict(saved=int((delta > 0).sum()), lost=int((delta < 0).sum()), net=int(delta.sum()),
                weights=delta.sum(1).tolist(), contrast=replay.contrast(delta),
                signs=audit.flips(delta.sum(0).tolist()))


def scores(rows: list) -> dict:
    rows = sorted(rows, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    check(len(rows) == 1800 and all(r["arms"].keys() == run.ARMS.keys() for r in rows), "Missing rows")
    direct = {k: replay.paired(rows, k, "frozen") for k in run.ARMS}
    end, early = {}, {}
    for k in run.ARMS:
        end[k] = np.array([r["arms"][k]["success"] for r in rows]).reshape(3, 600)
        early[k] = end[k] * np.array([r["arms"][k]["stop"] <= 25 for r in rows]).reshape(3, 600)
    contrasts = {}
    for name in run.ARMS:
        if name == "ring":
            continue
        info = replay.paired(rows, name, "ring")
        result = compare(end["ring"], end[name])
        check(result["net"] == info["harmed"] - info["rescued"], "Inconsistent arm")
        contrasts[name] = dict(**result, changed=info["changed"], above=info["above_1e_minus4"],
                               timing=info["first_step"], early=compare(early["ring"], early[name]))
    for name in run.MIX:
        contrasts[name + "_vs_uniform"] = compare(end[name], end["uniform"])
    return dict(direct=direct, contrasts=contrasts)


def eligible(prediction: bool, summary: dict) -> bool:
    return bool(prediction and set(summary) == set(base.physical.PANELS) and all(
        item["contrasts"][k]["net"] > 0 for item in summary.values()
        for k in ("frozen", "backward", "joint", "uniform")))


def audit_all() -> None:
    a, gpu = run.options(), old.previous.e1.bind_gpu()
    table = base.observer.frames.groups()
    config, source, receipt = run.design(a.pilot, gpu, table)
    folder, cache = run.paths(a.pilot)
    submission = signed(folder / "submitted.json")
    check(read(folder / "design.json") == config and submission["design"] == sha(folder / "design.json"),
          "Protocol mismatch")
    models = run.Readers(source)

    def cell(*fields):
        key, meta = fields[-2:]
        path = folder / "cells" / (key + ".json")
        check(submission["cells"][key] == sha(path), "Changed submission")
        rows, checks = rebuild(*fields, cache / key, signed(path), run.prior_cell(key, receipt),
                               models.at(meta["weight"]))
        output = folder / "replayed" / path.name
        run.seal(output, dict(cell=sha(path), rows=rows, checks=checks), a.verify)
        print("Rebuilt path controls", key, flush=True)
        return rows, sha(output)

    blocks = old.visit(a, gpu, table, cell)
    models.check()
    check(config == run.design(a.pilot, gpu, base.observer.frames.groups())[0]
          and blocks.keys() == submission["cells"].keys(), "Protocol changed after replay")
    report = dict(submitted=sha(folder / "submitted.json"), replayed={k: v[1] for k, v in blocks.items()})
    if not a.pilot:
        groups = {p: [] for p in base.physical.PANELS}
        for key, (rows, _) in blocks.items():
            groups[table[key]["panel"]].extend(rows)
        check(sorted({r["source"] for rows in groups.values() for r in rows}) == config["sources"],
              "Missing recordings")
        summary = {p: scores(rows) for p, rows in groups.items()}
        tests = {p + "/" + k: v["signs"]["p"] for p, t in summary.items() for k, v in t["contrasts"].items()}
        main = {k: v for k, v in tests.items() if k.split("/")[1] in run.PRIMARY}
        prediction = signed(run.panel.paths(0)[0] / "audit.json")["passes_prediction"]
        check(len(main) == 12 and len(tests) == 42, "Changed family")
        report.update(summary=summary, holm=audit.holm(main), expanded=audit.holm(tests),
                      prediction=prediction, eligible=eligible(prediction, summary))
    run.seal(folder / "audit.json", report, a.verify)


if __name__ == "__main__":
    audit_all()
