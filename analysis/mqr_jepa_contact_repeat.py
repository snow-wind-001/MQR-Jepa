"""Rebuild every PushT contact trajectory and evaluate paired effects on fixed sources."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_object_control as check_path
from analysis import mqr_jepa_predictor_confirmation as paired
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_predictor_source_signs import flips
from experiments import mqr_jepa_contact_repeat as run
from experiments import mqr_jepa_contact_world as world

OUT = run.OUT/"outcomes.json"
BASE, OLD, PRIMARY, LATE = run.base, run.calibrated, run.PRIMARY, run.LATE
sha, fit = run.sha, run.fit
REFS = ("frozen", LATE, PRIMARY)


def plans(fields: dict, history: np.ndarray, nominal: np.ndarray, choices: tuple, limit: float,
          params: dict, coeff: dict) -> tuple:
    """Derivatives are recomputed with NumPy finite differences, for every distinct path."""
    check(np.array_equal(nominal, fields["nominal"]), "Changed Direct coordinates")
    adjusted = fields["adjusted"]
    gap, status = check_path.actuator.validate_plan(fields, "late", history, nominal, adjusted, coeff, {}, limit)
    log, cache, exposure = {"actuator": gap}, {}, {}
    for key in choices:
        result = fields["plan_"+key]
        if key in ("actuator", "direct"):
            base = adjusted if key == "actuator" else nominal
            check(np.array_equal(result, base), "Different actuator or nominal plan")
            exposure[key] = status if key == "actuator" else None
            continue
        reader = "ring" if key in ("opposite", "reverse") else key
        if reader not in cache:
            cache[reader], log[reader] = check_path.derivatives(reader, fields, history, params, limit,
                                                                coeff["boundary"])
        row = cache[reader]
        delta = row["command"]
        if key == "opposite":
            delta = -delta
        elif key == "reverse":
            delta = np.concatenate((delta[:, :20][:, ::-1], delta[:, 20:]), axis=1)
        difference = check_path.verify_sum(result, nominal, nominal, delta, limit)
        exposure[key] = dict(visible=row["valid"], clipped=row["enabled"] & (row["factor"] < 1.),
                             peak=float(difference.max(initial=0.)), change=result.astype(float)-nominal)
    return exposure, log


def cell(model, processor, networks, archive, pool, spec: dict, old: dict, case: dict, key: str,
         params: dict, coeff: dict) -> tuple:
    w, draw = case["weight"], case["draw"]
    source = spec["inputs"][str(draw)]
    check(key == OLD.name(w, draw) and case["origins"] == source["starts"] and w in spec["weights"]
          and set(case["prefixes"]) == set(run.PREFIXES) and set(case["arms"]) == set(run.ARMS),
          "Incomplete paired trial")
    x, goal, private, previous = check_path.replay.reconstruct(archive, source["starts"])
    scale = OLD.scaler(source, old)
    stats = np.stack([scale.mean_, scale.scale_])
    limit = float(np.sqrt(np.square(stats[1]).mean()))
    check(case["scale"] == stats.tolist() and case["limit"] == limit
          and digest(previous) == source["initial_history_sha256"], "Different scale or initial history")
    folder = run.CACHE/spec["group"]/key
    first = fit.retrieve(folder/"initial.npz", case["first"])
    nominal, err = check_path.actuator.vision.verify(model, processor, scale, x, goal, previous,
        case["call"], first, networks.actuator.readers, ("late",))
    exposure, archive_errors = plans(first, previous, nominal, run.PREFIXES, limit, params, coeff)
    values = {}
    checks = dict(primary=archive_errors, initial_masks=err, replans={})
    reset = None
    counts = {}
    for prefix, receipt in case["prefixes"].items():
        calls = receipt["calls"]
        after = fit.retrieve(folder/("after_"+prefix+".npz"), receipt["arrays"])
        slots = after["slots"]
        if reset is None:
            reset = after["prefix"][:2]
        check(calls[0] == case["call"] and len(calls) == 1 + bool(len(slots))
              and np.array_equal(reset, after["prefix"][:2]), "Different physical opening")
        issued = first["plan_"+prefix]
        arms = {k: mode for k, (p, mode) in run.ARMS.items() if p == prefix}
        measured, late = None, {}
        for arm, method in arms.items():
            v = values[arm] = fit.retrieve(folder/(arm+".npz"), case["arms"][arm])
            images, _ = check_path.actuator.delivery(private, draw, pool, issued, after, v)
            if arm == "frozen":
                OLD.check_direct(spec["group"], w, draw, old, calls, first, after, v)
            if len(slots):
                if measured is None:
                    measured = images
                    history = issued[slots, -5:].copy()
                    plan, gap = check_path.actuator.vision.verify(model, processor, scale, images, goal[slots],
                        history, calls[1], after, networks.actuator.readers, ("late",))
                    late, report = plans(after, history, plan, tuple(dict.fromkeys(arms.values())), limit,
                                         params, coeff)
                    checks["replans"][prefix] = dict(masks=gap, plans=report)
                check(np.array_equal(images, measured) and np.array_equal(after["plan_"+method], v["plan"]),
                      "Second correction borrowed a different observation or plan")
            a, b = exposure[prefix], late.get(method)
            live = np.arange(25)[None, :] < v["stops"][:, None]
            revised = (np.any(v["plan"] != after["nominal"], axis=2)
                       if len(slots) else np.zeros((0, 25), dtype=bool))
            until_stop = np.arange(25)[None, :] < (v["stops"][slots, None]-25)
            counts[arm] = dict(proposed=int(np.any(issued != nominal, axis=(1, 2)).sum()),
                initial_sent_changed=int((np.any(issued != nominal, axis=2) & live).any(1).sum()),
                initial_missing=int((~a["visible"]).sum()) if a else 0,
                initial_clipped=int(a["clipped"].sum()) if a else 0,
                second_missing=int((~b["visible"]).sum()) if b else 0,
                second_clipped=int(b["clipped"].any(1).sum() if method == "actuator"
                                   else b["clipped"].sum()) if b else 0,
                second_plan_changed=int(revised.any(1).sum()),
                second_sent_changed=int((revised & until_stop).any(1).sum()))
    check(digest(values[LATE]["sent"]) == digest(values["dream_late"]["sent"])
          and case["arms"][LATE] == case["arms"]["dream_late"], "Broken null path control")
    rows = [dict(weight=w, draw=draw, slot=i, source=e, start=t, arms={})
            for i, (e, t) in enumerate(source["starts"])]
    for arm, v in values.items():
        changes = {k: check_path.replay.difference(v, values[k])[0] for k in REFS}
        for i, row in enumerate(rows):
            n = int(v["stops"][i])
            row["arms"][arm] = dict(success=int(v["success"][i]), stop=n,
                issued=digest(v["sent"][i, :n]), first={k: int(at[i]) for k, at in changes.items()})
    checks["counts"] = counts
    return rows, checks


def comparison(method: np.ndarray, baseline: np.ndarray, ids: np.ndarray, n: int) -> dict:
    """Use whole-source signs and resampling, repeated weights on the same draws."""
    diff = np.asarray(method, int) - np.asarray(baseline, int)
    check(diff.shape == (3, len(ids)) and (abs(diff) <= 1).all() and len(ids) % n == 0, "Bad comparison")
    unique, inv = np.unique(ids, return_inverse=True)
    by_source = np.bincount(inv, weights=diff.sum(0)).astype(int)
    estimate = paired.clustered(diff, ids)
    signed = flips(by_source.tolist())
    check(sum(estimate["net"]) == signed["net"] == int(diff.sum()) and len(unique) == signed["origins"],
          "Changed source weighting")
    result = dict(saved=int((diff > 0).sum()), lost=int((diff < 0).sum()), net=int(diff.sum()),
                  effects=estimate, signs=signed, by_draw=diff.reshape(3, -1, n).sum(2).tolist())
    if len(ids) == 2400:
        result["halves"] = [int(block.sum()) for block in np.split(diff, 2, axis=1)]
    return result


def score(rows: list, spec: dict) -> dict:
    data = sorted(rows, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    grid = [(r["weight"], r["draw"], r["slot"], r["source"], r["start"]) for r in data]
    target = [(w, d, i, e, t) for w in sorted(spec["weights"]) for d in sorted(spec["draws"])
              for i, (e, t) in enumerate(spec["inputs"][str(d)]["starts"])]
    check(grid == target and spec["weights"] == list(TRAIN) and all(set(r["arms"]) == set(run.ARMS) for r in data)
          and len(data) == len(TRAIN)*len(spec["draws"])*spec["n"], "Mismatched order or membership")
    ids = np.array([r["source"] for r in data[:len(data)//3]])
    check(len(np.unique(ids)) == spec["origins"], "Wrong number of sources")
    methods = {}
    y = {}
    for name in run.ARMS:
        outputs = [r["arms"][name] for r in data]
        y[name] = np.array([r["success"] for r in outputs], int).reshape(3, -1)
        stops = np.array([r["stop"] for r in outputs], int)
        changes = {}
        for ref in REFS:
            first = np.array([r["first"][ref] for r in outputs])
            other = [r["arms"][ref] for r in data]
            changed = first > 0
            same_first = run.ARMS[name][0] == run.ARMS[ref][0]
            check(np.array_equal(changed, [a["issued"] != b["issued"] for a, b in zip(outputs, other)])
                  and (first <= np.minimum(stops, [b["stop"] for b in other])).all()
                  and (not same_first or (first[changed] > 25).all())
                  and all(d or (a["success"], a["stop"]) == (b["success"], b["stop"])
                          for a, b, d in zip(outputs, other, changed)), "Unexpected action or stop difference")
            changes[ref] = {str(k): int((first == k).sum()) for k in np.unique(first)}
        methods[name] = dict(successes=int(y[name].sum()), by_weight=y[name].sum(1).tolist(),
                             early=int((stops <= 25).sum()), steps=int(stops.sum()), first=changes)
    check(np.array_equal(y["dream_late"], y[LATE]), "Null path success differs")
    versus = {name: {k: comparison(y[name], y[k], ids, spec["n"]) for k in refs} for name, refs in
              [(PRIMARY, tuple(run.ARMS)), *[(k, ("frozen", LATE)) for k in run.ARMS if k != PRIMARY]]}
    interaction = paired.clustered(y[PRIMARY] - y["ring_first"] - y[LATE] + y["frozen"], ids)
    return dict(methods=methods, versus=versus, interaction=interaction,
                short_history=sum(r["start"] < 5 for r in data))


def decision(results: dict) -> dict:
    check(set(results) == {"published", "novel"}, "Missing source group")
    p = {}
    criteria = {}
    for ref in ("frozen", LATE):
        public, supplement = [results[g]["versus"][PRIMARY][ref] for g in ("published", "novel")]
        for g, row in zip(("published", "novel"), (public, supplement)):
            p[g+"_"+ref] = row["signs"]["p"]
        strict = lambda t: min(t["effects"]["net"]) > 0 and t["effects"]["interval"][0] > 0.
        criteria[ref] = dict(repeat=public["net"] > 0 and supplement["net"] > 0 and strict(supplement)
                             and min(supplement["halves"]) > 0, published_strict=strict(public))
    def positive(names):
        return all(group["versus"][PRIMARY][k]["net"] > 0 for group in results.values() for k in names)
    history = positive(("ring_no_dream_late", "ring_reset_late", "ring_swap_late", "last_late"))
    alternatives = positive(("commuting_late", "sum_late", "gru_late", "fifo_late", "path_ring_late",
                             "path_fifo_late", "path_last_late"))
    return dict(holm=paired.holm(p), comparisons=criteria, history_signs=history,
                structure_signs=history and alternatives)

def cross_world(key: str, case: dict, book: dict) -> None:
    w, draw = case["weight"], case["draw"]
    direct = read(OLD.prior.E1/OLD.prior.public_name(w, draw))
    by_prefix = {}
    for arm in run.WORLD:
        file = run.OUT/"upstream"/(key+"-"+arm+".json")
        check(sha(file) == book[file.name], "Changed upstream record")
        r = read(file)
        check((r["weight"], r["eval_seed"], r["model"], r["arm"]) ==
              (w, draw, direct["checkpoint"]["sha256"], arm), "Unpaired World record")
        world.verify_record(r, direct, case)
        first = run.ARMS[arm][0]
        if first in by_prefix:
            world.matching_prefix(r, by_prefix[first])
        by_prefix[first] = r


@torch.inference_mode()
def audit(selection: str, verify: bool, workers: int, pilot: bool) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    gpu = run.e1.bind_gpu()
    check(1 <= workers <= 8 and not (pilot and (selection or verify)), "Bad replay option")
    if not pilot:
        run.bind(selection)
        native_file, world_file = run.OUT/"receipts.json", run.OUT/"world.json"
        sources = dict(native=sha(native_file), world=sha(world_file))
        native, reports = read(native_file), read(world_file)
        earlier = read(OLD.OUT/"receipts.json")
        check(native["selection"] == reports["selection"] == selection and len(reports["cells"]) == 36
              and set(native["cells"]) == set(run.PARENTS), "Unmatched native or upstream receipts")
    _, _, inventory = BASE.observer.study.inputs()
    _, processor = fit.tokens.preprocess()
    coeff = BASE.motion.inputs()["coefficients"]
    training = run.previous.study.records(gpu)
    checks, rows, summary = {}, {}, {}
    with h5py.File(run.CLIPS.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for group in (("pilot",) if pilot else run.PARENTS):
            spec, book = OLD.development() if pilot else OLD.audited(group)
            rows[group], checks[group] = [], {}
            for w in spec["weights"]:
                trained = inventory["weights"][str(w)]
                check(trained["weights"] == spec["checkpoints"][str(w)], "Wrong weight")
                model = fit.checkpoint(w, trained)
                networks = run.previous.networks(w, gpu)
                before = run.previous.hashes(model, networks)
                params = {mode: run.previous.study.parameters(w, mode, training)[1]
                          for mode in run.schedule.cp.od.MODES}
                for draw in spec["draws"]:
                    key = OLD.name(w, draw)
                    path = (run.CACHE if pilot else run.OUT)/group/(key+".json")
                    case = read(path)
                    if not pilot:
                        check(sha(path) == native["cells"][group][key], "Incorrect signed record")
                        run.confirm_reference(case, group, key, earlier["cells"][group])
                        if group == "published":
                            cross_world(key, case, reports["cells"])
                    values, log = cell(model, processor, networks, archive, pool, spec, book[key],
                                       case, key, params, coeff)
                    checks[group][key] = log
                    rows[group].extend(values)
                    print("Rebuilt contact policies", group, key, flush=True)
                check(before == run.previous.hashes(model, networks), "Changed models during replay")
                del model, networks, params
                gc.collect()
                torch.cuda.empty_cache()
            if not pilot:
                check(set(native["cells"][group]) == set(checks[group]), "Wrong panel count")
                summary[group] = score(rows[group], spec)
    if not pilot:
        run.bind(selection)
        check(sources == dict(native=sha(native_file), world=sha(world_file)), "Source changed during verification")
        run.CLIPS.save(OUT, dict(selection=selection, sources=sources, checks=checks, records=rows, summary=summary,
                                decision=decision(summary)), verify)
    print("Verified contact audit pilot" if pilot else "Verified contact audits",
          sum(len(panel) for panel in rows.values()), len(run.ARMS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", default="")
    parser.add_argument("--workers", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    audit(args.selection, args.verify, args.workers, args.pilot)
