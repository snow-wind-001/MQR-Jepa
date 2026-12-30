"""Reconstruct calibrated physical controls independently, retaining both versions of every prefix."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_rgb_control as earlier
from analysis import mqr_jepa_rgb_reprojection as projection
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_rgb_bn_control as run

old, physical, storage = run.old, run.physical, run.storage
motion, replay, sha = earlier.motion, earlier.replay, run.sha
PAIRS = (("p", "base"), ("cross", "z"), ("both", "z"), ("both", "cross"))


def causal(x: dict, arms: dict) -> None:
    """Changing only P can first affect block two, including on a common live image."""
    run.same_inputs(arms)
    check(set(x) == set(arms), "Missing traces")
    earlier.temporal(run.subset(x, "both"), run.subset(arms, "both"))
    for name in run.NAMES:
        for changed, ref in PAIRS:
            a, b = (mode + "_" + name for mode in (changed, ref))
            left, right = x[a], x[b]
            check(np.array_equal(left["first"][:, 0], right["first"][:, 0])
                  and np.array_equal(left["prefix"][:7], right["prefix"][:7]),
                  "Predictor modified actions before its first call")
            c, d = (arms[q]["receipt"]["calls"] for q in (a, b))
            if (len(c) == len(d) == 2 and np.array_equal(left["slots"], right["slots"])
                    and c[1]["inputs"] == d[1]["inputs"]):
                check(np.array_equal(left["second"][:, 0], right["second"][:, 0]),
                      "Same replan input gave different first actions")


def pair_rows(x: dict, errors: dict, k: str, base: str) -> list:
    current = x[k]
    first, peak, _ = replay.difference(current, x[base])
    return [dict(success=int(current["success"][i]), stop=int(n), first=int(first[i]), peak=float(peak[i]),
                 issued=digest(current["sent"][i, :n]), final_error=errors[k][i].tolist())
            for i, n in enumerate(current["stops"])]


def summarize(cells: dict, name: str) -> dict:
    """Four paired shifts with respect to the reproduced zero-change controls."""
    ordered = sorted(cells, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    check(len(ordered) == 1800, "Incomplete scoring panel")

    def field(k, variable):
        return np.asarray([r["bn"][name][k][variable] for r in ordered]).reshape(3, -1)

    base = field("base", "success")
    result = {}
    for mode in run.cal.bn.MODES:
        success, stop = field(mode, "success"), field(mode, "stop")
        n = int((stop > 25).sum())
        first = field(mode, "first")
        check(np.array_equal(first > 0, field("base", "issued") != field(mode, "issued")),
              "Wrong issued command change")
        if mode == "p":
            check(((first > 5) | (first == 0)).all(), "Noncausal normalization effect")
        result[mode] = dict(success=int(success.sum()), weights=success.sum(1).tolist(),
            early=int(((stop <= 25) & (success == 1)).sum()), replan=n, steps=int(stop.sum()),
            final_error=np.mean([r["bn"][name][mode]["final_error"] for r in ordered], axis=0).tolist(),
            budget=earlier.budget(name, len(ordered), n),
            versus_base=earlier.compare(success-base, first, field(mode, "peak")))
    return result


def evaluate(groups: dict) -> tuple:
    result, tests = {}, {}
    for panel, items in groups.items():
        summary = earlier.score(items)
        measures = {name: summarize(items, name) for name in run.NAMES}
        for name in run.NAMES:
            main = summary["counts"][name]
            matched = measures[name]["both"]
            check(all(matched[k] == main[k] for k in ("success", "weights", "early", "replan", "steps")),
                  "Mismatched joint normalization counts")
            tests[f"{panel}/both-base/{name}"] = matched["versus_base"]["signs"]["p"]
        tests.update({f"{panel}/primary/{k}": summary["primary_minus"][k]["signs"]["p"] for k in earlier.MAIN})
        result[panel] = dict(both=summary, within=measures)
    check(len(tests) == 16, "Incomplete pre-specified comparison family")
    return result, motion.paired.holm(tests)


def reconstruct(args, cache: Path, receipt: dict, table: dict, stats: np.ndarray, specs: dict,
                networks: Callable, consume: Callable, label: str) -> tuple:
    """Replay private simulator state and re-solve from this policy's real t25 observations."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    subsets = old.groups(table, args.pilot)
    check(set(receipt["cells"]) == {k for keys in subsets.values() for k in keys}, "Changed control cells")
    scale = run.motion.cached.restore(stats, digest(stats))
    _, processor = storage.tokens.preprocess()
    records = {k: [] for k in physical.PANELS}
    detail = {}
    with h5py.File(run.fit.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for w, keys in subsets.items():
            sources, traces, errors = {}, {}, {}
            for key in keys:
                cell = receipt["cells"][key]
                starts = physical.baseline(key, table[key])["starts"]
                check(cell["weight"] == w and cell["origins"] == starts and set(cell["arms"]) == set(specs),
                      "Wrong initial draw, weight or method")
                sources[key] = replay.reconstruct(old.restricted.selected(archive, starts), starts)
                traces[key], errors[key], detail[key] = {}, {}, {}
            for name, model, net in networks(w):
                for key in keys:
                    entry = receipt["cells"][key]["arms"][name]
                    item = storage.retrieve(cache / key / (name + ".npz"), entry["arrays"])
                    adapter = motion.Independent(net)
                    error = replay.replay(model, adapter, specs[name], sources[key], entry["receipt"],
                                          item, processor, scale, table[key]["draw"], pool)
                    check(len(adapter.checks) == 1 + bool(len(item["slots"])) and name not in traces[key],
                          "Missing replan or duplicate policy")
                    detail[key][name] = adapter.checks
                    traces[key][name], errors[key][name] = item, error
                    del adapter
                    print("Rebuilt", label, key, name, flush=True)
                del model, net
            for key in keys:
                cell = receipt["cells"][key]
                check(traces[key].keys() == cell["arms"].keys(), "Incomplete replay")
                records[table[key]["panel"]].extend(consume(key, cell, table[key]["draw"], traces[key], errors[key]))
            del sources, traces, errors
    if not args.pilot:
        check(len({v["source"] for group in records.values() for v in group}) == 1200, "Source reused")
    return records, detail


@torch.inference_mode()
def audit(args) -> None:
    gpu = run.fit.bind()
    cache, out = run.folders(args.pilot)
    plan, _ = run.old_read.registered(gpu)
    history, cal, book = run.previous(), run.cal.approved(gpu), run.old_read.trained(gpu)
    get = read if args.pilot else run.old_read.verified
    receipt = get(out / "receipts.json")
    table = run.motion.frames.groups()
    spec = run.design(gpu, table, plan)
    check(read(out / "design.json") == spec and receipt["design"] == sha(out / "design.json"),
          "Changed BN control design")
    stats = old.scale_stats(plan["normalization"])

    def consume(key, cell, draw, x, errors):
        causal(x, cell["arms"])
        current = run.subset(cell["arms"], "base")
        for name, entry in current.items():
            check(entry == history[key]["arms"][name], "Different uncalibrated trajectory")
            storage.retrieve(old.folders(False)[0] / key / (name + ".npz"), entry["arrays"])
        rows = earlier.rows(cell["weight"], draw, cell["origins"], run.subset(x, "both"),
                            run.subset(errors, "both"))
        for r in rows:
            r["bn"] = {name: {} for name in run.NAMES}
        for name in run.NAMES:
            for mode in run.cal.bn.MODES:
                values = pair_rows(x, errors, mode + "_" + name, "base_" + name)
                for r, data in zip(rows, values, strict=True):
                    r["bn"][name][mode] = data
        return rows

    records, checks = reconstruct(args, cache, receipt, table, stats, run.SPECS,
        lambda w: run.models(w, book, cal, projection.buffers), consume, "calibrated control")
    check(receipt == get(out / "receipts.json") and cal == run.cal.approved(gpu)
          and spec == run.design(gpu, run.motion.frames.groups(), plan)
          and book == run.old_read.trained(gpu) and history == run.previous(), "Changed replay inputs")
    if not args.pilot:
        summary, holm = evaluate(records)
        result = dict(receipt=sha(out / "receipts.json"), records=records, summary=summary, holm=holm, checks=checks)
        run.old_read.seal(out / "outcomes.json", result, args.verify)
    print("Verified BN control replays", len(checks), len(run.GRID), flush=True)


if __name__ == "__main__":
    audit(run.motion.launch(__doc__))
