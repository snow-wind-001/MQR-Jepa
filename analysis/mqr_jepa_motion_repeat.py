"""Rebuild the public and supplemental PushT motion comparison from commands and images."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motion_control as dev
from analysis.mqr_jepa_contact_repeat import comparison
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_motion_repeat as study

fit, sha, motion, ARMS = study.fit, study.sha, study.motion, study.ARMS


def cell(b: study.Batch, info: dict, archive, pool) -> tuple:
    starts = b.fact["starts"]
    check(info["origins"] == starts and info["scale"] == b.original["scale"] and
          set(info["arms"]) == set(ARMS), "Wrong sources, scale or comparator list")
    src = dev.replay.reconstruct(study.selective.selected(archive, starts), starts)
    scaler = study.old.scaler(b.fact, b.original)
    details, traces, error = {}, {}, {}
    for name in ARMS:
        spec = study.FORECAST.VARIANTS[name]
        reader = dev.Independent(b.readers[spec.trained])
        record = info["arms"][name]
        value = traces[name] = fit.retrieve(b.cache(name), record["arrays"])
        motion.validate(name, value, record["receipt"], traces, info["arms"])
        if name == "frozen":
            study.direct(b, record["receipt"]["calls"], value)
        error[name] = dev.replay.replay(b.model, reader, spec, src, record["receipt"], value,
                                        b.processor, scaler, b.draw, pool)
        check(len(reader.checks) == 1 + bool(len(value["slots"])), "Missed a live solve")
        details[name] = reader.checks
    grid = dict(draw=b.draw, weight=b.weight)
    return dev.records(traces, error, grid, starts), details


def score(data: list, spec: dict) -> dict:
    """Keep matched triplets and all occurrences from the same source in a single cluster."""
    rows = sorted(data, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    expected = [(w, d, i, e, t) for w in TRAIN for d in sorted(spec["draws"])
                for i, (e, t) in enumerate(spec["inputs"][str(d)]["starts"])]
    encoded = [(r["weight"], r["draw"], r["slot"], r["source"], r["start"]) for r in rows]
    check(encoded == expected and all(set(r["arms"]) == set(ARMS) for r in rows), "Incomplete grid")
    n = len(rows) // 3
    groups = np.asarray([r["source"] for r in rows[:n]])
    check(len(np.unique(groups)) == spec["origins"], "Unexpected number of origins")
    y, counts = {}, {}
    for name in ARMS:
        entries = [r["arms"][name] for r in rows]
        v = y[name] = np.asarray([r["success"] for r in entries], int).reshape(3, n)
        stop = np.asarray([r["stop"] for r in entries])
        check(np.isin(v, (0, 1)).all() and (stop >= 1).all() and (stop <= 50).all()
              and np.all((v.ravel() == 1) | (stop == 50)), "Unrecognized hit or stop")
        early = int((stop <= 25).sum())
        changes = {}
        for comparator, suffix in (("frozen", ""), ("ring", "_to_primary")):
            t = np.asarray([r["first"+suffix] for r in entries])
            a = np.asarray([r["peak"+suffix] for r in entries])
            b = [r["arms"][comparator] for r in rows]
            check(np.array_equal(t > 0, a > 0.) and
                  all(0 <= step <= min(l["stop"], r["stop"]) and (step > 0) == (l["issued"] != r["issued"])
                      and (step or (l["success"], l["stop"]) == (r["success"], r["stop"]))
                      for step, l, r in zip(t, entries, b, strict=True)), "Unexplained change")
            changes[comparator] = dict(changed=int((t > 0).sum()), above=int((a > 1.e-4).sum()),
                                       first=np.bincount(t, minlength=51).tolist())
        counts[name] = dict(success=int(v.sum()), by_weight=v.sum(1).tolist(), early=early, sent=int(stop.sum()),
                            actions=changes, budget=dev.budget(name, len(rows), len(rows)-early))
    check(counts["ring_off"]["actions"]["frozen"]["changed"] == 0, "Disable failed")
    contrasts = {k: comparison(y[study.PRIMARY], v, groups, spec["n"]) for k, v in y.items()}
    interaction = (y["ring"] - y["plain_ring"]) - (y["gru"] - y["plain_gru"])
    return dict(counts=counts, primary_minus=contrasts, content=dev.paired.clustered(interaction, groups))


def results(all_rows: dict, specs: dict) -> dict:
    check(set(all_rows) == set(specs) == set(study.old.PARENTS), "Missing repetition")
    full = {k: score(v, specs[k]) for k, v in all_rows.items()}
    comparisons = {k: v["primary_minus"] for k, v in full.items()}
    family = {p+"/"+k: report[k]["signs"]["p"] for p, report in comparisons.items()
              for k in motion.COMPARISONS}
    repeat = {}
    for k in ARMS:
        a, b = [comparisons[p][k] for p in ("published", "novel")]
        repeat[k] = (a["net"] > 0 and b["net"] > 0 and b["effects"]["interval"][0] > 0. and
                     min(b["effects"]["net"]) > 0 and min(b["halves"]) > 0)
    history = all(repeat[k] for k in ("frozen", "ring_reset", "ring_swap", "ring_current", "instant", "last"))
    structure = history and all(repeat[k] for k in ("plane", "linear", "gru", "sum"))
    return dict(summary=full, holm=dev.paired.holm(family), repeat=repeat, history=history, structure=structure)


@torch.inference_mode()
def audit(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    root = study.CACHE/"pilot" if args.pilot else study.OUT
    records = {k: study.submission(root, k, args.selection, args.pilot) for k in ("native", "world")}
    logs = {k: sha(root/(k+".json")) for k in records}
    rows, specs, detail, upstream = {}, {}, {}, {}
    with h5py.File(study.clips.SOURCE, "r", swmr=True) as f, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for b in study.batches(args.selection, args.pilot, False):
            group = b.spec["group"]
            check(sha(b.record) == records["native"][b.key] and b.key not in detail, "Changed cell")
            data = read(b.record)
            if group != "novel":
                for arm in study.UPSTREAM:
                    key = b.key+"/"+arm
                    upstream[key] = sha(b.upstream(arm))
                    check(upstream[key] == records["world"][key], "Different upstream control")
                    study.compare_world(b, arm, read(b.upstream(arm)), data)
            current, detail[b.key] = cell(b, data, f, pool)
            rows.setdefault(group, []).extend(current)
            specs[group] = b.spec
            print("Rebuilt motion repeat", b.key, flush=True)
            del b
    check(set(detail) == set(records["native"]) and upstream == records["world"] and
          all(sha(root/(k+".json")) == value for k, value in logs.items()), "Missing or altered execution")
    if not args.pilot:
        path = root/"outcomes.json"
        study.clips.save(path, dict(selection=args.selection, logs=logs, records=rows, checks=detail,
                                    **results(rows, specs)), args.verify)
        if args.verify:
            study.clips.save(root/"outcomes.verified.json", dict(record=sha(path)), False)
    print("Verified independent motion repeat", len(detail), len(upstream), flush=True)


if __name__ == "__main__":
    audit(study.options(audit=True))
