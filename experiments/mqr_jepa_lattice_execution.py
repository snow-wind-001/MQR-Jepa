"""Dispatch the frozen causal requests in native PushT. Results never return to the learner."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_motor_lattice as study
from experiments import mqr_jepa_motor_execution as prior

source, sha, save = study.source, study.sha, study.save
OUT, CACHE = study.OUT / "execution", study.CACHE / "execution"
REFERENCE = ("dynamic", "recent", "ema", "pole")
METHODS = (*study.ARMS, *("old_"+k for k in REFERENCE))


def same_groups(groups: dict, old_groups: dict) -> None:
    """An unchanged successes sum does not identify which history each physical branch used."""
    check(groups.keys() == old_groups.keys() and all(groups[p] == old_groups[p] for p in groups),
          "Prior physical branches have different ordered stream assignments")


def catalog(pilot: int) -> tuple:
    """Only the external physical evaluator has access to the earlier decisions and hidden channels."""
    spec = read(study.OUT / "design.json")
    signed = study.prior.verified(study.OUT / "receipts.json")
    checks = study.prior.verified(study.OUT / "checks.json")
    check(spec == study.design(0) and checks["receipt"] == sha(study.OUT / "receipts.json")
          and checks["design"] == signed["design"] == sha(study.OUT / "design.json")
          and spec["streams"].keys() == signed["streams"].keys() == checks["streams"].keys()
          and len(METHODS) == len(set(METHODS)), "Unverified lattice commitments")
    previous, old, recorded, old_groups = prior.catalog(0)
    state = study.prior.verified(prior.OUT / "receipts.json")
    proof = study.prior.verified(prior.OUT / "outcomes.json")
    check(previous == read(prior.OUT / "design.json") and state["design"] == sha(prior.OUT / "design.json")
          and proof["receipt"] == sha(prior.OUT / "receipts.json") and old["streams"] == spec["streams"]
          and old["observations"] == spec["observations"], "Prior motor commitments differ")
    groups = defaultdict(list)
    for label, items in spec["streams"].items():
        for i, pair in enumerate(items):
            groups[tuple(pair)].append((label, i))
    same_groups(groups, old_groups)
    pairs = sorted(groups)
    check(len(pairs) == 144 and sum(map(len, groups.values())) == 180, "Incomplete motor grid")
    if pilot:
        pairs = [next(k for k in pairs if k[1] == "C" and len(groups[k]) == 2)]
    files = [Path(__file__), Path(prior.__file__), Path(source.physical.__file__), Path(source.restricted.__file__),
             ROOT / "analysis/mqr_jepa_motor_lattice_protocol.md", ROOT / "analysis/mqr_jepa_lattice_execution.py",
             ROOT / "analysis/mqr_jepa_motor_observation.py", ROOT / "analysis/mqr_jepa_motor_execution.py",
             ROOT / "analysis/mqr_jepa_predictor_control.py", ROOT / "test_mqr_jepa_lattice_execution.py"]
    config = dict(code={str(p.relative_to(ROOT)): sha(p) for p in files},
                  proof=sha(study.OUT / "checks.json"), prior=sha(prior.OUT / "outcomes.json"),
                  pairs=[list(pair) for pair in pairs], arms=list(METHODS))
    return config, spec, signed, groups, recorded, state


def retrieve(signed: dict, label: str, stage: int) -> tuple:
    path = study.OUT / "events" / label / f"stage{stage}.json"
    item = signed["streams"][label][stage]
    check(sha(path) == item["events"], "Changed response history")
    return source.fit.retrieve(study.CACHE / "native" / label / f"stage{stage}.npz", item["actions"]), read(path)


def dispatch(data: dict, channel: str, choices: list) -> tuple:
    """Share only identical 50-step physical commands at a single common reset."""
    first, slots = data["first"], data["slots"]
    seen, commands, positions = {}, [], []
    lookup = np.empty((len(choices), len(study.ARMS), len(first)), np.int64)
    prefix = source.actuator(first, channel)
    for s, rows in enumerate(choices):
        check(np.array_equal(slots, rows["slots"]), "Different survivor slots")
        for j, name in enumerate(study.ARMS):
            suffix = np.zeros_like(first)
            suffix[slots] = source.suffix(first, slots, rows[name], channel)
            for i, u in enumerate(suffix):
                key = (i, u.tobytes())
                if key not in seen:
                    seen[key] = len(commands)
                    commands.append(np.concatenate((prefix[i], u)))
                    positions.append(i)
                lookup[s, j, i] = seen[key]
    return np.array(positions), np.stack(commands), lookup


def evaluate(args, audit=None) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    design, spec, signed, groups, old, baseline = catalog(args.pilot)
    cache = CACHE / (f"pilot{args.pilot}" if args.pilot else "native")
    report = cache if args.pilot else OUT
    path = report / "receipts.json"
    save(report / "design.json", design, args.verify or audit is not None)
    summary = dict(design=sha(report / "design.json"), records={})
    if audit is not None:
        committed = read(path) if args.pilot else study.prior.verified(path)
        check(committed["design"] == summary["design"], "Different physical design")
        summary["receipt"] = sha(path)
    table = source.base.observer.frames.groups()
    observations = study.prior.verified(source.OUT / "receipts.json")
    with h5py.File(source.clips.SOURCE, "r") as archive, \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for key, channel in design["pairs"]:
            case = key+"-"+channel
            meta = table[key]
            ref = source.OUT / "cells" / (key+".json")
            check(sha(ref) == observations["cells"][key], "Changed physical start record")
            info = read(ref)
            check(source.physical.baseline(key, meta)["starts"] == info["starts"], "Different origins")
            selected = source.restricted.selected(archive, info["starts"])
            visible, _ = study.prior.load(spec, key, channel)
            choices = [retrieve(signed, *k)[0] for k in groups[key, channel]]
            file = cache / (case+".npz")
            if audit is None:
                private = source.physical.camera.inputs(selected, info["starts"])[2]
                record = prior.execute(private, meta["draw"], pool, *dispatch(visible, channel, choices))
                prior.check_nominal(record, visible, info["channels"][channel], channel)
                item = source.fit.retain(file, record, args.verify)
            else:
                record = source.fit.retrieve(file, committed["records"][case])
                item = audit.validate(selected, info, key, channel, meta["draw"], visible, choices, record, pool)
            summary["records"][case] = item
            print("Checked lattice execution", case, flush=True)
    check(design == catalog(args.pilot)[0], "Changed execution inputs")
    if audit is not None:
        check(committed["records"].keys() == summary["records"].keys(), "Incomplete replay")
        if not args.pilot:
            summary.update(audit.complete(spec, signed, groups, committed, old, baseline))
        path = report / "outcomes.json"
    save(path, summary, args.verify)
    if args.verify:
        save(path.with_suffix(".verified.json"), dict(record=sha(path)), False)
    print("Verified lattice execution", len(summary["records"]), len(study.ARMS), flush=True)


if __name__ == "__main__":
    evaluate(source.options())
