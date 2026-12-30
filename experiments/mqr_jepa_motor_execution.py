"""Physically execute sealed online requests in PushT with native first-hit stopping."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_motor_memory as study

source, sha, save = study.source, study.sha, study.save
OUT, CACHE = source.OUT / "execution", source.CACHE / "execution"


def catalog(pilot: int) -> tuple:
    """Seal both observations and decisions before opening the environment."""
    spec = read(study.OUT / "design.json")
    signed = study.verified(study.OUT / "receipts.json")
    checks = study.verified(study.OUT / "checks.json")
    check(spec == study.design(0) and checks["receipt"] == sha(study.OUT / "receipts.json")
          and checks["design"] == signed["design"] == sha(study.OUT / "design.json")
          and spec["streams"].keys() == signed["streams"].keys() == checks["streams"].keys(),
          "Incomplete controller audit")
    groups = defaultdict(list)
    for stream, sequence in spec["streams"].items():
        for t, (key, channel) in enumerate(sequence):
            groups[key, channel].append((stream, t))
    pairs = sorted(groups)
    check(len(pairs) == 144 and sum(map(len, groups.values())) == 180, "Incomplete physical grid")
    if pilot:
        pairs = [next(i for i in pairs if i[1] == "C" and len(groups[i]) == 2)]
    files = [Path(__file__), Path(source.physical.__file__), Path(source.restricted.__file__),
             ROOT / "analysis/mqr_jepa_motor_execution_protocol.md",
             ROOT / "analysis/mqr_jepa_motor_execution.py", ROOT / "analysis/mqr_jepa_motor_observation.py",
             ROOT / "analysis/mqr_jepa_predictor_control.py", ROOT / "test_mqr_jepa_motor_execution.py"]
    config = dict(code={str(p.relative_to(ROOT)): sha(p) for p in files},
                  proof=sha(study.OUT / "checks.json"), pairs=[list(k) for k in pairs], arms=spec["arms"])
    return config, spec, signed, groups


def plans(signed: dict, stream: str, t: int) -> tuple:
    path = study.OUT / "events" / stream / f"stage{t}.json"
    case = signed["streams"][stream][t]
    check(case["events"] == sha(path), "Stale adaptation")
    values = source.fit.retrieve(study.CACHE / "native" / stream / f"stage{t}.npz", case["actions"])
    return values, read(path)


def dispatch(visible: dict, channel: str, choices: list) -> tuple:
    """Map each (stream, method, start) to an exact physical command sequence."""
    first = visible["first"]
    prefix = source.actuator(first, channel)
    slots = visible["slots"]
    indices, actions, positions, seen = [], [], [], {}
    for submitted in choices:
        check(np.array_equal(slots, submitted["slots"]), "Wrong survivor set")
        for arm in study.ARMS:
            response = source.suffix(first, slots, submitted[arm], channel)
            suffix = np.zeros_like(prefix)
            suffix[slots] = response
            mapping = []
            for i, row in enumerate(suffix):
                key = (i, row.tobytes())
                if key not in seen:
                    seen[key] = len(actions)
                    actions.append(np.concatenate([prefix[i], row]))
                    positions.append(i)
                mapping.append(seen[key])
            indices.append(mapping)
    return np.asarray(positions), np.stack(actions), np.asarray(indices).reshape(len(choices), len(study.ARMS), -1)


def execute(private: list, draw: int, pool, positions: np.ndarray, commands: np.ndarray,
            lookup: np.ndarray) -> dict:
    """Full native rollouts. Only bit-identical complete plans at the same reset are shared."""
    tasks = [(private[i], draw+int(i), u) for i, u in zip(positions, commands, strict=True)]
    result = list(pool.map(source.physical.simulate, tasks, chunksize=5))
    stops, hit, paths, images = zip(*result, strict=True)
    check(all(im is None for im in images), "Unrequested extra image")
    sent = commands.copy()
    sent[np.arange(50) >= np.asarray(stops)[:, None]] = 0.
    return dict(index=positions, lookup=lookup, trajectory=np.stack(paths), stops=np.asarray(stops),
                success=np.asarray(hit, dtype=np.bool_), sent=sent)


def check_nominal(record: dict, visible: dict, entry: dict, channel: str) -> None:
    for index, arm in enumerate(("direct", "late")):
        use = record["lookup"][0, index]
        arrays = {k: record[k][use] for k in ("stops", "success", "sent")}
        arrays["final"] = record["trajectory"][use, -1]
        arrays["plan"] = source.suffix(visible["first"], visible["slots"], visible[arm], channel)
        check({k: digest(v) for k, v in arrays.items()} == entry["arms"][arm], "Direct or L did not reproduce")


def root(pilot: int) -> tuple:
    folder = CACHE / (f"pilot{pilot}" if pilot else "native")
    return (folder if pilot else OUT), folder


def evaluate(args, audit=None) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    design, spec, signed, groups = catalog(args.pilot)
    report, cache = root(args.pilot)
    save(report / "design.json", design, args.verify or audit is not None)
    table = source.base.observer.frames.groups()
    receipts = study.verified(source.OUT / "receipts.json")
    summary = dict(design=sha(report / "design.json"), records={})
    path = report / "receipts.json"
    if audit is not None:
        committed = read(path) if args.pilot else study.verified(path)
        check(committed["design"] == summary["design"], "Missing sealed executions")
        summary["receipt"] = sha(path)
    with h5py.File(source.clips.SOURCE, "r") as archive, \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for key, channel in design["pairs"]:
            case = key + "-" + channel
            meta = table[key]
            obs = source.OUT / "cells" / (key + ".json")
            check(sha(obs) == receipts["cells"][key], "Different origin record")
            info = read(obs)
            original = source.physical.baseline(key, meta)
            check(info["starts"] == original["starts"], "Different origin")
            selected = source.restricted.selected(archive, info["starts"])
            visible, _ = study.load(spec, key, channel)
            items = groups[key, channel]
            choices = [plans(signed, label, t)[0] for label, t in items]
            f = cache / (case + ".npz")
            if audit is None:
                private = source.physical.camera.inputs(selected, info["starts"])[2]
                pos, u, lookup = dispatch(visible, channel, choices)
                values = execute(private, meta["draw"], pool, pos, u, lookup)
                check_nominal(values, visible, info["channels"][channel], channel)
                result = source.fit.retain(f, values, args.verify)
            else:
                values = source.fit.retrieve(f, committed["records"][case])
                result = audit.validate(selected, info, key, channel, meta["draw"], visible, choices, values, pool)
            summary["records"][case] = result
            print("Checked motor execution", case, flush=True)
    check(design == catalog(args.pilot)[0], "Stale execution conditions")
    if audit is not None:
        check(list(sorted(committed["records"])) == list(sorted(summary["records"])), "Incomplete replay")
        if not args.pilot:
            summary.update(audit.complete(spec, signed, groups, committed))
        path = report / "outcomes.json"
    save(path, summary, args.verify)
    if args.verify:
        save(path.with_suffix(".verified.json"), dict(record=sha(path)), False)
    print("Verified motor execution", len(summary["records"]), len(study.ARMS), flush=True)


if __name__ == "__main__":
    evaluate(source.options())
