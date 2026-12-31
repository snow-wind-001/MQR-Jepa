"""Compare the one-trajectory execution with the audited branches and independent restart replay."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_frame_controller as replay
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_frame_live as run

trial, src, sha = run.trial, run.src, run.sha
plan = trial.run.plan
FIELDS = (*run.finish.FIELDS, "frames", "success", "stop")


def compare(label: str, observed: dict, expected: dict) -> None:
    check(isinstance(observed, dict) and observed.keys() == expected.keys(), f"{label} fields")
    for key, value in expected.items():
        check(observed[key] == value, f"{label} differs at {key}")


def signatures(values: dict) -> dict:
    return {name: digest(v) for name, v in values.items()}


def after(rule: dict, result: dict) -> dict:
    """Check the final rule as well as the rule read at the start of the next batch."""
    current = trial.memory.Admission(**rule)
    j = current.depth
    v, b = result["visual"], result["brier"]
    check(len(v) == len(b) == current.allocated, "Missing current or candidate errors")
    dv = v[j-1] - v[j] if current.shadow else 0.
    db = b[j-1] - b[j] if current.shadow else 0.
    check(current.observe(result["used"], dv, db) == result["event"] and
          current.depth == result["next_depth"] and current.allocated == result["allocated"],
          "Unexpected admission")
    return asdict(current)


def boundaries(receipts: list, first: dict, slots: np.ndarray, selected: dict) -> None:
    """Reconstruct the raw simulator call stream without relying on the production logger."""
    active = {slot: j for j, slot in enumerate(slots)}
    check(len(receipts) == len(first["stop"]), "Missing physical slot")
    for i, receipt in enumerate(receipts):
        stop = int(first["stop"][i, 0])
        hit = bool(first["success"][i, 0])
        u = first["sent"][i, 0, :stop]
        if i in active:
            j = active[i]
            check(not hit and stop == 25, "Unexpected second physical stage")
            stop = int(selected["stop"][j])
            hit = bool(selected["success"][j])
            u = np.concatenate((u, selected["sent"][j, :stop-25]))
        check((hit or stop == 50) and len(u) == stop and receipt ==
              dict(resets=1, steps=stop, hit=hit, issued=digest(u)), "Unaccounted simulator call")


def audit_batch(row: dict, log: dict, restored: dict, key: str, data, initial: tuple, cache: Path) -> dict:
    for name in ("state", "rule", "first", "event", "next"):
        compare(name, row[name], log[name])
    compare("post-feedback state", row["rule_after"], after(row["rule"], row["event"]))
    compare("decision", row["second"], {k: log["second"][k] for k in trial.memory.Plans._fields})
    check(row["batch"] == row["rule"]["batches"] == restored["batch"] and
          row["label"] == log["label"] and row["commands"] == restored["commands"]
          and restored["chosen"] == log["second"]["action"], "Different decision or label")
    inputs = data.first["batches"][key]
    x = src.load(data.inputs, key, inputs)
    first = dict(start=x["start"], goal=x["goal"], path=x["paths"][:, 0],
                 blocks=x["requests"][:, 0], history=x["history"])
    compare("first nominal", row["start"]["fields"], signatures(first))
    compare("first camera", dict(pixels=row["start"]["pixels"], target=row["start"]["target"],
                                  **row["start"]["log"]), inputs["log"])
    check(row["prefix"] == digest(x["commands"][:, 0]), "Changed first command queue")
    folder, report = initial
    start = plan.get(folder/(key+".npz"), report["batches"][key]["arrays"], (*FIELDS, "restored", "origin"))
    compare("reset", row["restored"], signatures({k: start[k] for k in ("restored", "origin")}))
    compare("prefix physics", row["physical"], signatures({k: start[k][:, 0] for k in FIELDS}))
    steps = start["stop"][:, 0]
    slots = replay.eligible(start["success"][:, 0], steps)
    num = len(slots)
    late = data.last["batches"][key]
    info = late["logs"][5]
    check(row["slots"] == info["slots"] == slots.tolist() and restored["live"] == num == log["event"]["used"]
          and restored["starts"] == len(steps) and restored["first"] == int(steps.sum()), "Wrong survivor set")
    selected = {}
    if not num:
        check(row["again"] is None and row["continuation"] == {} and not restored["second"]
              and row["label"] == digest(np.empty(0, bool)), "Issued commands after success")
    else:
        c = row["again"]
        y = plan.get(data.proposals/(key+".npz"), late["arrays"], ("start", "target", "paths", "requests"))
        second = dict(start=y["start"][slots, 5], goal=y["target"][slots, 5], path=y["paths"][slots, 5],
                      blocks=y["requests"][slots, 5], history=start["sent"][slots, 0, -5:])
        compare("second nominal", c["fields"], signatures(second))
        compare("second camera", dict(slots=slots.tolist(), observed=c["pixels"],
                                      history=c["fields"]["history"], **c["log"]), info)
        check(c["target"] == digest_target(data, key, slots), "Second target image mismatch")
        chosen = trial.fit.retrieve(cache/key/"grow-second.npz", log["second"])["action"]
        check(chosen.shape == (num,) and ((chosen >= 0) & (chosen < 5)).all(), "Unknown continuation")
        full = plan.get(data.cache/(key+".npz"), data.physical["batches"][key]["arrays"], FIELDS)
        selected = {k: full[k][slots, 5+chosen] for k in FIELDS}
        compare("second physics", row["continuation"], signatures(selected))
        check(digest(selected["success"]) == row["label"] and
              int((selected["stop"]-25).sum()) == restored["second"], "Incorrect selected feedback")
    boundaries(row["boundary"], start, slots, selected)
    return dict(starts=len(steps), continued=num, commands=restored["first"]+restored["second"])


def digest_target(data, key: str, slots: np.ndarray) -> str:
    s = data.sources[key]
    return digest(src.visible(data.archive, data.cfg["origins"][s], len(data.cfg["scale"][0]))[1][slots])


def check_all(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from types import SimpleNamespace

    config = run.parent(args)
    root = run.root(args)
    recorded = read(root/"native.json")
    folder, cache, source = replay.audit.binding(config)
    raw = folder/("controller1" if args.pilot else "controller")/"replay.json"
    restart = read(raw)
    check(read(raw.with_suffix(".verified.json")) == dict(record=sha(raw)) and
          recorded["gpu"] == restart["gpu"] == read(folder/"design.json")["gpu"] and
          recorded["files"] == run.files(args), "Unknown deployment or restart")
    check(all(sha(ROOT/p) == h for p, h in restart["provenance"].items()), "Changed reference code")
    if not args.pilot:
        for f in (root/"native.json", folder/"audit.json"):
            check(read(f.with_suffix(".verified.json")) == dict(record=sha(f)), "Missing full validation")
    trained, weights_path, report, _, inputs = trial.parents(config)
    request_files = [src.roots(args.task, config.pilot)[0]/"design.json", trained/"design.json",
                     trained/"fit.json"]
    for seed, item in report["models"]["ring"].items():
        request_files.append(weights_path/"ring"/seed/(item["selected"]+".npz"))
    if not config.pilot:
        request_files.append(trained/"fit.verified.json")
    check(recorded["opened"] == sorted(str(p.relative_to(ROOT)) for p in request_files),
          "Unexpected access to registered study files")
    _, _, _, _, physical, record = plan.context(config)
    weights = [str(w) for w in TRAIN if trial.paths(inputs, config.pilot, w)]
    check(set(weights) == set(source["logs"]) == set(restart["streams"]) == set(recorded["streams"]),
          "Missing independent stream")
    rows = {}
    with h5py.File(src.HOME/"datasets"/(src.TASKS[args.task]+".h5"), "r", swmr=True) as archive:
        data = SimpleNamespace(**inputs._asdict(), archive=archive,
                               sources={k: s for k, _, s in src.batches(bool(args.pilot))})
        for w in weights:
            block = recorded["streams"][w]
            path = src.HOME/"checkpoints"/src.e1.checkpoint(src.HOME, args.task, int(w))
            check(block["identity"] == sha(path)+"/local/"+sha(trained/"fit.json"), "Unbound visual encoder")
            keys = trial.paths(inputs, config.pilot, int(w))
            check(keys == sorted(block["batches"]) == sorted(restart["streams"][w])
                  and len(keys) == (1 if args.pilot else 16), "Incomplete ordered stream")
            previous = None
            rows[w] = {}
            for index, key in enumerate(keys):
                row = block["batches"][key]
                check(row["batch"] == index and (previous is None or
                      (previous["rule_after"] == row["rule"] and previous["next"] == row["state"])),
                      "Discontinuous online statistics")
                rows[w][key] = audit_batch(row, source["logs"][w][key]["grow"], restart["streams"][w][key],
                                            key, data, (physical, record), cache)
                previous = row
                print("Rebuilt native control", args.task, w, key, flush=True)
    check(recorded["files"] == run.files(args), "Changed controller on disk")
    trial.sim.write(root/"audit.json", dict(native=sha(root/"native.json"), replay=sha(raw),
                                              reference=sha(folder/"submitted.json"), streams=rows), args.verify)
    print("Verified uninterrupted control", args.task, len(rows), flush=True)


if __name__ == "__main__":
    check_all(trial.run.direction.options(__doc__))
