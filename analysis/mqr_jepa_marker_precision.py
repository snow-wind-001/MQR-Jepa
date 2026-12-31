"""Bytewise comparison of compact memory outputs with signed 16-row requests and prefixes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_marker_state import bytes_used
from experiments import mqr_jepa_marker_precision as run

base, sha, MODES = run.base, run.sha, run.MODES
FIELDS = ("command", "eligible", "predicted", "gain", "wanted", "weights", "uncapped")


def compare(left: np.ndarray, right: np.ndarray) -> dict:
    """Count different scalars, not different bytes. Signed zeros count as different."""
    check(left.dtype == right.dtype and left.shape == right.shape and left.ndim >= 1
          and len(left) and left.dtype.kind in "fb" and np.isfinite(left).all()
          and np.isfinite(right).all(), "Incomparable arrays")
    unsigned = np.dtype("u"+str(left.dtype.itemsize))
    diff = left.view(unsigned) != right.view(unsigned)
    return dict(elements=int(diff.size), different=int(diff.sum()),
                rows=int(diff.reshape(len(left), -1).any(1).sum()),
                max_abs=float(np.abs(left.astype(float)-right).max(initial=0.0)),
                exact_batches=int(not diff.any()), batches=1)


def add(total: dict, current: dict) -> None:
    for key, value in current.items():
        previous = total.get(key, 0)
        total[key] = max(previous, value) if key == "max_abs" else previous + value


def summary(totals: dict) -> dict:
    """No positive equivalence claim for a task without any second plan."""
    if not totals:
        return dict(exact_commands=None, exact_fields=None)
    check(set(totals) == {*FIELDS, "key", "queue", "subset_read", "all_read"}, "Missing diagnostics")
    commands = all(totals[k]["different"] == 0 for k in ("command", "eligible", "queue"))
    return dict(exact_commands=commands, exact_fields=commands and all(
        totals[k]["different"] == 0 for k in FIELDS))


def inspect(data: dict, memory: dict, old: dict, first: np.ndarray,
            stop: np.ndarray, scale: np.ndarray) -> dict:
    """Reconstruct active time-major slots independently of the adapter."""
    n, _, width = first.shape
    slots = np.flatnonzero(old["live"])
    m = len(slots)
    check(np.array_equal(slots, data["slots"]) and np.array_equal(stop, data["stop"])
          and set(memory) == set(MODES) and np.all((stop >= 1) & (stop <= 25))
          and np.all(stop[slots] == 25), "Different membership or stop")
    prefix = first.transpose(1, 0, 2)[np.arange(25)[:, None] < stop]
    columns = {"slots", "stop"}
    evidence = {}
    if m:
        columns.update(("events_all", "events_subset"))
        evidence["events"] = compare(data["events_all"], data["events_subset"])
    for mode in MODES:
        a, b = bytes_used("compact", mode, n, m, scale)
        columns.add(mode+"_prefix")
        check(digest(data[mode+"_prefix"]) == digest(prefix) and sum(memory[mode]["first"].values()) == a
              and memory[mode]["first"]["first_path"] == 0, "Different first command or stored prefix")
        if not m:
            check(set(memory[mode]) == {"first"}, "Phantom replan")
            continue
        z = {k: data[mode+"_"+k] for k in (*FIELDS, "key_all", "key_subset", "queue",
                                           "subset_read", "all_read")}
        columns.update(mode+"_"+k for k in z)
        j = base.policy.net.MODES.index(mode)
        check(z["command"].shape == (m, 25, width) and z["command"].dtype == np.float32
              and digest(z["command"]) == digest(z["queue"]) and sum(memory[mode]["second"].values()) == b
              and memory[mode]["second"]["key"] == 0, "Different FIFO or retained key")
        record = {k: compare(z[k], old[k][:, j]) for k in FIELDS}
        record.update(key=compare(z["key_all"], z["key_subset"]),
                      queue=compare(z["queue"], old["command"][:, j]),
                      subset_read=compare(z["subset_read"], old["weights"][:, j]),
                      all_read=compare(z["all_read"], z["weights"]))
        evidence[mode] = record
    check(set(data) == columns, "Unexpected compact data")
    return evidence


def audit(args: argparse.Namespace) -> None:
    cfg = run.design(args)
    folder = run.OUT / args.task
    entries = read(folder / "submitted.json")
    check(read(folder / "design.json") == cfg and entries["source"] == sha(folder / "design.json")
          and read(folder / "submitted.verified.json") == dict(record=sha(folder / "submitted.json")),
          "Missing diagnostic repeat or changed runtime")
    _, cache, source = base.sources(args)
    meta, original, initial = base.sim.inputs(args)
    _, pictures, obs, _, _, _ = base.policy.inputs.finish.context(args)
    scale = np.asarray(meta["scale"])
    totals, events, batches = {k: {} for k in MODES}, {}, {}
    observed = issued = 0
    for name, _, _ in base.policy.inputs.physical.batches(0):
        item = entries["rows"][name]
        data = run.store.retrieve(folder / "cache" / (name+".npz"), item["arrays"])
        old = run.store.retrieve(cache / (name+".npz"), source["batches"][name])
        first = base.policy.src.load(original, name, initial["batches"][name])["commands"][:, 0]
        prior = base.policy.inputs.plan.get(pictures / (name+".npz"), obs["batches"][name]["arrays"],
                                           ("stop", "success"))
        stop = prior["stop"][:, 0]
        check(len(stop) == 16 and np.array_equal(old["live"], ~prior["success"][:, 0]), "Changed live slots")
        record = inspect(data, item["memory"], old, first, stop, scale)
        batches[name] = dict(alive=data["slots"].tolist(), evidence=record)
        observed += len(data["slots"])
        issued += int(stop.sum())
        if record:
            add(events, record["events"])
            for mode in MODES:
                for field, value in record[mode].items():
                    add(totals[mode].setdefault(field, {}), value)
        print("Checked compact diagnostics", args.task, name, flush=True)
    check(cfg == run.design(args) and batches.keys() == entries["rows"].keys() == source["batches"].keys()
          and len(batches) == 48, "Missing or changed diagnostic rows")
    report = dict(design=sha(folder / "design.json"), input=sha(folder / "submitted.json"), starts=768,
                  observed=observed, first_actions=issued, planned_per_mode=25*observed, events=events,
                  modes={k: dict(**summary(t), fields=t) for k, t in totals.items()}, batches=batches)
    base.sim.write(folder / "audit.json", report, args.verify)
    print("Verified compact diagnostic comparison", args.task, flush=True)


if __name__ == "__main__":
    audit(base.options())
