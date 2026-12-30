"""Compare completed single-branch online control with paired counterfactuals."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_neural_live as live


def compare_block(actual: dict, expected: dict, single: dict, both: dict) -> dict:
    """Match committed choices and the selected physical trace including padded zeros."""
    fields = ("n", "positive", "delivered", "success", "hits", "cold", "four_writes",
              "assigned", "commit_sha256")
    for field in fields:
        check(actual[field] == expected[field], "Different online decision or feedback: "+field)
    if actual["order_seed"] is None:
        check(actual["readers"] == expected["end_readers"], "Changed RLS versions after training")
    else:
        check(actual["order_seed"] == expected["order_seed"] and
              actual["before"] == actual["after"] == expected["state_sha256"], "Unfrozen probe")
    n = actual["n"]
    selected = np.array([int(s) for s in actual["positive"]])
    check(len(selected) == n and np.isin(selected, [0, 1]).all(), "Missing decisions")
    check(set(single) == set(both) == set(actual["sha256"]) ==
          {"success", "delivered", "wall", "contact", "duration", "actions"}, "Missing physical evidence")
    for field in both:
        x, y = single[field], both[field][np.arange(n), selected]
        check(live.base.tape.array_digest(x) == actual["sha256"][field], "Invalid selected " + field)
        check(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes(),
              "Different live " + field)
    check(int(single["duration"].sum()) == actual["steps"] and int(single["wall"].sum()) == actual["walls"]
          and live.base.binary(single["success"]) == actual["success"]
          and live.base.binary(single["delivered"]) == actual["delivered"], "Incorrect single execution count")
    return {k: actual[k] for k in ("n", "hits", "steps", "walls")}


def seed_report(seed: int) -> dict:
    path = live.OUT / f"chosen-{seed}.json"
    report = read(path)
    source = live.OUT / f"source-{seed}.json"
    calib = read(source)
    check(report["sources"] == calib["sources"] == live.sources(seed)
          and seed == report["seed"] == calib["seed"]
          and report["source_file"] == sha256(source.read_bytes()).hexdigest(), "Different input")
    earlier = read(live.learn.stable.DEST / f"innovation-{seed}.json")
    check(calib["reference"] == earlier["reference"] and
          all(calib[k] == earlier["basis"][live.METHOD][k] for k in ("matrix", "center", "spectrum")),
          "Different bias or address reference")
    old_path = live.learn.path(seed, "jepa")
    prior = read(old_path)
    physical, metadata = live.options.load(seed, "jepa")
    check(prior["model"] == metadata["model"] == report["model"]
          and prior["sources"] == live.learn.sources(seed, "jepa"), "Different policy")
    baseline = prior["arms"]["confirmed"]
    names = {f"{a}.{b}.{c}" for a, group in baseline.items() for b, rows in group.items() for c in rows}
    check(names == set(report["blocks"]) and len(names) == 22, "Incomplete execution")
    with np.load(live.CACHE/f"chosen-{seed}.npz", allow_pickle=False) as handle:
        summaries = {}
        check(set(handle) == {name+"."+k for name, row in report["blocks"].items() for k in row["sha256"]},
              "Missing or unexpected physical data")
        for name in sorted(names):
            suite, kind, stage = name.split(".")
            r = report["blocks"][name]
            block = stage+"_eval" if kind == "before_feedback" else stage
            check(r["block"] == block and (r["order_seed"] is None) == (kind == "train"), "Incorrect task")
            arrays = {k: handle[name+"."+k] for k in r["sha256"]}
            summaries[name] = compare_block(r, baseline[suite][kind][stage], arrays, live.low.subset(physical, block))
    totals = Counter()
    for counts in summaries.values():
        totals.update(counts)
    check(totals["n"] == report["executions"] == 9888 and totals["steps"] == report["steps"],
          "Invalid total selected episodes")
    return {"totals": dict(totals), "blocks": summaries, "selected": sha256(path.read_bytes()).hexdigest(),
            "counterfactual": sha256(old_path.read_bytes()).hexdigest()}


def aggregate() -> dict:
    records = {str(s): seed_report(s) for s in live.SEEDS}
    totals = {kind: Counter() for kind in ("train", "tests", "before_feedback")}
    for record in records.values():
        for name, counts in record["blocks"].items():
            totals[name.split(".")[1]].update(counts)
    return {"scope": "verification_of_existing_development_predictions", "seeds": records,
            "sum": {k: dict(v) for k, v in totals.items()}, "code": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--check-seed", type=int, choices=live.SEEDS)
    a = p.parse_args()
    if a.check_seed is None:
        result = aggregate()
        live.low.write(live.OUT/"verified.json", result, a.verify)
        print(result["sum"])
    else:
        print(seed_report(a.check_seed)["totals"])
