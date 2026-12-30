"""Audit guard decisions on completed development rollouts. This is a retrospective branch analysis."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_goal_residual as residual
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments.mqr_jepa_intact_eval import sha256_file, write_json

OUTPUT = residual.BASE/"forecast_guard_branches.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_forecast_guard_protocol.md"


def count(rows: list, n: int) -> dict:
    """Aggregate known potential outcomes, retaining the common early-stop successes."""
    direct = np.array([v["direct"] for v in rows], dtype=int)
    ring = np.array([v["ring"] for v in rows], dtype=int)
    gate = np.array([v["gate"] for v in rows], dtype=bool)
    evidence = np.array([v["innovation"] < v["forecast_to_goal"] for v in rows], dtype=bool)
    active = gate & evidence
    check(n >= len(rows) and np.array_equal(direct[~gate], ring[~gate]), "Different inactive outcome")
    delta = ring-direct
    early = n-len(rows)
    return dict(n=n, early=early, direct=int(direct.sum()+early), ring=int(ring.sum()+early),
                guarded=int(np.where(active, ring, direct).sum()+early),
                open=int(gate.sum()), admitted=int(active.sum()), rejected=int((gate & ~evidence).sum()),
                failures_admitted=int((active & (direct == 0)).sum()),
                rescued=int((active & (delta > 0)).sum()), harmed=int((active & (delta < 0)).sum()),
                missed=int((~active & (delta > 0)).sum()), avoided=int((~active & (delta < 0)).sum()))


def collect() -> dict:
    ref = read(residual.OUTPUT)
    check(ref == residual.report(), "Different archived diagnostic")
    scores = {}
    for task, item in ref["panels"].items():
        rows = item["rows"]
        scores[task] = dict(overall=count(rows, item["total"]),
                            by_weight={str(w): count([r for r in rows if r["seed"] == w], item["total"]//3)
                                       for w in TRAIN})
    paths = (residual.OUTPUT, PROTOCOL, Path(__file__), ROOT/"mqr/jepa/forecast_guard.py")
    return dict(scope="posthoc_measured_branches", scores=scores,
                sources={p.name: sha256_file(p) for p in paths})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = collect()
    if OUTPUT.exists() or args.verify:
        check(read(OUTPUT) == data, "Changed branch prediction")
    else:
        write_json(OUTPUT, data)
    for k, values in data["scores"].items():
        print(k, values["overall"])
