"""After commitment, compare every live command against the earlier independent branch replay."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_reacher_live as run

native = run.native


def previous(key: str, group: dict, common: dict) -> tuple:
    """The original score table is accessible to this evaluator only."""
    repeated = key.isdigit()
    if repeated:
        parent, storage = run.study.paths(0)
        root, cache = parent/key, storage/key
    else:
        parent = root = native.CACHE/"trial1" if key == "pilot" else native.OUT/key
        cache = root/"arrays" if key == "pilot" else native.CACHE/key
    spec = read(parent/"design.json")
    summary = signed(parent/"audit.json")
    check(spec["common"] == common and summary["submitted"] == sha(parent/"submitted.json"),
          "Different release, data or checked settings")
    row = signed(root/"submitted.json")
    if repeated:
        check(spec["batches"][int(key)] == group and
              signed(parent/"submitted.json")["cells"][int(key)] == sha(root/"submitted.json")
              and summary["cells"][int(key)] == sha(root/"audit.json"), "Invalid reference panel")
    else:
        check(spec["selection"] == group["selection"] and spec["config"]["seed"] == group["seed"],
              "Changed original starting point or RNG")
    plans = signed(root/"plans.json")
    check(plans["design"] == row["design"] == sha(parent/"design.json") and row["plans"] == sha(root/"plans.json"),
          "Plans changed after audit")
    world = run.archive.retrieve(cache/"world.npz", plans["world"])
    prior = run.archive.retrieve(cache/("control.npz" if repeated else "estimates.npz"), plans["control"])
    outcomes = run.archive.retrieve(cache/"execution.npz", row["execution" if repeated else "traces"])
    return world, prior, outcomes, plans["gl"]["gl"]


def compare(world: dict, prior: dict, outcomes: dict, trace: dict, rounds: int) -> dict:
    k = native.NAMES.index("ring")
    first = outcomes["hit"][k]
    actual = np.where(trace["success"], trace["hit"].argmax(0)+1, 0)
    check(np.array_equal(actual, first), "Live first success differs")
    duration = np.where(first == 0, 50, first)
    alive = np.arange(duration.max())[:, None] < duration[None, :]
    check(np.array_equal(trace["alive"], alive), "Missing action or steps after a hit")
    n = len(duration)
    survivors = np.flatnonzero(duration > 25)
    check(np.array_equal(survivors, prior["slots"]) and rounds == 30*(n+len(survivors)),
          "Wrong live planning cohort")
    sent = np.zeros_like(trace["sent"])
    sent[:25] = world["sent"][:min(25, len(sent))]
    if len(survivors):
        sent[25:, survivors] = prior["queues"][k, :, :len(sent)-25].swapaxes(0, 1)
    for j in range(1+int(bool(len(survivors)))):
        check(np.array_equal(trace[f"mean_{j}"], world[f"{j}_command"]) and
              np.array_equal(trace[f"path_{j}"], world[f"{j}_path"][:, 1:6]), "Different native CEM solution")
    check(np.array_equal(trace["history"][survivors], sent[:25, survivors].swapaxes(0, 1))
          and np.array_equal(sent[alive], trace["sent"][alive]), "Live requests differ")
    return dict(first=first.tolist(), success=int((first > 0).sum()), actions=int(alive.sum()),
                solves=n+len(survivors), candidates=rounds*300, rows=n)


def main() -> None:
    args = run.study.options()
    root, cache = run.paths(args.pilot)
    submission = signed(root/"submitted.json")
    spec = read(root/"design.json")
    check(submission["design"] == sha(root/"design.json") and
          all(sha(ROOT/k) == v for k, v in spec["files"].items()) and
          spec["groups"].keys() == submission["groups"].keys(), "Source or evaluation changed")
    results = {}
    for k, v in spec["groups"].items():
        record = signed(root/(k+".json"))
        check(record["design"] == submission["design"] and record["group"] == k and
              submission["groups"][k] == sha(root/(k+".json")), "Uncommitted result")
        trace = run.archive.retrieve(cache/(k+".npz"), record["actions"])
        world, prior, outcomes, gl = previous(k, v, spec["common"])
        check(record["gl"]["gl"] == gl, "Changed graphics driver")
        results[k] = compare(world, prior, outcomes, trace, record["rounds"])
        print("Checked every live dispatch", k, flush=True)
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), comparisons=results), args.verify)


if __name__ == "__main__":
    main()
