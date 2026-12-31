"""Tabulate all paired physical interventions by version, task, checkpoint and draw."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_hidden_velocity as run


def tabulate(rows: list, expected: list, arms: list) -> dict:
    """Retain first-hit transitions, with the never-hit event coded as 51."""
    check(len(rows) == len(expected) == 100, "Expected a complete draw")
    def event(x):
        check(1 <= x["stop"] <= 50 and (x["hit"] or x["stop"] == 50), "Illegal terminal")
        return x["stop"] if x["hit"] else 51

    changes = {a: [] for a in arms}
    direct = []
    for i, (r, v) in enumerate(zip(rows, expected, strict=True)):
        check(r["slot"] == i == v["slot"] and r["origin"] == v["origin"]
              and event(r) == event(v), "Misaligned physical reference")
        direct.append(event(r))
        live = event(r) > 25
        check(set(r.get("arms", {})) == set(v["changes"]) == (set(arms) if live else set()),
              "Missing intervention or post-stop decision")
        for a in arms:
            alt = event(r["arms"][a]) if live else event(r)
            check(alt == event(v["changes"][a] if live else v), "Changed independent first hit")
            if alt != direct[-1]:
                changes[a].append([i, *r["origin"], direct[-1], alt])
    missed = direct.count(51)
    details = {}
    for a, entries in changes.items():
        gained = sum(x[-2] == 51 for x in entries)
        lost = sum(x[-1] == 51 for x in entries)
        details[a] = dict(changed_time=len(entries), changed=gained+lost, gained=gained, lost=lost,
                          hit=100-missed+gained-lost, missed=missed-gained+lost, events=entries)
    return dict(direct=100-missed, missed=missed, live=sum(x > 25 for x in direct), arms=details)


def aggregate(pilot: int) -> dict:
    folder = run.root(pilot)
    raw = run.counts.signed(folder/"submitted.json")
    checked = run.counts.signed(folder/"effects.json")
    check(checked["source"] == run.sha(folder/"submitted.json") and
          raw["design"] == run.sha(folder/"design.json") and read(folder/"design.json") == run.design(pilot),
          "Stale velocity inputs")
    cells, decision = {}, {}
    for group, values in checked["summary"].items():
        cases = [key for key in raw["cells"] if key.startswith(group+"-")]
        arms = list(values["arms"])
        for key in cases:
            cells[key] = tabulate(raw["cells"][key], checked["cells"][key], arms)
        for field in ("direct", "live"):
            check(sum(cells[k][field] for k in cases) == values[field], "Recount disagrees")
        for a in arms:
            expected = values["arms"][a]
            for field in ("changed", "changed_time", "gained", "lost"):
                actual = sum(cells[k]["arms"][a][field] for k in cases)
                check(expected[field] == actual, "Incorrect paired intervention")
            check(np.array_equal([sum(cells[k]["arms"][a]["changed"] for k in cases if f"-s{w}-" in k)
                                  for w in ((0,) if pilot else run.counts.WEIGHTS)], expected["by_weight"]),
                  "Checkpoint cell mismatch")
        if not pilot:
            check(values["rows"] == 900 and len(cases) == 9, "Unexpected decision denominator")
            decision[group] = values["arms"]["zero"]["changed"] >= 5
    check(cells.keys() == raw["cells"].keys() == checked["cells"].keys(), "Wrong result family")
    return dict(design=run.sha(ROOT/"analysis/mqr_jepa_hidden_velocity_table_protocol.md"),
                code=run.sha(Path(__file__)), evidence=run.sha(folder/"effects.json"),
                columns=["slot", "source", "time", "original_hit_or_51", "new_hit_or_51"],
                cells=cells, investigate=decision)


if __name__ == "__main__":
    args = run.options()
    run.seal(run.root(args.pilot)/"table.json", aggregate(args.pilot), args.verify)
    print("Verified per-draw velocity table")
