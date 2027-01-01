"""Read-only recomputation of the six development streams."""
from __future__ import annotations

import json
from statistics import mean

from analysis.mqr_jepa_skill_audit import ROOT, SEEDS, flip, require


def main() -> None:
    data = []
    for s in SEEDS:
        read = lambda stage: json.loads((ROOT / stage / f"{s}.json").read_text())
        row = read("growth05")
        require(row["seed"] == s and row["source"] == read("reuse")["source"]
                and row["support_n"] == 48 and row["test_n"] == 72, "Wrong source or budget")
        arms = row["methods"]
        require(arms["ring"] == arms["preallocated"], "Storage timing affected action")
        for arm in arms.values():
            for k in ("n", "success", "collisions", "changed", "saved", "lost"):
                require(sum(cell[k] for cell in arm["by_setting"].values()) == arm["paired"][k],
                        "Mismatched panel total")
            for name, c in arm["by_setting"].items():
                require(c["n"] == 12 and c["success"] + c["collisions"] <= c["n"]
                        and c["success"] - arms["skills04"]["by_setting"][name]["success"]
                        == c["saved"] - c["lost"] and c["saved"] + c["lost"] <= c["changed"] <= 12,
                        "Invalid pairs")
        data.append(arms)
    for method in data[0]:
        totals = {k: sum(d[method]["paired"][k] for d in data)
                  for k in ("success", "collisions", "changed", "saved", "lost")}
        scores = {k: mean(d[method]["matched"][k] for d in data)
                  for k in data[0][method].get("matched", {})}
        print(method, totals, scores)
        for k in ("success", "collisions"):
            diff = [d["ring"]["paired"][k] - d[method]["paired"][k] for d in data]
            print("ring minus", method, k, diff, "two-sided", flip(diff))


if __name__ == "__main__":
    main()
