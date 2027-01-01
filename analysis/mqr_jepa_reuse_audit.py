"""Audit bounded skill banks and count only previously superseded stages."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json

from analysis.mqr_jepa_skill_audit import ROOT, SEEDS, SHIFTS, check_decision, flip, report, require

COMBOS = tuple(k + "_reverse" for k in SHIFTS[:2])
TARGETS = ("base", "prior", "selected", "mean_key", "static_guard", "all_static",
           "unbounded", "latest_only")


def check_versions(row: dict, arm: str) -> None:
    policy = row["policies"][arm]
    modes = ["base"]
    for i, step in enumerate(row["adaptation"], 1):
        record = step[arm]
        decision = record["decision"]
        if arm == "selected":
            winner = check_decision(decision, i*8)
        else:
            keep, c = (decision["counts"][n] for n in ("keep", "static"))
            safe = not (c["old_lost"] or c["old_new_collisions"])
            gain = c["successes"] - keep["successes"]
            accept = safe and gain >= 2 and c["collisions"] <= keep["collisions"]
            winner = "static" if accept else "keep"
            require(decision["winner"] == winner, "Static admission mismatch")
        if winner != "keep":
            modes.append(winner)
        prefix = {k: v[:len(modes)] for k, v in policy.items()}
        payload = json.dumps(prefix, separators=(",", ":"), allow_nan=False).encode()
        require(sha256(payload).hexdigest() == record["digest"]
                and record["version"] == len(modes)-1, "Version mismatch")
    require([h["mode"] for h in policy["heads"]] == modes
            and len(policy["keys"]) == len(policy["radii"]) == len(modes), "Wrong bank")


def check_panel(panel: dict) -> None:
    methods = panel["methods"]
    require(set(TARGETS) <= methods.keys(), "Missing comparator")
    for counts in panel["routes"].values():
        require(min(counts) >= 0 and sum(counts) == 12, "Missing routes")
    for name, method in methods.items():
        require(0 <= method["success"] <= method["success"] + method["collisions"] <= 12
                and method["success"]-methods["base"]["success"] == method["saved"]-method["lost"]
                and method["saved"]+method["lost"] <= method["changed"] <= 12,
                f"Invalid paired outcome for {name}")
    for field, ref in (("vs_latest", "latest_only"), ("retention", "at_stage_end")):
        if ref not in methods:
            continue
        delta = panel[field]
        require(delta["success"]-methods[ref]["success"] == delta["saved"]-delta["lost"]
                and delta["digest"] == methods["selected"]["digest"], "Bad retention comparison")


def main() -> None:
    data, decisions, retained = [], Counter(), Counter()
    for seed in SEEDS:
        previous = json.loads((ROOT / "actions" / f"{seed}.json").read_text())
        d = json.loads((ROOT / "reuse" / f"{seed}.json").read_text())
        require(d["seed"] == seed and d["source"] == previous["source"]
                and d["test_per_setting"] == 12 and d["development_starts"] == 312
                and set(d["settings"]) == {"nominal", *SHIFTS, *COMBOS}
                and [s["setting"] for s in d["adaptation"]] == [
                    s["setting"] for s in previous["adaptation"]], "Mismatched stream")
        data.append(d)
        for name in ("selected", "static_guard"):
            check_versions(d, name)
        for panel in d["settings"].values():
            check_panel(panel)
        for step in d["adaptation"]:
            version = step["selected"]["version"]
            winner = step["selected"]["decision"]["winner"]
            decisions[winner] += 1
            if winner == "keep" or version == d["adaptation"][-1]["selected"]["version"]:
                continue
            panel = d["settings"][step["setting"]]
            m, delta = panel["methods"], panel["retention"]
            retained.update(groups=1, routed=panel["routes"]["selected"][version],
                            earlier=m["at_stage_end"]["success"], final=m["selected"]["success"],
                            changed=delta["changed"], lost=delta["lost"], new_walls=delta["new_walls"],
                            masked=m["latest_only"]["success"], saved_vs_mask=panel["vs_latest"]["saved"],
                            lost_vs_mask=panel["vs_latest"]["lost"])
    print("admission", dict(decisions), "earlier skills", dict(retained))
    report(data, ("base", "selected"), ("nominal",))
    for settings in (SHIFTS, COMBOS):
        print(settings)
        report(data, TARGETS, settings)
        for ref in TARGETS[1:]:
            if ref == "selected":
                continue
            deltas = [sum(d["settings"][s]["methods"]["selected"]["success"]
                          - d["settings"][s]["methods"][ref]["success"] for s in settings)
                      for d in data]
            print("selected minus", ref, deltas, "p_two", flip(deltas))


if __name__ == "__main__":
    main()
