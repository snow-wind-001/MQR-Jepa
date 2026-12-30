"""Independently reconstruct the 900 PushT rows per public live comparison."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_published_pairing as parent
from analysis.mqr_jepa_intact_audit import TRAIN, EVAL, check, digest, executed, read
from experiments.mqr_jepa_intact_eval import sha256_file
from experiments.mqr_jepa_pusht_arrivals import save


def shared_metadata(a: dict, b: dict) -> dict:
    """Compare all non-timing public data, including diagnostics in solver_timing."""
    for k in a.keys() - {"adapter", "solver_timing", "eval_seconds", "rollout_finished_ns", "rollout_started_ns"}:
        check(a[k] == b[k], "Changed public data "+k)
    stats = [{k: v for k, v in r["solver_timing"].items() if not k.startswith("solve_time_")}
             for r in (a, b)]
    check(stats[0] == stats[1] and stats[0]["candidate_sequences_sum"] == 0, "Solver mismatch")
    gains = []
    if a["mode"] == "identity":
        gains = [r["adapter"]["gain"] for r in (a, b)]
        check(dict(a["adapter"], gain=gains[1]) == b["adapter"]
              and a["adapter"]["mode"] == "identity"
              and all(p["nonzero_updates"] == 0 for p in a["trace"]["plans"]), "Active identity")
    else:
        check(a["mode"] == "direct" and a["adapter"] is b["adapter"] is None, "Modified Direct")
    return dict(inactive_gain=gains, solves=stats[0]["num_solves"], calls=stats[0]["forward_calls_sum"])


def audit(group: str) -> tuple[Path, dict]:
    directory = parent.SIGNED.parent/f"pusht-{group}-published"
    summary = directory/"summary.json"
    proof = directory/("shared_baselines.json" if group == "signed" else "e1_pairing.json")
    paired = read(proof)
    table = read(summary)
    reference = read(parent.BASE/"summary.json")
    check(len(paired.get("rows", paired.get("pairs", {}))) == 18
          and paired.get("summaries", paired.get("parents")) == [
              sha256_file(parent.BASE/"summary.json"), sha256_file(summary)], "Missing comparison receipts")
    rows = {(v["weight"], v["draw"], v["slot"]): v for v in table["records"]}
    check(len(table["records"]) == 900 and set(rows) == set(product(TRAIN, EVAL, range(100))),
          "Missing or repeated slot")
    arms = read(directory/"design.json")["design"]["arms"]
    check(len(arms) == len(set(arms)) == 16 and len(table["inputs"]) == 144, "Missing arm")
    compare = {}
    counts = 0
    for w, d in product(TRAIN, EVAL):
        for m in arms:
            name = f"official-pusht-s{w}-e{d}-{m}.json"
            check(sha256_file(directory/name) == table["inputs"][name], "Modified run")
            r = read(directory/name)
            if m in ("direct", "identity"):
                check(sha256_file(parent.BASE/name) == reference["file_sha256"][name], "Modified parent")
                compare[name] = shared_metadata(read(parent.BASE/name), r)
            u = executed(r)
            if m == "direct":
                base = u, r["trace"]["live_steps"]
            for j, start in enumerate(r["starts"]):
                item = rows[(w, d, j)]
                check([item["source"], item["start"]] == start and set(item["arms"]) == set(arms),
                      "Wrong start or method coverage")
                value = item["arms"][m]
                end = r["trace"]["live_steps"][j]
                n = min(end, base[1][j])
                diff = np.flatnonzero(np.any(u[:n, j] != base[0][:n, j], axis=1))
                check((end, int(r["episode_successes"][j]), digest(u[:end, j]),
                       int(diff[0])+1 if len(diff) else None) ==
                      (value["stop"], value["success"], value["executed"], value["first_change"]),
                      "Recorded observation does not belong to this slot")
                counts += 1
    check(counts == 14400 and len(compare) == 18, "Incomplete public replay")
    return directory/"slot_audit.json", dict(records=len(rows), checks=counts, baselines=compare,
                    code=sha256_file(Path(__file__)), proof=sha256_file(proof), summary=sha256_file(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("signed", "local"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path, report = audit(args.group)
    save(path, report, args.verify)
    print("Verified live slots", args.group, report["checks"])
