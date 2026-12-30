"""Check chosen P0 outcomes, frozen pair scores and reuse of exact reader versions.

The public terminal addresses are accessed only here, after all controls have
committed every decision. They are never used to identify a slot for the
innovation-based controller.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_innovation_memory as exp
from experiments import mqr_jepa_innovation_stability as stability

OUTPUT = exp.DEST.parent / "innovation_summary.json"
ENDPOINTS = ("T1_pairs", "T1", "L16", "L32", "L64", "L96", "S4", "S1_before", "S2_before",
             "S2_first32", "S2_after", "T3_online", "T3_births", "T3_cold", "T3_wrong", "T3_seen",
             "T3_state_bytes", "T3_event_bytes")
TOTALS = (48, 96, 96, 96, 96, 96, 96, 96, 96, 32, 96, 4560)


def check(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def bits(s: str, n: int) -> np.ndarray:
    check(len(s) == n and set(s) <= {"0", "1"}, "Wrong bit count")
    return np.fromiter((c == "1" for c in s), dtype=bool)


def selected(arrays: dict, name: str, row: dict, test: bool) -> np.ndarray:
    """Use advanced indexing independent of the online scoring loop."""
    table = arrays[name + ".outcomes"]
    n = row["n"]
    sides = bits(row["positive"], n)
    check(table.shape == (n, 2, 2) and len(row["assigned"]) == n, "Wrong denominator")
    result = table[np.arange(n), sides.astype(int)]
    hits = result[:, 0]
    check(np.array_equal(hits, bits(row["success"], n))
          and np.array_equal(result[:, 1], bits(row["delivered"], n)) and hits.sum() == row["hits"],
          "Outcomes do not match committed actions")
    check(row["cold"] == row["assigned"].count(-1), "Cold address count")
    if test:
        groups = defaultdict(list)
        for p, success in zip(arrays[name + ".pairs"], hits):
            groups[int(p)].append(bool(success))
        check(n == 96 and len(groups) == row["pairs"] == 48 and all(len(v) == 2 for v in groups.values())
              and sum(all(v) for v in groups.values()) == row["both"], "Paired scores mismatch")
    else:
        check(hits[:32].sum() == row["first_32"], "Training prefix mismatch")
    return hits


def directions(arrays: dict, name: str) -> np.ndarray:
    offsets = arrays[name + ".offsets"]
    q = arrays[name + ".public"][offsets[1:]-1, 1:3].astype(float)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def audit_router(arrays: dict, suite: dict) -> tuple[dict, dict]:
    """Assign public direction to each UID by its initial query, with no remapping."""
    training, tests = suite["train"], suite["tests"]
    assigned, evidence, old_use = {}, defaultdict(list), set()
    counts = Counter()
    for stage in exp.T3_PHASES:
        row = training[stage]
        q = directions(arrays, stage)
        alloc = dict(row["new_slots"])
        counts.update({"online": row["hits"], "births": len(alloc), "cold": row["cold"],
                       "state_bytes": row["sum_state_bytes"], "event_bytes": row["sum_event_bytes"]})
        for i, uid in enumerate(row["assigned"]):
            if i in alloc:
                check(uid == -1 and alloc[i] not in assigned, "Invalid cold allocation")
                assigned[alloc[i]] = q[i]
            if uid < 0:
                continue
            check(uid in assigned, "Assignment before allocation")
            correct = bool(q[i] @ assigned[uid] > .99999)
            counts["seen"] += 1
            counts["wrong"] += int(not correct)
            if stage not in ("S1_revisit", "S2_revisit") and (row["success"][i] == "1" or row["delivered"][i] == "1"):
                evidence[uid].append(correct)
        if stage == "S4":
            ref = tests[stage + "_eval"]
            query = directions(arrays, stage + "_eval")
            for i, uid in enumerate(ref["assigned"]):
                if (uid >= 0 and ref["positive"][i] == "0" and ref["success"][i] == "1"
                        and query[i] @ assigned[uid] > .99999
                        and ref["reader_versions"][str(uid)] == row["end_readers"][str(uid)]):
                    old_use.add(uid)
    check(counts["seen"] + counts["cold"] == 4560, "T3 stream length")
    recent = directions(arrays, "S1_revisit")
    check(np.min(recent @ recent[0]) > .99999, "S1 revisit should have one key")
    probe = suite["before_feedback"]["S2_revisit"]
    old = training["S4"]
    before = training["S1_revisit"]
    addresses = directions(arrays, "S2_revisit_eval")
    inactive = addresses @ recent[0] < .99999
    check(inactive.sum() == 48, "Unbalanced S2 re-entry")
    status = {"inactive_n": int(inactive.sum()), "hits": 0, "same_versions": 0, "strict": 0, "strict_hits": 0,
              "strict_uids": [], "live_first_equal": False}
    for i in np.flatnonzero(inactive):
        uid = probe["assigned"][i]
        status["hits"] += int(probe["success"][i])
        key = str(uid)
        if uid < 0 or probe["long_idle"][i] != "1":
            continue
        unchanged = (old["end_readers"].get(key) == before["end_readers"].get(key)
                     == probe["reader_versions"][key] and
                     old["end_reader_updates"].get(key, 0) == before["end_reader_updates"].get(key) > 0)
        if not unchanged:
            continue
        status["same_versions"] += 1
        address = addresses[i]
        if (uid in old_use and address @ assigned[uid] > .99999 and evidence[uid] and all(evidence[uid])
                and uid not in before["assigned"]):
            status["strict"] += 1
            status["strict_hits"] += int(probe["success"][i])
            status["strict_uids"].append(uid)
    status["strict_uids"] = sorted(set(status["strict_uids"]))
    status["versions"] = len(status["strict_uids"])
    status["any_strict"] = bool(status["versions"])
    live = training["S2_revisit"]
    live_addresses = directions(arrays, "S2_revisit")
    pos = np.flatnonzero(live_addresses @ recent[0] < .99999)
    first = int(pos[0])
    status["first_online"] = first
    status["first_online_hit"] = int(live["success"][first])
    for i, uid, gap, version in live["gap_128"]:
        if (i == first and live["assigned"][i] == uid and uid in status["strict_uids"] and gap >= 760
                and live_addresses[i] @ assigned[uid] > .99999 and
                version == old["end_readers"].get(str(uid))):
            status["live_first_equal"] = True
            status["verified_gap"] = gap
    return counts, status


def assess(arrays: dict, arm: dict) -> tuple[dict, dict]:
    for name, stages in exp.STAGES.items():
        for stage, probes in stages:
            selected(arrays, stage, arm[name]["train"][stage], False)
            for p in probes:
                selected(arrays, p, arm[name]["tests"][p], True)
            if stage.endswith("_revisit"):
                selected(arrays, probes[0], arm[name]["before_feedback"][stage], True)
    counts, status = audit_router(arrays, arm["T3"])
    a = arm["T1"]["tests"]["t1_paired_eval"]
    b = arm["T2"]["tests"]
    c = arm["T3"]
    entry = c["before_feedback"]
    scores = [a["both"], a["hits"], *(b[f"t2_eval_L{x}"]["hits"] for x in exp.T2_DELAYS),
              c["tests"]["S4_eval"]["hits"], entry["S1_revisit"]["hits"], entry["S2_revisit"]["hits"],
              c["train"]["S2_revisit"]["first_32"], c["tests"]["S2_revisit_eval"]["hits"],
              *(counts[k] for k in ("online", "births", "cold", "wrong", "seen", "state_bytes", "event_bytes"))]
    return dict(zip(ENDPOINTS, scores, strict=True)), status


def check_reservation(a: dict, b: dict) -> None:
    """No rounding or agreement tolerance on any individual choice or score."""
    for suite in exp.STAGES:
        for kind, rows in a[suite].items():
            for block, row in rows.items():
                fixed = b[suite][kind][block]
                check(all(row[k] == fixed[k] for k in ("commit_sha256", "success", "delivered", "assigned")),
                      "Reservation changed decisions")


def compare(proposed: dict, alternate: dict) -> dict:
    """Compare the same rollouts, retaining harms even when the net effect is zero."""
    result = {}
    for suite, group, block in (
            ("T1", "tests", "t1_paired_eval"), ("T2", "tests", "t2_eval_L96"),
            ("T3", "tests", "S4_eval"), ("T3", "before_feedback", "S2_revisit")):
        primary, other = (arm[suite][group][block] for arm in (proposed, alternate))
        p, a = (bits(r["positive"], 96) for r in (primary, other))
        y, z = (bits(r["success"], 96) for r in (primary, other))
        check(not np.any((p == a) & (y != z)), "Same servo action had different outcomes")
        result[block] = {
            "changed": int((p != a).sum()), "rescues": int((y & ~z).sum()), "harms": int((z & ~y).sum()),
            "both_failed": int((~z & ~y).sum()), "total": len(y),
        }
    return result


def audit(seed: int, directory: Path) -> dict:
    arrays, _ = exp.tape.load(directory, seed, require_reference=True)
    receipt = sha256(exp.tape.paths(directory, seed)[1].read_bytes()).hexdigest()
    totals, reuse, roots = {}, {}, {}
    for program, prefix in ((exp, "first_"), (stability, "")):
        path = program.DEST / f"innovation-{seed}.json"
        data = json.loads(path.read_text())
        check(data["sources"] == program.code() and data["tape_sha256"] == receipt and data["seed"] == seed,
              "Wrong decision source or underlying tape")
        roots[path.parent.name] = sha256(path.read_bytes()).hexdigest()
        models = data["arms"]
        if program is exp:
            check(set(models) == set(exp.ARMS), "Missing first model")
            initial = models["ring"]
            check_reservation(initial, models["preallocated"])
        else:
            check(initial == models["raw"], "Reference adapter altered the uncorrected baseline")
            check(set(models) == set(stability.CORRECTIONS) | set(stability.CONTROLS)
                  | {"confirmed_raw", "confirmed_distilled"}, "Missing stability control")
            check_reservation(models["confirmed"], models["preallocated"])
        for name, arm in models.items():
            totals[prefix + name], reuse[prefix + name] = assess(arrays, arm)
    contrasts = {k: compare(models["confirmed"], v) for k, v in models.items() if k != "confirmed"}
    return {"scores": totals, "reuse": reuse, "digests": roots, "paired": contrasts}


def summary(seeds: list[int], directory: Path) -> dict:
    records = {str(s): audit(s, directory) for s in seeds}
    scores, visits = {}, {}
    for arm in records[str(seeds[0])]["scores"]:
        scores[arm] = {k: sum(r["scores"][arm][k] for r in records.values()) for k in ENDPOINTS}
        visits[arm] = {k: sum(r["reuse"][arm][k] for r in records.values())
                       for k in ("inactive_n", "hits", "same_versions", "strict", "strict_hits", "versions", "any_strict",
                                 "live_first_equal", "first_online_hit")}
    contrast = {}
    for name, blocks in records[str(seeds[0])]["paired"].items():
        contrast[name] = {
            block: {metric: sum(row["paired"][name][block][metric] for row in records.values())
                    for metric in metrics} for block, metrics in blocks.items()}
    return {"scope": "development_only", "seeds": seeds, "paired": contrast,
            "denominators": {k: d * len(seeds) for k, d in zip(ENDPOINTS, TOTALS)},
            "scores": scores, "reuse": visits, "per_seed": records,
            "audit_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tapes", type=Path, default=exp.tape.TAPES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = summary(list(exp.DEV_SEEDS), args.tapes)
    if args.verify:
        check(json.loads(OUTPUT.read_text()) == result, "Stale P0 innovation report")
    else:
        with OUTPUT.open("x") as fp:
            json.dump(result, fp, allow_nan=False, indent=2, sort_keys=True)
    print("P0 memory", result["scores"]["confirmed"], result["reuse"]["confirmed"])


if __name__ == "__main__":
    main()
