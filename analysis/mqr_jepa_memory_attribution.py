"""Distinguish restored model prefixes from reuse of a learned address reader.

The P0 and innovation studies have different interventions. This analysis
does not pool them. Public query directions are read after action commitment
solely to identify the address that was absent during the preceding phase.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_innovation_audit as innovation
from analysis import mqr_jepa_revisit_audit as revisit
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_innovation_tape as tape
from mqr.jepa.innovation_memory import Reader

BASE = revisit.RESULTS
OUTPUT = BASE/"memory_attribution.json"
SEEDS = (18101, 18103, 18105, 18107, 18109, 18111)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def difference(primary: dict, other: dict, keep: np.ndarray) -> dict:
    """Count outcomes of a single paired test, including losses at identical starts."""
    n = primary["n"]
    check(n == other["n"] and keep.shape == (n,) and keep.dtype == bool, "Different matched cohort")
    a, b = (innovation.bits(x["positive"], n)[keep] for x in (primary, other))
    y, z = (innovation.bits(x["success"], n)[keep] for x in (primary, other))
    check(not ((a == b) & (y != z)).any(), "Changed success for an identical selected option")
    return dict(n=len(a), changed=int((a != b).sum()), kept=int(y.sum()), cleared=int(z.sum()),
                rescued=int((y & ~z).sum()), harmed=int((z & ~y).sum()))


def prefix_summary(report: dict) -> dict:
    """Count prefix reloads that actually entered a forward pass, separately by phase."""
    events, growth, by_seed = [], Counter(), {}
    mask, unmeasured = {}, []
    for seed in SEEDS:
        row = report["audit_by_seed"][str(seed)][revisit.DYNAMIC]
        growth.update(row["growth"])
        for item in row["events"]:
            events.append(dict(seed=seed, **item))
        for k, test in row["decision_interventions"].items():
            if not test["measured"]:
                # When no second ring exists the simulator did not run an
                # intervention. Keep these rows out of its denominator.
                unmeasured.append(dict(seed=seed, block=k, n=test["n"]))
                continue
            mask.setdefault(k, Counter()).update({m: test[m] for m in ("rescued", "harmed", "n")})
        by_seed[str(seed)] = {k: row[k] for k in ("entry", "post", "early32", "first_visit")}
    used = [e for e in events if e["reused_before_update"]]
    during = [e for e in used if e["first_prediction_phase"].endswith("_revisit")]
    exact = [e for e in during if e["same_phase_revisit"]]
    return dict(growth=dict(growth), restored=len(events), used=len(used),
                operations=dict(Counter(e["action"] for e in used)), revisit_events=during,
                same_phase_count=len(exact), same_phase_success=sum(e["first_prediction_success"] for e in exact),
                revisit_mean={k: float(np.mean([v[k] for v in by_seed.values()])) for k in by_seed[str(SEEDS[0])]},
                per_seed=by_seed, unmeasured=unmeasured, only_first_ring={k: dict(v) for k, v in mask.items()})


def checked_reader(arms: dict, arrays: dict, expected: dict) -> dict:
    """Require a previously used digest, a full gap, and a prediction before a new update."""
    full, clear = (arms[k]["T3"] for k in ("confirmed", "clear_128"))
    _, status = innovation.audit_router(arrays, full)
    check(status == expected and status["live_first_equal"] and status["versions"] == 1
          and status["strict"] == status["inactive_n"] == 48, "Unproven reader identity")
    train = full["train"]
    uid = status["strict_uids"][0]
    version = train["S4"]["end_readers"][str(uid)]
    count = train["S4"]["end_reader_updates"][str(uid)]
    online = train["S2_revisit"]
    first = status["first_online"]
    pos = online["assigned"].index(uid)
    previous = train["S4"]["assigned"]
    gap = train["S1_revisit"]["n"] + previous[::-1].index(uid) + pos
    check(pos == first and gap == status["verified_gap"] and
          [first, uid, gap, version] in online["gap_128"], "Inexact reader version or gap")
    prior = innovation.directions(arrays, "S1_revisit")
    query = innovation.directions(arrays, "S2_revisit_eval")
    hidden = query @ prior[0] < .99999
    before = full["before_feedback"]["S2_revisit"]
    baseline = clear["before_feedback"]["S2_revisit"]
    check(np.array_equal(np.array(before["assigned"]) == uid, hidden)
          and before["assigned"] == baseline["assigned"] and before["long_idle"] == baseline["long_idle"]
          and before["state_sha256"] == baseline["state_sha256"]
          and before["reader_versions"][str(uid)] == version != baseline["reader_versions"][str(uid)],
          "Clearing changed the matching or the stored model before the read")
    active = difference(before, baseline, ~hidden)
    idle = difference(before, baseline, hidden)
    check(not active["changed"] and idle["kept"] == status["strict_hits"], "Revisit effects outside idle key")
    cleared = clear["train"]["S2_revisit"]
    empty = Reader(6).digest()
    check(baseline["reader_versions"][str(uid)] == empty
          and innovation.bits(baseline["positive"], 96)[hidden].all()
          and [first, uid, gap, empty] in cleared["gap_128"]
          and cleared["positive"][first] == "1" and cleared["assigned"][first] == uid
          and all(cleared[k][:first] == online[k][:first]
                  for k in ("assigned", "delivered", "success", "positive")), "Different initial idle read")
    alternatives = {}
    for mode in ("preallocated", "shared", "confirmed_distilled", "sum", "fifo", "two_slots"):
        trial = arms[mode]["T3"]["before_feedback"]["S2_revisit"]
        comp = difference(before, trial, hidden)
        alternatives[mode] = dict(hits=comp["cleared"], changed=comp["changed"],
                                  primary_rescued=comp["rescued"], primary_harmed=comp["harmed"])
    future = difference(full["tests"]["S2_revisit_eval"], clear["tests"]["S2_revisit_eval"], hidden)
    check(all(full["train"][s]["commit_sha256"] == clear["train"][s]["commit_sha256"]
              for s in ("S1", "S2", "S3", "S4", "S1_revisit")), "Nonidentical evidence before the idle read")
    innovation.check_reservation(arms["confirmed"], arms["preallocated"])
    return dict(uid=uid, version=version, updates=count, gap=gap, first_query=first,
                first_hit=int(online["success"][first]),
                cleared_first_hit=int(cleared["success"][first]), idle_controls=alternatives,
                active=active, inactive=idle, inactive_after_learning=future)


def totals(records: dict, scores: dict) -> dict:
    """Use seeds for reader version counts, and queries for within-reader rates."""
    rows = list(records.values())
    stats = {}
    for k in ("active", "inactive", "inactive_after_learning"):
        stats[k] = {j: sum(v[k][j] for v in rows) for j in rows[0][k]}
    check(len(set(v["version"] for v in rows)) == len(SEEDS), "Repeated reader across seeds")
    stats["idle_controls"] = {
        name: {k: sum(r["idle_controls"][name][k] for r in rows) for k in values}
        for name, values in rows[0]["idle_controls"].items()}
    costs = {}
    for name in ("confirmed", "preallocated", "fifo", "shared", "two_slots"):
        r = scores[name]
        n = r["T3_seen"] + r["T3_cold"]
        check(n == len(SEEDS)*4560, "Incomplete continuous training stream")
        costs[name] = {k: r["T3_"+k]/n for k in ("state_bytes", "event_bytes")}
    return dict(per_seed=records, distinct_readers=len(rows), mean_online_bytes=costs,
                gap_range=[f(v["gap"] for v in rows) for f in (min, max)],
                first_query_success=sum(v["first_hit"] for v in rows),
                cleared_first_query_success=sum(v["cleared_first_hit"] for v in rows), **stats)


def analyze() -> dict:
    inputs = [BASE/name for name in ("p0_revisit_summary.json", "innovation_summary.json",
                                    "neural_push/summary.json", "neural_push/live/verified.json")]
    p0, servo, neural, live = map(read, inputs)
    check(p0 == revisit.audit(BASE/"p0_cells", SEEDS) and servo["seeds"] == list(SEEDS)
          and servo["audit_sha256"] == digest(Path(innovation.__file__)), "Outdated P0 audit")
    neural_rows, servo_rows = {}, {}
    for seed in SEEDS:
        key = str(seed)
        arrays, _ = tape.load(tape.TAPES, seed, require_reference=True)
        first = BASE/"innovation_stability"/f"innovation-{seed}.json"
        second = BASE/"neural_push/learning"/f"{seed}-jepa.json"
        selected = BASE/"neural_push/live"/f"chosen-{seed}.json"
        s = servo["per_seed"][key]
        v = neural["results"][key]
        run = live["seeds"][key]
        check(s["digests"]["innovation_stability"] == digest(first)
              and v["files"]["jepa"] == digest(second) == run["counterfactual"]
              and run["selected"] == digest(selected), "Unverified control recording")
        primary = read(second)["arms"]
        blocks = read(selected)["blocks"]
        for kind, group in primary["confirmed"].items():
            for stage, records in group.items():
                for name, val in records.items():
                    actual = blocks[f"{kind}.{stage}.{name}"]
                    check(all(actual[k] == val[k] for k in ("positive", "assigned", "commit_sha256", "success")),
                          "Live choices differ from the paired experiment")
        neural_rows[key] = checked_reader(primary, arrays, v["reuse"]["confirmed"])
        servo_rows[key] = checked_reader(read(first)["arms"], arrays, s["reuse"]["confirmed"])
    return dict(scope="retrospective_development_only", seeds=list(SEEDS),
                input_sha256={str(p.relative_to(BASE)): digest(p) for p in inputs},
                code=digest(Path(__file__)), prefix=prefix_summary(p0),
                neural=totals(neural_rows, neural["totals"]["scores"]), servo=totals(servo_rows, servo["scores"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = analyze()
    if args.verify or OUTPUT.exists():
        check(read(OUTPUT) == report, "Memory audit changed")
    else:
        with OUTPUT.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    print("Same-phase restorations", report["prefix"]["same_phase_count"])
    for name in ("servo", "neural"):
        print(name, report[name]["gap_range"], report[name]["inactive"])
