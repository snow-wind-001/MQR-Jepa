"""Recount first-batch reader reuse from signed PushT action records. Read only, no simulation."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import digest
from analysis.mqr_jepa_review_check import PUSH, WEIGHTS, linked, read, require

BASE = PUSH/"motor/lattice"
CACHE = ROOT/".external/jepa-study/cache/pusht-predictor/motor/lattice"
ANCHOR = "0befc350eb38a7da3cae31a968bb288a143abd1ad6c6413c498ed5213f95d850"


def arrays(path: Path, reference: dict, fields: tuple) -> dict:
    with np.load(path, allow_pickle=False) as data:
        values = {k: data[k] for k in fields}
    require(all(digest(v) == reference[k] for k, v in values.items()), path)
    return values


def trace(channel: str, records: list, memory: dict, batch: int, selected: int) -> bool:
    """Check that the same validated version slept in a different condition after real use."""
    prior = memory.get((channel, selected))
    if prior is None or prior >= batch or selected <= 0:
        return False
    return any(r["channel"] != channel and r["active"] != selected and selected in r["stable"]
               and selected not in r["selected"] for r in records[prior+1:batch])


def changed(primary: np.ndarray, alternate: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Require a difference before the first stop. Padded commands never count."""
    require(primary.shape == alternate.shape and primary.ndim == 3 and a.shape == b.shape == (len(primary),),
            "Mismatch in paired commands")
    issued = np.arange(primary.shape[1]) < np.minimum(a, b)[:, None]
    return ((primary != alternate).any(-1) & issued).any(-1)


def check_stage(label: str, stage: int, entry: dict, terminals: dict, spec: dict, bank: dict) -> tuple:
    key, channel = spec["streams"][label][stage]
    case = key+"-"+channel
    # Recover the archived manifest order used by the physical evaluator, not the generator's order.
    streams = [(name, i) for name, sequence in spec["streams"].items()
               for i, pair in enumerate(sequence) if pair == [key, channel]]
    require(label.endswith("-mixed") and set(streams) == {(label, stage), (label[:-5]+channel, stage)},
            "Unknown comparison channel")
    index = streams.index((label, stage))
    x = arrays(CACHE/"native"/label/f"stage{stage}.npz", entry["actions"],
               ("slots", "route_lattice", "lattice", "late", "last", "limited", "drop_level"))
    logs = read(BASE/"events"/label/f"stage{stage}.json", entry["events"])["lattice"]
    result = arrays(CACHE/"execution/native"/(case+".npz"), terminals,
                    ("index", "lookup", "success", "stops", "sent"))
    rows = bank["stages"][stage]
    require(len(logs) == len(rows["batches"]) == 4 and channel == rows["channel"] and
            result["lookup"].shape == (2, len(spec["arms"]), 100), case)
    lookup = {arm: result["lookup"][index, i] for i, arm in enumerate(spec["arms"])}
    live = x["slots"]
    hits, diff = {}, {}
    target = lookup["lattice"]
    t = result["stops"][target]
    require(np.array_equal(live, np.flatnonzero(t > 25)), "Changed planning cohort")
    for arm, ix in lookup.items():
        require(np.array_equal(result["index"][ix], np.arange(100)), "Different reset")
        hits[arm] = result["success"][ix].astype(int)
        require(np.array_equal(result["sent"][ix, :25], result["sent"][target, :25])
                and np.array_equal(np.minimum(result["stops"][ix], 26), np.minimum(t, 26))
                and np.array_equal(hits[arm][t <= 25], result["success"][target][t <= 25]),
                "Different initial phase")
        if arm in x:
            stop = result["stops"][ix]
            request = np.zeros(100, bool)
            request[live] = changed(x["lattice"], x[arm], t[live]-25, stop[live]-25)
            applied = changed(result["sent"][target], result["sent"][ix], t, stop)
            require(not np.any(applied & ~request), "Unexplained motor change")
            diff[arm] = applied & request
            summary = rows["arms"][arm]
            require(int(applied.sum()) == summary["changed"] and int(request.sum()) == summary["issued"],
                    "Changed commands")
        require(int(hits[arm].sum()) == rows["arms"][arm]["won"], "Different signed stream order")
    ids = np.zeros(100, dtype=int)
    ids[live] = x["route_lattice"]
    require(ids.tolist() == [v for bout in rows["batches"] for v in bout["selected"]],
            "Different trace of selected heads")
    return logs, channel, ids, hits, diff, t > 25


def stream(label: str, spec: dict, bank: dict, online: dict, physical: dict) -> dict:
    prior, timeline, versions = {}, [], {}
    details = []
    order = [v[1] for v in spec["streams"][label]]
    counts = Counter()
    for stage, entry in enumerate(online["streams"][label]):
        case = "-".join(spec["streams"][label][stage])
        logs, channel, ids, hits, diff, live = check_stage(
            label, stage, entry, physical["records"][case], spec, bank)
        repeated = channel in order[:stage]
        for j, log in enumerate(logs):
            t = stage*4+j
            first = repeated and j == 0
            rows = slice(25*j, 25*j+25)
            if first:
                counts["return_batches"] += 1
                counts["return_rows"] += 25
                counts["return_live"] += int(live[rows].sum())
                counts["return_supported"] += log["support"]
                delta = (hits["lattice"][rows]-hits["limited"][rows])
                counts["return_net"] += int(delta.sum())
                counts["return_saved"] += int((delta > 0).sum())
                counts["return_lost"] += int((delta < 0).sum())
                if live[rows].any():
                    counts["first_survivor_net"] += int(delta[live[rows]][0])
                counts["return_first_net"] += int(delta[0])
                counts["return_first_changed"] += int(diff["limited"][rows][0])
                counts["return_first_live"] += int(live[25*j])
                counts["returns_"+channel] += 1
            active = log["active"]
            route = ids[rows]
            if timeline:
                old = timeline[-1]
                require(old["next"] == active and log["stable"] == old["versions"]
                        and log["pending"] == old["temporary"], "Noncausal version chain")
            require(set(route) <= {0, *log["stable"], *log["pending"]}, "Route without version")
            for v in log["stable"]:
                head = versions[v]
                require(head == bank["heads"][str(v)] and head["admitted"] < t, "Unverified old head")
                if not head["depth"] or not head["index"]:
                    continue
                here = route == v
                rank = head["fit"]//4
                from_same = order[rank] == channel
                predates = rank < stage
                if v != active and here.any() and trace(channel, timeline, prior, t, v):
                    eligible = here & diff["limited"][rows] & diff["last"][rows]
                    if eligible.any():
                        d = hits["lattice"][rows]-hits["limited"][rows]
                        require(prior[channel, v] < stage*4, "Prior use must predate the return")
                        counts["reused"] += int(eligible.sum())
                        counts["original_net"] += int(d[eligible].sum())
                        counts["same_origin"] += int(eligible.sum())*int(from_same)
                        strict = eligible & diff["late"][rows] & first & from_same & predates
                        if strict.any():
                            counts["strict_"+channel] += int(strict.sum())
                            counts["strict_depth_"+str(head["depth"])] += int(strict.sum())
                            counts["versions"] += 1
                            counts["rows"] += int(strict.sum())
                            counts["saved"] += int((d[strict] > 0).sum())
                            counts["lost"] += int((d[strict] < 0).sum())
                            counts["highest_used"] += int((strict & diff["drop_level"][rows]).sum())
                            counts["highest_net"] += int((hits["lattice"][rows]-hits["drop_level"][rows])[strict].sum())
                            counts["first_row"] += int(strict[0])
                            counts["first_row_net"] += int(d[0])*int(strict[0])
                            counts["history_net"] += int((hits["lattice"][rows]-hits["last"][rows])[strict].sum())
                        details.append(dict(batch=t, channel=channel, version=v, depth=head["depth"],
                                            trained=head["fit"], previous=prior[channel, v],
                                            candidates=int(eligible.sum()), strict=int(strict.sum()),
                                            net=int(d[strict].sum())))
                if (here & diff["late"][rows] & diff["last"][rows]).any():
                    prior[channel, v] = t
            if "admit" in log:
                v = log["admit"]
                head = bank["heads"][str(v)]
                require(v in log["pending"] and head["admitted"] == t and head["fit"] < t
                        and timeline[head["fit"]]["fit"] == [head["index"], head["depth"], head["gain"]]
                        and v in timeline[head["fit"]]["temporary"], "Different fitted response")
                versions[v] = head
            timeline.append(dict(log, channel=channel, selected=route.tolist()))
    counts["batches"] = len({r["batch"] for r in details if r["strict"]})
    require(len(timeline) == 24 and counts["return_batches"] == 3 and
            counts["reused"] == bank["summary"]["revisit"]["effective_vs_limited"]["changed"]
            and counts["original_net"] == bank["summary"]["revisit"]["effective_vs_limited"]["net"],
            "Did not reproduce earlier counts")
    return dict(counts=dict(counts), batches=details)


def audit() -> dict:
    table = linked(BASE/"execution/outcomes.json", ANCHOR)
    physical = linked(BASE/"execution/receipts.json", table["receipt"])
    design = read(BASE/"execution/design.json", physical["design"])
    proof = linked(BASE/"checks.json", design["proof"])
    online = linked(BASE/"receipts.json", proof["receipt"])
    spec = read(BASE/"design.json", online["design"])
    require(physical["design"] == table["design"] and proof["design"] == online["design"]
            and spec["batch"] == 25 and design["arms"][:len(spec["arms"])] == spec["arms"], "Broken chain")
    out = {}
    for group in ("validation", "replication"):
        counts, streams = Counter(), {}
        for w in WEIGHTS:
            key = f"{group}-s{w}-mixed"
            streams[w] = stream(key, spec, table["streams"][key], online, physical)
            counts.update(streams[w]["counts"])
        out[group] = dict(counts=dict(counts), streams=streams)
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
