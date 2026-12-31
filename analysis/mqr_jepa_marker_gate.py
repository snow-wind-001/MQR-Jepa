"""Recalculate E1 eligibility from signed development outcomes only. No torch or public inputs."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read

OUT = ROOT / "analysis/results/mqr_jepa_v4/route_a/e1_development/secants"
CACHE = ROOT / ".external/jepa-study/cache/secants/native"
NAMES = ("direct", "ring", "uniform", "swap", "sum", "instant", "lag", "command", "vision",
         "scalar", "plain", "reverse", "goal")
KEYS = tuple(f"diagnostic-{i:03}" for i in range(48))


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def verified(path: Path) -> dict:
    check(read(path.with_suffix(".verified.json")) == dict(record=sha(path)), "Unverified "+str(path))
    return read(path)


def snapshot() -> dict:
    """Preflight all seals before reading any scores or raw development outcomes."""
    files = [OUT / "marker_control.json"]
    for task in TASKS:
        parent = OUT / task
        for label in ("inputs", "mesa", "mesa/completion", "mesa/finish", "mesa/marker", "mesa/marker/control"):
            tags = {"mesa/marker": ("requests", "audit"), "mesa/marker/control": ("submitted", "outcomes")}
            files.extend(parent / label / (tag+".json") for tag in tags.get(label, ("submitted", "audit")))
    check(all(p.with_suffix(".verified.json").is_file() for p in files), "Incomplete four-task receipts")
    hashes = {str(p.relative_to(OUT)): sha(p) for p in files}
    for p in files:
        check(read(p.with_suffix(".verified.json")) == dict(record=hashes[str(p.relative_to(OUT))]),
              "Changed "+str(p))
    return hashes


def panel(task: str) -> dict:
    """Check the identities, input split, training weights and chained task-level receipts."""
    root = OUT / task
    marker = root / "mesa/marker"
    control = marker / "control"
    source, spec = read(marker / "design.json"), read(control / "design.json")
    check(spec["task"] == source["source"]["task"] == task
          and source["source"]["pilot"] == spec["pilot"] == 0
          and spec["names"] == source["methods"] == list(NAMES), "Wrong method or panel")
    for part in (source, source["source"], spec):
        check(all(sha(ROOT / f) == h for f, h in part["code"].items()), "Changed producer")
    for d, submit, review, field in (("inputs", "submitted", "audit", "source"),
                                     ("mesa", "submitted", "audit", "submitted"),
                                     ("mesa/completion", "submitted", "audit", "submitted"),
                                     ("mesa/finish", "submitted", "audit", "submitted"),
                                     ("mesa/marker", "requests", "audit", "source"),
                                     ("mesa/marker/control", "submitted", "outcomes", "source")):
        folder = root / d
        receipt = read(folder / (submit+".json"))
        result = read(folder / (review+".json"))
        check(receipt["design"] == sha(folder / "design.json") and result[field] == sha(folder / (submit+".json")),
              "Broken receipt chain "+d)
        if d.startswith("mesa/marker"):
            check(sorted(receipt["batches"]) == list(KEYS), "Missing diagnostic groups")
        if review == "audit":
            check(receipt["batches"].keys() == result["batches"].keys(), "Incomplete review")
    references = {k: sha(root / "mesa/finish" / (v+".json")) for k, v in
                  (("design", "design"), ("outcomes", "submitted"), ("audit", "audit"))}
    references.update(inputs=sha(root / "inputs/design.json"), plans=sha(root / "mesa/completion/submitted.json"))
    parents = {k: sha(root / "mesa/completion" / (k+".json")) for k in ("design", "submitted", "audit")}
    check(spec["reference"] == references and source["source"]["parents"] == parents
          and spec["proposals"] == sha(marker / "design.json")
          and spec["audit"] == sha(marker / "audit.json"), "Wrong task references")
    inputs = read(root / "inputs/design.json")
    for label, field, parent in (("mesa", "input", "inputs"), ("mesa/completion", "parents", "mesa"),
                                 ("mesa/finish", "plans", "mesa/completion")):
        bound = read(root / label / "design.json")
        expected = {k: sha(root / parent / (k+".json")) for k in ("design", "submitted", "audit")}
        check(bound[field] == expected and bound["task"] == task and not bound["nvidia"]
              and bound["pilot"] == 0 and all(sha(ROOT / k) == h for k, h in bound["code"].items()),
              "Changed observation, physical prefix or replan")
    origins = np.asarray(inputs["origins"])
    check(inputs["task"] == task and inputs["pilot"] == 0 and origins.shape == (1920, 2)
          and origins.dtype.kind in "iu" and len(np.unique(origins[:, 0])) == 1920,
          "Source overlap or size error")
    plan = {k: origins[1152+16*i:1168+16*i].tolist() for i, k in enumerate(KEYS)}
    expected = {k: [TRAIN[i % 3], plan[k]] for i, k in enumerate(KEYS)}
    check(spec["origins"] == plan and source["source"]["sources"] == expected
          and all(inputs["weights"][k] == expected[k][0] for k in KEYS), "Wrong batch assignment")
    book = read(control / "outcomes.json")
    with np.load(CACHE / task / "mesa/marker/control/outcomes.npz", allow_pickle=False) as archive:
        check(set(archive.files) == set(book["arrays"]) and len(archive.files) == len(book["arrays"]),
              "Missing or duplicate outcomes")
        rows = {k: archive[k] for k in archive.files}
    check({k: digest(v) for k, v in rows.items()} == book["arrays"], "Changed outcome bytes")
    check(np.array_equal(rows["origins"], origins[1152:])
          and np.array_equal(rows["weight"], np.repeat(np.tile(TRAIN, 16), 16)), "Wrong outcome order")
    return rows


def recompute(rows: dict) -> dict:
    """Independent counts for every intervention, in fixed published weight order."""
    y, w = rows["success"], rows["weight"]
    live, stop = rows["live"], rows["stop"]
    check(y.shape == stop.shape == (768, len(NAMES)) and y.dtype == bool and live.dtype == bool
          and w.shape == live.shape == (768,) and w.dtype.kind in "iu"
          and all(int((w == t).sum()) == 256 for t in TRAIN), "Unbalanced or invalid panel")
    check(stop.dtype.kind in "iu" and np.all((stop >= 1) & (stop <= 50)) and np.all(y | (stop == 50))
          and np.array_equal(stop > 25, np.broadcast_to(live[:, None], y.shape))
          and np.all(stop[~live] == stop[~live, :1]), "Unequal prefixes or missing final hits")
    check(np.all((y == y[:, :1]) | rows["direct_sent"])
          and np.all(~rows["direct_sent"] | rows["direct_plan"])
          and np.all(~rows["direct_plan"] | rows["eligible"])
          and np.all(~rows["eligible"][~live]), "Changed outcome without intervention")
    stats = {}
    for j, name in enumerate(NAMES):
        win = y[:, j]
        stats[name] = dict(success=int(win.sum()), after=int(win[live].sum()),
                           weights=[int(win[w == t].sum()) for t in TRAIN])
        for tag, ref in (("direct", 0), ("ring", 1)):
            stats[name][tag] = dict(saved=int(np.count_nonzero(win & ~y[:, ref])),
                                    lost=int(np.count_nonzero(~win & y[:, ref])))
    return stats


def verify_stats(stats: dict, report: dict) -> None:
    check(set(stats) == set(report["controls"]), "Wrong control list")
    for name, expected in stats.items():
        row = report["controls"][name]
        check(all(row[k] == expected[k] for k in ("success", "after", "weights"))
              and all(row["vs_"+tag][key] == expected[tag][key] for tag in ("ring", "direct")
                      for key in ("saved", "lost")), "Changed count "+name)


def decision(by_task: dict) -> dict:
    """Use exactly the predeclared signs. No p-value, screen, or auxiliary score is added."""
    check(set(by_task) == set(TASKS), "Missing task")
    net, weights = {}, np.zeros(3, dtype=np.int64)
    for task in TASKS:
        ring, direct = (by_task[task][name] for name in ("ring", "direct"))
        inc = np.subtract(ring["weights"], direct["weights"])
        net[task] = ring["direct"]["saved"] - ring["direct"]["lost"]
        check(inc.shape == (3,) and net[task] == ring["success"]-direct["success"] == int(inc.sum()),
              "Weight totals disagree")
        weights += inc
    total = sum(net.values())
    return dict(task=net, weights=weights.tolist(), net=total,
                advance=bool(total > 0 and min(net.values()) >= 0 and (weights > 0).sum() >= 2))


def recalculate() -> dict:
    receipts = snapshot()
    full = read(OUT / "marker_control.json")
    check(full["receipts"] == {t: receipts[t+"/mesa/marker/control/outcomes.json"] for t in TASKS}
          and set(full["tasks"]) == set(TASKS), "Unmatched joint study")
    values = {}
    for task in TASKS:
        rows = panel(task)
        table = read(OUT / task / "mesa/marker/control/outcomes.json")["summary"]
        check(table == full["tasks"][task], "Changed task summary")
        values[task] = recompute(rows)
        verify_stats(values[task], table)
    totals = {}
    for name in NAMES:
        groups = [v[name] for v in values.values()]
        counts = {k: sum(v[k] for v in groups) for k in ("success", "after")}
        counts["weights"] = np.sum([v["weights"] for v in groups], axis=0).tolist()
        for tag in ("direct", "ring"):
            counts[tag] = {k: sum(v[tag][k] for v in groups) for k in ("saved", "lost")}
        totals[name] = counts
    verify_stats(totals, full["total"])
    for name in set(NAMES) - {"ring"}:
        e, reference = full["effects"][name], totals[name]
        check(e["weights"] == np.subtract(totals["ring"]["weights"], reference["weights"]).tolist()
              and e["saved"] == reference["ring"]["lost"] and e["lost"] == reference["ring"]["saved"]
              and e["net"] == e["saved"] - e["lost"] == sum(e["weights"]), "Changed contrast")
    result = decision(values)
    check(full["advance"] is result["advance"] and full["effects"]["direct"]["net"] == result["net"]
          and snapshot() == receipts, "Inconsistent admission or changed records")
    files = [Path(__file__), ROOT / "test_mqr_jepa_marker_gate.py"]
    return dict(**result, observations=3072, receipts=receipts, tasks=values, total=totals,
                code={str(f.relative_to(ROOT)): sha(f) for f in files})


def admitted() -> str:
    """Call before any public panel selection, model binding or access to evaluation records."""
    path = OUT / "marker_gate.json"
    report = verified(path)
    check(report == recalculate() and report["advance"], "Marker study did not pass the development gate")
    return sha(path)


def write(path: Path, values: dict) -> None:
    with path.open("x", encoding="utf-8") as f:
        json.dump(values, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = recalculate()
    dest = OUT / "marker_gate.json"
    if args.verify:
        check(read(dest) == result, "Admission changed")
        write(dest.with_suffix(".verified.json"), dict(record=sha(dest)))
    else:
        write(dest, result)
    print("Verified four-task marker gate")
