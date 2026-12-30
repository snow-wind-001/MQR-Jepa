"""Recompute and audit the PushCube development comparisons from per-episode data."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from typing import Any, Sequence

import numpy as np


DEFAULT = Path(__file__).resolve().parent / "results" / "mqr_jepa_v4" / "outcome_control"
HORIZONS = ("1", "3", "5")


def paired(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Exact two-sided sign flips including ties and paired percentile bootstrap by seed."""
    if not 2 <= len(a) == len(b) <= 20:
        raise ValueError("Expected two aligned arrays of 2 to 20 independent seeds")
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not np.isfinite(delta).all() or delta.shape != (len(a),):
        raise ValueError("Nonfinite or nonscalar seed result")
    null = np.zeros(1)
    for diff in delta:
        null = np.concatenate((null + diff, null - diff))
    indices = np.random.default_rng(38291).integers(0, len(a), (20_000, len(a)))
    ci = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
    return dict(a=mean(a), b=mean(b), per_seed_a=list(a), per_seed_b=list(b),
                gain=float(delta.mean()), differences=delta.tolist(), ci95=ci.tolist(),
                wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()),
                p_two=float((np.abs(null) >= abs(delta.sum()) - 1e-12).mean()))


def holm(values: Sequence[float]) -> list[float]:
    """Holm family-wise correction in the original comparison order."""
    out = [0.] * len(values)
    previous = 0.
    for rank, (idx, p) in enumerate(sorted(enumerate(values), key=lambda pair: pair[1])):
        if not 0 <= p <= 1:
            raise ValueError("Invalid probability")
        previous = min(1., max(previous, p * (len(values) - rank)))
        out[idx] = previous
    return out


def _require(test: bool, message: str) -> None:
    if not test:
        raise ValueError(message)


def _validate_branch(rows: list[dict], result: dict, *, detailed: bool) -> None:
    """Validate causal ordering, version lineage and same-decision replay consistency."""
    if "backbone_unchanged" not in result:
        _require(all("ring_id" not in r for r in rows), "Invalid frozen arm")
        return
    _require(result["backbone_unchanged"], "Base changed")
    versions = {}
    for t in result["trials"]:
        positions = [v["episode"] for v in t["future"]]
        _require(all(t["proposed_after"] < pos <= len(rows) for pos in positions)
                 and positions == sorted(set(positions)), "Invalid future split")
        for v in t["future"]:
            factual = rows[v["episode"] - 1]
            _require(v["side"] == factual["side"] and v["success"] == factual["success"]
                     and not factual["used"] and factual["shadow"] is not None, "Shadow affected control")
            actual_after = .5 * (1 + factual["shadow"] * factual["side"])
            gain = (factual["p_parent"] - v["success"])**2 - (actual_after - v["success"])**2
            _require(abs(gain - v["gain"]) < 1e-10 and abs(actual_after - v["after"]) < 1e-10,
                     "Stale held-out prediction")
        if t["status"] == "accepted":
            checks = t["future"]
            _require(len(checks) >= 2 and positions[-1] == t["confirmed_after"]
                     and any(v["changes_option"] for v in checks)
                     and all((v["after"] > .5) == v["success"] and v["after"] != .5 for v in checks)
                     and mean(v["gain"] for v in checks) >= .05, "Invalid admission")
            if "new_ring" in t:
                _require(t["new_ring"] not in versions, "Reused ring id on allocation")
                versions[t["new_ring"]] = (t["candidate_version"], t["confirmed_after"])
    previous = 1
    for row in rows:
        _require(row["rings_before"] == previous and 0 <= row["rings_after"] - previous <= 1,
                 "Invalid ring count")
        previous = row["rings_after"]
        if not row["ring_id"]:
            _require("replay" not in row, "Spurious ring attribution")
            continue
        signature, step = versions[row["ring_id"]]
        replay = row["replay"]
        _require(row["used"] and row["reads"] > 0 and step <= row["index"] and signature == row["version"]
                 and row["rings_before"] > row["ring_id"] and replay["exact"], "Unverified live ring")
        _require(replay["success_delta"] == int(row["success"]) - int(replay["off_success"])
                 and replay["changed"] == (replay["max_delta"] > 1e-6)
                 and (replay["changed"] or not replay["success_delta"]), "Invalid action intervention")
        if detailed:
            for h in HORIZONS:
                n = max(0, row["steps"] + 1 - int(h))
                score = row["jepa"].get(h, {})
                _require(score.get("starts", 0) == n, "Wrong forecast mask")
    _require(previous == 1 + len(versions) == result["model"]["n_rings"], "Missing committed ring")


def load_run(path: Path, plan: dict, run: str, *, dev: bool = False) -> dict:
    """Fail closed on protocol mismatches, while retaining failed shortcut diagnostics."""
    spec = plan["runs"][run]
    seeds = plan["dev" if dev else "seeds"]
    raw = json.loads(gzip.decompress(path.read_bytes()))
    _require(raw["files"] == plan["files"] and raw["protocol"] == spec["protocol"]
             and raw["episodes_per_phase"] == spec["n"] and list(raw["arms"]) == spec["arms"],
             "Mismatched experiment definition")
    _require(raw["seeds"] == seeds == [r["seed"] for r in raw["records"]] and len(set(seeds)) == len(seeds),
             "Mismatched seed set")
    for record in raw["records"]:
        seed = record["seed"]
        expected = [p["name"] for p in record["phases"] for _ in range(p["n_episodes"])]
        audit = record["integrity"]
        _require(audit["integrity_passed"] and not audit["exact_overlap"]
                 and audit["unique_paths"] == len(expected) and audit["unique_paths_pct"] == 100,
                 "Source or revisit overlap")
        _require(record["eval_seed"] == seed * 1009 + (273 if run == "matched" else 53)
                 and record["preflight"]["seed"] == seed * 1009 + 211
                 and record["preflight"]["max_shortcut_acc"] == .55, "Invalid evaluation seeds or audit")
        _require(list(record["arms"]) == spec["arms"], "Missing arm")
        for arm, result in record["arms"].items():
            rows = result["rows"]
            _require([r["phase"] for r in rows] == expected and [r["index"] for r in rows] == list(range(len(rows)))
                     and all(0 < r["steps"] <= 65 and not (r["success"] and r["wall"]) for r in rows),
                     "Truncated or inconsistent closed loop")
            _validate_branch(rows, result, detailed=arm == "full")
        full = record["arms"]["full"]["rows"]
        _require(len({r["history_key"] for r in full}) == len(full), "Duplicate prefix")
    return raw


def value(row: dict, arm: str, metric: str) -> float:
    if metric == "negative_brier":
        chosen = "p_parent" if arm == "disabled" else "p"
        return -(row[chosen] - row["success"])**2
    if metric != "success":
        raise ValueError(metric)
    if arm.startswith("servo_"):
        return float(row["servo_pair"][arm[6:]]["success"])
    if arm == "disabled" and row["ring_id"]:
        return float(row["replay"]["off_success"])
    return float(row["success"])


def seed_scores(data: dict, phases: str, arm: str, metric: str = "success") -> list[float]:
    """Average within each phase first, including every inactive episode."""
    source = "full" if arm == "disabled" or arm.startswith("servo_") else arm
    values = []
    for rec in data["records"]:
        rows = rec["arms"][source]["rows"]
        values.append(mean(mean(value(r, arm, metric) for r in rows if r["phase"] == p)
                           for p in phases.split()))
    return values


def primary_tests(datasets: dict, plan: dict) -> list[dict]:
    """Apply the single family in protocol.json to independent development replications."""
    results = []
    for run, phases, a, b, metric in plan["tests"]:
        data = datasets[run]
        scores = paired(seed_scores(data, phases, a, metric), seed_scores(data, phases, b, metric))
        results.append(dict(run=run, phases=phases, left=a, right=b, metric=metric, **scores))
    for result, adjusted in zip(results, holm([r["p_two"] for r in results])):
        result["p_holm"] = adjusted
    return results


def _average(values) -> float | None:
    items = list(values)
    return mean(items) if items else None


def ring_effect(rows: list[dict]) -> dict:
    """Separate selected episodes from unconditional effects and from the shadow trials."""
    active = [r for r in rows if r["ring_id"]]
    pairs = [r["replay"] for r in active]
    endpoints = [p["endpoint"] for p in pairs if p["endpoint"] is not None]
    prediction = {}
    for subset, episodes in (("all_active", active), ("delivered", [r for r in active if r["delivered"]])):
        prediction[subset] = dict(n=len(episodes), **{
            branch: _average((r[field] - r["success"])**2 for r in episodes)
            for branch, field in (("on", "p"), ("off", "p_parent"))})
    horizons = {}
    for h in HORIZONS:
        scores = [r["jepa"][h] for r in active if h in r["jepa"]]
        horizons[h] = dict(n=len(scores), starts=sum(s["starts"] for s in scores),
                           off=_average(s["off"] for s in scores), on=_average(s["on"] for s in scores),
                           max_delta=max((abs(s["off"] - s["on"]) for s in scores), default=None))
    return dict(n=len(rows), active=len(active), exact=sum(p["exact"] for p in pairs),
                changed=sum(p["changed"] for p in pairs), first_changed=sum(p["first_delta"] > 1e-6 for p in pairs),
                success_on=sum(r["success"] for r in active), success_off=sum(p["off_success"] for p in pairs),
                wins=sum(p["success_delta"] == 1 for p in pairs), losses=sum(p["success_delta"] == -1 for p in pairs),
                net=sum(p["success_delta"] for p in pairs),
                max_action_delta=max((p["max_delta"] for p in pairs), default=None),
                brier=prediction, jepa=horizons,
                endpoint=dict(n=len(endpoints), on=_average(e["on"] for e in endpoints),
                              off=_average(e["off"] for e in endpoints)))


def physical_effect(rows: list[dict]) -> dict:
    """Episode-equal velocity MSE and micro-averaged contact detection from pre-step forecasts."""
    result = {}
    for name in ("full", "free", "fixed", "fixed_response"):
        runs = [r if name == "full" else r["servo_pair"][name] for r in rows]
        result[name] = dict(n=len(runs), success=sum(r["success"] for r in runs), wall=sum(r["wall"] for r in runs),
                            contact=sum(r["impacts"] > 0 for r in runs), steps=mean(r["steps"] for r in runs),
                            changed=sum(r.get("max_delta", 0.) > 1e-6 for r in runs),
                            success_by_20=sum(r["success"] and r["steps"] <= 20 for r in runs))
    forecasts = [r["forecast"] for r in rows]
    tp, fp, fn = (sum(f[field] for f in forecasts) for field in ("tp", "fp", "fn"))
    result["detection"] = dict(tp=tp, fp=fp, fn=fn, recall=tp/max(tp+fn, 1), precision=tp/max(tp+fp, 1))
    result["mse"] = {field: _average(f[field] for f in forecasts if f[field] is not None)
                     for field in forecasts[0] if field not in ("tp", "fp", "fn")}
    return result


def rows_for(data: dict, arm: str, phases: Sequence[str] | None = None) -> list[dict]:
    return [row for rec in data["records"] for row in rec["arms"][arm]["rows"]
            if not phases or row["phase"] in phases]


def seed_details(rec: dict) -> dict:
    arm = rec["arms"]["full"]
    rows = arm["rows"]
    trials = arm["trials"]
    check = arm["revisit"]
    before = {(r["ring_id"], r["version"]) for r in rows if r["phase"] == "D" and r["ring_id"]}
    gap = [r for r in rows if r["phase"] in ("N", "A_revisit", "A3")]
    silent = gap and not any(r["ring_id"] or r["checked"] or r["reads"] for r in gap)
    repeated = [r for r in rows if r["phase"] == "D_revisit" and (r["ring_id"], r["version"]) in before]
    _require(check["clean"] == (len(repeated) if silent else 0), "Dormancy discrepancy")
    return dict(seed=rec["seed"], cache=rec["source"]["state_file_sha256"], passed=rec["preflight"]["antishortcut_passed"],
                overlap=rec["integrity"]["exact_overlap"], unique=rec["integrity"]["unique_paths"],
                checks=len(trials), growth=[t["confirmed_after"] for t in trials if "new_ring" in t],
                accepted=[t["confirmed_after"] for t in trials if t["status"] == "accepted"],
                retired=[t["retired_after"] for t in trials if "retired_after" in t],
                revisit=check, added=arm["model"]["added_params"], contexts=arm["contexts"],
                initial=arm["initial"], final=arm["final"], peak_bytes=arm["peak_bytes"],
                update_p95_ms=float(np.percentile([r["update_ms"] for r in rows], 95)),
                update_max_ms=max(r["update_ms"] for r in rows),
                ring=ring_effect(rows))


def summarize(data: dict) -> dict:
    phases = [p["name"] for p in data["records"][0]["phases"]]
    full = rows_for(data, "full")
    seeds = [seed_details(rec) for rec in data["records"]]
    rates, counts = {}, {}
    for name in data["arms"]:
        scores, totals = {}, {}
        for p in phases:
            items = rows_for(data, name, [p])
            scores[p] = mean(seed_scores(data, p, name))
            totals[p] = sum(r["success"] for r in items)
        rates[name], counts[name] = scores, totals
    details = {}
    for p in phases:
        items = rows_for(data, "full", [p])
        first = [next(r for r in rec["arms"]["full"]["rows"] if r["phase"] == p)
                 for rec in data["records"]]
        details[p] = dict(n=len(items), first=sum(r["success"] for r in first),
                          correct=sum(r["correct_side"] for r in items), failures_to_execute=sum(
                              r["correct_side"] and not r["success"] for r in items),
                          wall=sum(r["wall"] for r in items), motion_fallback=sum(not r["flow_ok"] for r in items),
                          checked=sum(r["checked"] for r in items), reads=sum(r["reads"] for r in items),
                          additions=sum(r["rings_after"] - r["rings_before"] for r in items),
                          ring=ring_effect(items))
        if p in ("C", "E"):
            details[p]["physical"] = physical_effect(items)
        mirrors = [r["mirror"] for r in items if "mirror" in r]
        if mirrors:
            details[p]["mirror"] = dict(n=len(mirrors), changed=sum(m["reward_changed"] for m in mirrors),
                                        max_delta=max(m["max_delta"] for m in mirrors))
    aliases = {}
    for other in ("sum", "no_innovation", "actor", "memory_poly", "no_routing"):
        if other in data["arms"]:
            controls = rows_for(data, other)
            aliases[other] = dict(n=len(controls), same_actions=sum(
                r["actions_sha256"] == b["actions_sha256"] for r, b in zip(full, controls)),
                same_success=sum(r["success"] == b["success"] for r, b in zip(full, controls)))
    timing = {key: np.percentile([r[key] for r in full], [50, 95, 100]).tolist()
              for key in ("infer_ms", "update_ms", "action_ms")}
    return dict(seeds=seeds, rates=rates, counts=counts, details=details, timing=timing,
                trial_status=Counter(t["status"] for rec in data["records"] for t in rec["arms"]["full"]["trials"]),
                ring=ring_effect(full), same_as_full=aliases,
                clean_seeds=sum(s["revisit"]["clean"] > 0 for s in seeds),
                clean_episodes=sum(s["revisit"]["clean"] for s in seeds),
                clean_changed=sum(s["revisit"]["changed"] for s in seeds),
                clean_net=sum(s["revisit"]["net"] for s in seeds))


def combine(root: Path, dev: bool = False) -> dict:
    plan = json.loads((root / "protocol.json").read_text())
    group = "dev" if dev else "replication"
    paths = {k: root / f"{group}_{k}.json.gz" for k in plan["runs"]}
    data = {k: load_run(path, plan, k, dev=dev) for k, path in paths.items()}
    reference = data["short"]["records"]
    for raw in data.values():
        for a, b in zip(reference, raw["records"]):
            _require(a["source"] == b["source"] and a["preflight"] == b["preflight"],
                     "Unmatched source or audit across lengths")
    audits = {str(r["seed"]): r["preflight"] for r in reference}
    return dict(group=group, torch=data["short"]["torch"], mujoco=data["short"]["mujoco"],
                files={path.name: sha256(path.read_bytes()).hexdigest() for path in paths.values()},
                preflight=audits, passed=sum(a["antishortcut_passed"] for a in audits.values()),
                comparison=[] if dev else primary_tests(data, plan),
                summaries={name: summarize(d) for name, d in data.items()})


def verify_all(root: Path = DEFAULT) -> None:
    """Read-only check of study inputs, matched checkpoints and all released summaries."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import mqr_jepa_outcome_audit as audit, mqr_jepa_outcome_pairs as pairs
    from analysis import mqr_jepa_outcome_memory as memory
    from analysis import mqr_jepa_outcome_readout as readout
    from analysis import mqr_jepa_outcome_capacity as capacity
    from experiments import mqr_jepa_outcome_actuation as actuation
    from experiments import mqr_jepa_outcome_control as study, mqr_jepa_outcome_prediction as prediction
    from mqr.jepa import push_controller

    def digest(module) -> str:
        return sha256(Path(module.__file__).read_bytes()).hexdigest()

    def load(name: str) -> dict:
        return json.loads(gzip.decompress((root / (name + ".json.gz")).read_bytes()))

    def check(name: str, recomputed: dict) -> None:
        saved = json.loads((root / (name + ".json")).read_text())
        _require(saved == json.loads(json.dumps(recomputed, allow_nan=False)), f"Summary mismatch: {name}")
        print("verified", name)

    files = study._file_hashes()
    primary = json.loads((root / "protocol.json").read_text())
    confirm = json.loads((root / "actuation_protocol.json").read_text())
    _require(files == primary["files"] and confirm["files"] == actuation._sources(), "Source drift")
    caches = {}
    for cohort in ("dev", "replication", "confirmation"):
        if cohort != "confirmation":
            result = combine(root, dev=cohort == "dev")
            check(cohort + "_summary", result)
            caches[cohort] = [(r["seed"], r["cache"]) for r in result["summaries"]["short"]["seeds"]]
        for suffix in (("calibrated",) if cohort == "confirmation" else ("actuation", "calibrated")):
            name = f"{cohort}_{suffix}"
            raw = load(name)
            _require(raw["source_hashes"] == files and raw["files"] == confirm["files"],
                     "Control or intervention drift")
            refs = [(r["seed"], r["model"]) for r in raw["records"]]
            if cohort == "confirmation":
                _require(raw["seeds"] == confirm["seeds"] == list(actuation.CONFIRMATION)
                         and raw["n"] == confirm["n"], "Invalid confirmation")
                caches[cohort] = refs
            _require(caches[cohort] == refs and [s for s, _ in refs] == raw["seeds"], "Changed sources")
            for rec in raw["records"]:
                _require(len(rec["rows"]) == 9 * raw["n"] and rec["integrity"]["integrity_passed"],
                         "Invalid stream")
                for row in rec["rows"]:
                    if row["phase"] in actuation.PHASES:
                        pair = row["pair"]
                        if suffix == "calibrated":
                            _require(all(list(arms) == confirm["arms"] for arms in pair.values()), "Missing arms")
                        actuation._validate_pair(pair, row["live"], "normal" if row["sign"] == 1 else "reversed")
            results = actuation.summarize(raw["records"])
            if suffix == "calibrated":
                _require(list(results["comparisons"]) == confirm["tests"], "Changed comparisons")
            check(name, results)
        if cohort != "replication":
            raw = load(cohort + "_pairs")
            _require(raw["script_sha256"] == digest(pairs) and raw["audit_sha256"] == digest(audit)
                     and raw["files"] == files and caches[cohort] == [(r["seed"], r["model"]) for r in raw["records"]],
                     "Mismatch in mirrored histories")
            check(cohort + "_pairs", pairs.summarize(raw["records"]))
    fixed = load("fixed_pairs")
    _require(fixed["script_sha256"] == digest(audit) and fixed["controller_sha256"] == digest(push_controller)
             and caches["replication"] == [(r["seed"], r["model"]) for r in fixed["records"]], "Audit drift")
    check("fixed_pairs_summary", audit.summarize(fixed["records"]))
    raw = load("prediction_ablation")
    _require(raw["script_sha256"] == digest(prediction) and raw["source_hashes"] == files, "Loss ablation drift")
    originals = load("replication_short")["records"]
    for rec, old in zip(raw["records"], originals, strict=True):
        _require(rec["seed"] == old["seed"] and rec["key"] == old["source"]["key"]
                 and rec["source"]["config"]["w_pred"] == 0, "Mismatched prediction intervention")
        for row, ref in zip(rec["arms"]["joint"], old["arms"]["full"]["rows"], strict=True):
            _require(row["same_actions"] and row["success"] == ref["success"], "Failed joint replay")
    check("prediction_summary", prediction.summarize(raw["records"]))
    memory.verify(root)
    readout.verify(root)
    capacity.verify(root)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=DEFAULT)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--verify-all", action="store_true", help="Read-only check of all outcomes and comparisons")
    args = p.parse_args()
    if args.verify_all:
        verify_all(args.directory)
        return
    result = combine(args.directory, dev=args.dev)
    path = args.directory / (result["group"] + "_summary.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path, result["passed"], "passed shortcut checks")
    for key, summary in result["summaries"].items():
        print(key, summary["counts"]["full"], summary["clean_seeds"], "clean reuse seeds")
    for r in result["comparison"]:
        print(r["run"], r["phases"], r["left"], r["right"], r["metric"],
              f"{r['gain']:+.5f}", f"p_Holm={r['p_holm']:.6g}")


if __name__ == "__main__":
    main()
