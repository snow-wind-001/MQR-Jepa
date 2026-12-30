"""Audit the paired projector factorial and source-JEPA feedback calibration studies."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_probe_audit import _outcome_means, compact, SETTINGS
from analysis.mqr_jepa_route_a_audit import (
    RESULTS, check_files, check_integrity, check_outcomes, family, p1, read, require,
)
from experiments import mqr_jepa_projector_transfer as projection
from experiments import mqr_jepa_response_memory as tangent
from experiments.mqr_jepa_probe_response import protocol


def verify_panel(panel: dict, setting: str, anchor: dict, methods: set) -> dict:
    """All controller variants within the same source use shared probe and Direct trajectories."""
    check_integrity(panel["integrity"])
    require(panel["protocol"] == protocol(setting), "Physics mismatch")
    require(panel["start_keys"] == anchor["start_keys"], "Unmatched probe starts")
    labels = panel["labels_evaluation_only"]
    regimes = list(protocol(setting))[1:]
    require(labels == ["nominal"] * 12 + [g for g in regimes for _ in range(8)], "Unbalanced episodes")
    arms = panel["arms"]
    require(set(arms) == methods, "Incomplete comparison")
    direct = arms["quiet_direct"]
    result = {}
    for name, record in arms.items():
        info = _outcome_means(record, direct, labels, regimes)
        expected = (np.asarray(record["gains"]) * direct["first_actions"]).clip(-1, 1)
        require(np.max(np.abs(expected - record["first_actions"])) < 2e-6, "First action not transformed")
        initial, adapted = [np.asarray(r["outcomes"])[12:, 0] for r in (direct, record)]
        info["rescued"] = int(sum(adapted > initial))
        info["harmed"] = int(sum(adapted < initial))
        info["net_gain"] = float((adapted - initial).mean())
        result[name] = info
    return result


def same_outcomes(a: dict, b: dict) -> None:
    for k in ("outcomes", "steps", "first_actions", "gains", "enabled", "ratios", "predictions"):
        require(a[k] == b[k], f"Non-replicating {k}")


def bundle(per_seed: dict) -> dict:
    output = {}
    for arm, table in per_seed.items():
        output[arm] = {setting: {m: compact(rows) for m, rows in methods.items()}
                       for setting, methods in table.items()}
    return output


def describe_projection(root: Path, seeds: tuple) -> dict:
    stats = {a: [] for a in projection.ARMS}
    panels = {a: {s: {k: [] for k in projection.METHODS} for s in SETTINGS} for a in projection.ARMS}
    files = {}
    models = {}
    for seed in seeds:
        models[seed] = {}
        source = read(root / "source_terms" / f"source-{seed}-full.json")
        previous = {s: read(root / "response" / f"response-{seed}-{s}.json") for s in SETTINGS}
        for arm in projection.ARMS:
            path = root / "projector" / f"projector-{seed}-{arm}.json"
            r = read(path)
            files[path.name] = sha256(path.read_bytes()).hexdigest()
            check_files(r["file_sha256"])
            check_integrity(r["integrity"])
            norm = "hidden_layer" if arm.endswith("hidden") else "none"
            require(r["source"]["config"] == asdict(p1.RouteAP1Config(projector_norm=norm)), "Projector config")
            require((r["source"]["normalization"] is not None) == arm.startswith("scaled"), "Wrong scale")
            require((r["seed"], r["arm"], r["split"], r["source"]["steps"]) == (seed, arm, "dev", 160),
                    "Unmatched source budget")
            require([r[k] for k in ("torch", "mujoco", "gpu_uuid")] ==
                    [source[k] for k in ("torch", "mujoco", "gpu_uuid")], "Runtime mismatch")
            require(r["random_trials_sha256"] == source["open_loop_sha256"], "Random trial mismatch")
            require(r["source_trials"] == 32 and r["target_demonstrations"] == 0, "Wrong target budget")
            outcomes = np.asarray(r["heldout_direct"])
            check_outcomes(outcomes, 24, outcomes[:, 0].mean())
            if arm.endswith("hidden"):
                orig = read(root / "features" / f"features-{seed}-{arm.split('_')[0]}_sadl.json")
                require(orig["source"]["source_key"] == r["source"]["source_key"]
                        and orig["policies"]["direct"]["outcomes"] == r["heldout_direct"]
                        and orig["metrics"] == r["metrics"], "Original source replication failed")
            models[seed][arm] = r["trained_model_sha256"]
            values = {"parameters": r["parameters"], "rank_z": r["metrics"]["eff_rank_Z"],
                      "direct": float(outcomes[:, 0].mean()), "action_r2": r["probes"]["expert_action_z"]["r2"]}
            for h in ("1", "3", "5"):
                q = r["random_plans"][h]
                values.update({f"motion_{h}_r2": q["z_plan"]["r2"],
                               f"predict_{h}": q["normalized_error"]["full"],
                               f"shuffle_gap_{h}": q["normalized_error"]["shuffled_m"] - q["normalized_error"]["full"]})
            for setting in SETTINGS:
                panel = r["panels"][setting]
                results = verify_panel(panel, setting, previous[setting], set(projection.METHODS))
                for m, row in results.items():
                    if arm == "raw_hidden":
                        same_outcomes(panel["arms"][m], previous[setting]["arms"][m])
                    panels[arm][setting][m].append(row)
                for m in ("quiet_direct", "jepa_ring", "velocity_sum", "frame4"):
                    values[setting + "/" + m] = results[m]["success"]
                values[setting + "/jepa_gain"] = results["jepa_ring"]["net_gain"]
            stats[arm].append(values)
    contrasts = {}
    for key in stats["raw_hidden"][0]:
        a, b, c, d = [np.array([r[key] for r in stats[name]]) for name in projection.ARMS]
        for label, delta in (("scaled_minus_raw", .5 * ((b - a) + (d - c))),
                             ("none_minus_hidden", .5 * ((c - a) + (d - b))),
                             ("interaction", (d - c) - (b - a))):
            contrasts.setdefault(label, {})[key] = {"per_seed": delta.tolist(), "mean": float(delta.mean())}
    return {"split": "dev", "seeds": seeds, "input_sha256": files, "models": models,
            "per_seed": stats, "means": {k: compact(rows) for k, rows in stats.items()},
            "factorial_contrasts": contrasts, "panel_means": bundle(panels)}


def describe_memory(root: Path, seeds: tuple) -> dict:
    methods = {"quiet_direct", *tangent.METHODS}
    comparators = ("old_projection", "old_velocity_sum", "frame4")
    stats = {a: {s: {k: [] for k in (*sorted(methods), *comparators)} for s in SETTINGS} for a in tangent.ARMS}
    files, cosine_gaps, outcome_delta = {}, [], []
    for seed in seeds:
        for arm in tangent.ARMS:
            path = root / "response_memory" / f"response-memory-{seed}-{arm}.json"
            r = read(path)
            files[path.name] = sha256(path.read_bytes()).hexdigest()
            check_files(r["file_sha256"])
            require((r["seed"], r["arm"], r["split"]) == (seed, arm, "dev"), "Wrong response memory cell")
            require(r["filter_design"] == json.loads(json.dumps(tangent.METHODS)), "Wrong filter")
            require([r[k] for k in ("taps", "n_target_demonstrations", "n_target_support_episodes",
                                     "n_probe_transitions")] == [32, 0, 0, 10], "Probe budget mismatch")
            orig = read(root / "projector" / f"projector-{seed}-{arm.split('_')[0]}_hidden.json")
            require(orig["trained_model_sha256"] == r["trained_model_sha256"]
                    and orig["source"]["source_key"] == r["source_key"], "Different policy")
            nominal = None
            for s in SETTINGS:
                panel, anchor = r["panels"][s], orig["panels"][s]
                results = verify_panel(panel, s, anchor, methods)
                refer = verify_panel(anchor, s, anchor, set(projection.METHODS))
                arms = panel["arms"]
                same_outcomes(arms["quiet_direct"], anchor["arms"]["quiet_direct"])
                template = {k: (v["source"], v["outcomes"][:12], v["gains"][:12]) for k, v in arms.items()}
                if nominal is None:
                    nominal = template
                require(template == nominal, "Unexpected nominal outcome or source filter drift")
                for k, row in results.items():
                    stats[arm][s][k].append(row)
                for name, old in zip(comparators, ("jepa_ring", "velocity_sum", "frame4")):
                    stats[arm][s][name].append(refer[old])
                a, b = arms["jepa_ring"], arms["jepa_cosine"]
                cosine_gaps.append(float(np.abs(np.asarray(a["gains"]) - b["gains"]).max()))
                outcome_delta.append(int((np.asarray(a["outcomes"]) != b["outcomes"]).any(1).sum()))
    require(max(cosine_gaps) < 1e-4, "Harmonic and explicit cosine differ")
    comparisons = {}
    for arm in tangent.ARMS:
        for s in SETTINGS:
            rows = stats[arm][s]
            tests = {}
            for baseline in ("quiet_direct", "old_projection", "jepa_no_m", "jepa_sum",
                             "empirical_ring", "frame4", "velocity_sum"):
                tests[baseline] = ([v["success"] for v in rows["jepa_ring"]],
                                   [v["success"] for v in rows[baseline]])
            comparisons[arm + "/" + s] = family(tests)
    return {"split": "dev", "seeds": seeds, "input_sha256": files, "per_seed": stats,
            "means": bundle(stats), "comparisons": comparisons,
            "cosine_max_gain_gap": max(cosine_gaps), "cosine_different_outcomes": sum(outcome_delta)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, fn in (("projector", describe_projection), ("response_memory", describe_memory)):
        data = fn(args.root, p1.DEV_SEEDS)
        path = args.root / f"{name}_summary.json"
        if args.verify or path.exists():
            require(read(path) == json.loads(json.dumps(data)), "Stored summary differs")
        else:
            p1.save_strict_json(path, data)
        print("Audited", name, len(data["input_sha256"]), "files")


if __name__ == "__main__":
    main()
