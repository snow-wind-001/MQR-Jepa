"""Validate and merge development runs for the physical probe and representation studies.

Only success/collision have per-episode records here. Prediction errors and feature
diagnostics are available at seed level. Never silently pool different physics.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import mqr_jepa_route_a_p1 as p1
from experiments.mqr_jepa_control_features import ARMS

RESULTS = ROOT / "analysis/results/mqr_jepa_v4/route_a"
FULL = "bidirectional_2stage_ogd_full"
FROZEN = "frozen_neural_mpc"


def read(path: Path) -> dict:
    def reject(x):
        raise ValueError(f"Nonfinite {x} in {path}")
    return json.loads(path.read_text(), parse_constant=reject)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual: float, expected: float, name: str) -> None:
    require(abs(actual - expected) < 1e-10, f"{name}: {actual} != {expected}")


def check_outcomes(outcomes: list, count: int, success: float, collision: float | None = None) -> np.ndarray:
    """Check both binary endpoints, mutual exclusion, length and reported means."""
    a = np.asarray(outcomes, dtype=np.float64)
    require(a.shape == (count, 2), "Incomplete episode panel")
    require(np.isin(a, [0., 1.]).all() and (a.sum(1) <= 1).all(), "Non-binary or contradictory outcome")
    close(a[:, 0].mean(), success, "Success rate")
    if collision is not None:
        close(a[:, 1].mean(), collision, "Collision rate")
    return a


def check_integrity(info: dict) -> None:
    require(info["integrity_passed"] and info["exact_overlap"] == 0, "Detected overlap")
    for split in ("train", "eval"):
        for what in ("paths", "records"):
            require(info[f"unique_{split}_{what}"] == info[f"{split}_count"], "Duplicate trajectory")


def check_files(hashes: dict) -> None:
    require(set(p1._code_hashes()).issubset(hashes), "Missing source fingerprint")
    for name, expected in hashes.items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == expected, f"Changed source {name}")


def check_comparisons(rows: dict, n: int) -> None:
    """Cross-check sign flips and Holm from per-seed arrays, independent of the runner."""
    require(1 <= n <= 16, "Audit supports one to sixteen seeds")
    signs = np.asarray(list(product([-1, 1], repeat=n)))
    tests = []
    for key, r in rows.items():
        diff = np.asarray(r["per_seed_a"]) - np.asarray(r["per_seed_b"])
        require(diff.shape == (n,) and np.array_equal(diff, r["per_seed_delta"]), key)
        close(diff.mean(), r["delta_mean"], key)
        if n == 1:
            require(r["ci95"] is None and r["p_two"] is None and r["p_holm"] is None, key)
            continue
        p = (np.abs(signs @ diff) >= abs(sum(diff)) - 1e-12).mean()
        close(p, r["p_two"], key)
        tests.append((p, key))
    prev = 0.
    for i, (p, key) in enumerate(sorted(tests)):
        prev = min(1., max(prev, p * (len(tests) - i)))
        close(prev, rows[key]["p_holm"], key)


def family(tests: dict[str, tuple[list, list]]) -> dict:
    out = {key: p1.exact_paired_stats(x, y) for key, (x, y) in tests.items()}
    n = len(next(iter(out.values()))["per_seed_a"])
    adjusted = (p1.holm_bonferroni([v["p_two"] for v in out.values()]) if n > 1 else [None] * len(out))
    for result, holm in zip(out.values(), adjusted):
        result["p_holm"] = holm
    check_comparisons(out, n)
    return out


def check_record(r: dict, protocol: dict) -> None:
    check_integrity(r["integrity"])
    blind = r["nav_obs0_regime_blindness"]
    require(blind["blindness_gate_passed"] and blind["bitwise_equal_geometry_groups"] == 16,
            "Regime-blind fixture check failed")
    for name, expected in (("4way_linear", .25), ("4way_mlp", .25), ("binary_mean", .5)):
        close(blind[f"nav_obs0_{name}_acc"], expected, name)
    require(blind["max_hold_drift"] <= protocol["stationary_sensor_tolerance"], "Excess drift")
    require(r["zero_disruption_insertion"]["exact_zero_passed"] == 1., "Non-neutral insertion")
    n = protocol["eval_per_regime"]
    nt = n * len(p1.TARGET_REGIMES)
    for arm, stats in r["arms"].items():
        target = check_outcomes(stats["target_outcomes"], nt, stats["target_macro_success"],
                                stats["target_collision_rate"])
        check_outcomes(stats["nominal_outcomes"], protocol["nominal_eval"],
                       stats["nominal_revisit_success"], stats["nominal_revisit_collision_rate"])
        for i, k in enumerate(p1.TARGET_REGIMES):
            close(target[i*n:(i+1)*n, 0].mean(), stats["target_per_regime_success"][k], f"{arm}/{k}")
        ref = r["arms"]["frozen_direct_actor" if stats["policy"] == "direct" else FROZEN]
        close(ref["nominal_revisit_success"] - stats["nominal_revisit_success"],
              stats["raw_nominal_drop"], f"{arm}/drop")
    erased = r["probe_ablation"]
    check_outcomes(erased["outcomes"], nt, erased["success"])
    d = np.asarray(erased["first_action_l2"])
    require(erased["post_intervention_refit_steps"] == 0 and d.shape == (nt,)
            and ((d >= 0) & (d <= np.sqrt(8) + 1e-6)).all(), "Invalid intervention")


def merge_physics(folder: Path, setting: str, seeds: tuple = p1.DEV_SEEDS) -> dict:
    paths = [folder / f"p1-rest-{setting}-{s}.json" for s in seeds]
    cells = [read(f) for f in paths]
    common = ("benchmark", "split", "protocol", "file_sha256", "torch_version", "mujoco_version",
              "device", "device_uuid")
    payload = {k: cells[0][k] for k in common}
    check_files(payload["file_sha256"])
    protocol = payload["protocol"]
    expected = (p1.PROBE_DYNAMICS_REGIMES if setting == "current" else
                read(RESULTS / "p1_dev.json")["protocol"]["regimes"])
    require(payload["split"] == "dev" and protocol["revision"] == "paired-rest-v1"
            and protocol["regimes"] == expected, "Unexpected physical protocol")
    records = []
    for seed, cell in zip(seeds, cells):
        require(all(cell[k] == payload[k] for k in common), f"Configuration mismatch {seed}")
        r, = cell["per_seed_records"]
        require(seed == r["seed"] and seed in p1.DEV_SEEDS, "Seed mismatch")
        check_record(r, protocol)
        records.append(r)
    summary = p1.aggregate_seed_records(records, "dev")
    check_comparisons(summary["paired_comparisons"], len(records))
    summary["interventions"] = {
        "erased_probe_success": float(np.mean([r["probe_ablation"]["success"] for r in records])),
        "mean_first_action_l2": float(np.mean([r["probe_ablation"]["first_action_l2"] for r in records])),
        "full_minus_erased_per_regime": {
            k: float(np.mean([r["arms"][FULL]["target_per_regime_success"][k] -
                              np.asarray(r["probe_ablation"]["outcomes"])[:, 0].reshape(
                                  len(p1.TARGET_REGIMES), -1)[i].mean() for r in records]))
            for i, k in enumerate(p1.TARGET_REGIMES)
        },
    }
    return {**payload, "physics_version": setting, "summary": summary,
            "per_seed_records": records, "aggregate_wall_seconds": sum(c["wall_clock_seconds"] for c in cells),
            "input_sha256": {f.name: sha256(f.read_bytes()).hexdigest() for f in paths}}


def features(folder: Path, seeds: tuple = p1.DEV_SEEDS) -> dict:
    stats = {arm: [] for arm in ARMS}
    hashes = {}
    source_keys = {}
    template = None
    for seed in seeds:
        start_key = None
        for arm in ARMS:
            path = folder / f"features-{seed}-{arm}.json"
            r = read(path)
            hashes[path.name] = sha256(path.read_bytes()).hexdigest()
            require(r["seed"] == seed and r["arm"] == arm and r["split"] == "dev", "Feature cell mismatch")
            require(r["weights_frozen_for_probes"], "Unfrozen representation probe")
            check_integrity(r["integrity"])
            key = (r["test_starts_sha256"], r["expert_success"], r["n_eval"])
            if start_key is None:
                start_key = key
            require(key == start_key, "Unmatched feature evaluation")
            source = r["source"]
            normalized = source["normalization"] is not None
            require(normalized == arm.startswith("scaled_"), "Wrong input normalization")
            cfg = dict(source["config"])
            require(cfg.pop("w_sadl") == float(arm.endswith("_sadl")), "Wrong SADL setting")
            conditions = (cfg, r["file_sha256"], r["n_eval"], source["steps"], r["gpu_uuid"],
                          r["torch"], r["mujoco"])
            if template is None:
                template = conditions
                check_files(r["file_sha256"])
            require(conditions == template, "Confounded feature comparison")
            source_keys.setdefault(str(seed), {})[arm] = source["source_key"]
            row = dict(r["metrics"])
            for method, values in r["policies"].items():
                check_outcomes(values["outcomes"], r["n_eval"], values["success"], values["collision"])
                for name in ("success", "collision"):
                    row[f"{method}_{name}"] = values[name]
            row.update({f"r2_{k}": v["r2"] for k, v in r["probes"].items()})
            row["expert_success"] = r["expert_success"]
            stats[arm].append(row)
    means = {arm: {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} for arm, rows in stats.items()}
    tests = {}
    for a, b in ((ARMS[0], ARMS[1]), (ARMS[2], ARMS[3]), (ARMS[2], ARMS[0]), (ARMS[3], ARMS[1])):
        for metric in ("eff_rank_Z", "r2_expert_action_z", "r2_motion_5_z", "direct_success", "mpc_success"):
            tests[f"{a}-{b}/{metric}"] = ([r[metric] for r in stats[a]], [r[metric] for r in stats[b]])
    return {"split": "dev", "seeds": seeds, "n_eval": template[2], "input_sha256": hashes,
            "source_keys": source_keys, "means": means, "per_seed": stats, "comparisons": family(tests)}


def cross_check(left: dict, right: dict, reps: dict) -> None:
    """Both physics settings and the raw-SADL arm must share the same source weights."""
    a, b = (obj["per_seed_records"] for obj in (left, right))
    require([r["seed"] for r in a] == [r["seed"] for r in b] == list(reps["seeds"]), "Unpaired seeds")
    require({k: v for k, v in left["protocol"].items() if k != "regimes"} ==
            {k: v for k, v in right["protocol"].items() if k != "regimes"}, "Unpaired protocols")
    for x, y in zip(a, b):
        key = reps["source_keys"][str(x["seed"])]["raw_sadl"]
        require(x["source_training"]["source_key"] == y["source_training"]["source_key"] == key,
                "Different nominal training data or source weights")
        require(x["no_pred_source_training"]["source_key"] == y["no_pred_source_training"]["source_key"],
                "Different prediction-free sources")
        for arm in (FROZEN, "frozen_direct_actor"):
            require(x["arms"][arm]["nominal_outcomes"] == y["arms"][arm]["nominal_outcomes"],
                    "Frozen source control mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, help="Merge and check current and historical physics as well")
    parser.add_argument("--features", type=Path, default=RESULTS / "features")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--verify", action="store_true", help="Verify existing merged outputs without writing")
    args = parser.parse_args()
    outputs = {"features_summary": features(args.features)}
    if args.cells:
        left, right = [merge_physics(args.cells, setting) for setting in ("current", "legacy")]
        cross_check(left, right, outputs["features_summary"])
        outputs.update(p1_paired_current_dev=left, p1_paired_legacy_dev=right)
    for name, data in outputs.items():
        path = args.out / (name + ".json")
        if args.verify or path.exists():
            require(read(path) == json.loads(json.dumps(data)), f"Different summary at {path}")
        else:
            p1.save_strict_json(path, data)
        print(f"Verified {name} from {len(data['input_sha256'])} files")


if __name__ == "__main__":
    main()
