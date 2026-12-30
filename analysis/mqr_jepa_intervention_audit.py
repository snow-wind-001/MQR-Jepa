"""Audit the two matched interventions on response directions and horizon residuals."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_deferred_audit import check_arm
from analysis.mqr_jepa_probe_audit import compact
from analysis.mqr_jepa_route_a_audit import RESULTS, check_files, family, p1, read, require
from experiments import mqr_jepa_response_direction as direction
from experiments import mqr_jepa_long_feedback_ablation as long
from experiments.mqr_jepa_deferred_feedback import ARMS, CONFIGS, rm


def verify_basis(sources: dict) -> dict:
    """Check nominal projection alignment and how the source guard changes under randomization."""
    require(set(sources) == set(direction.DIRECTIONS), "Incomplete source controls")
    ref = np.array(sources["branched"]["basis"])
    base = np.array(sources["jepa"]["basis"])
    stats = {}
    for k, item in sources.items():
        center, spread = np.array(item["source_center"]), np.array(item["source_spread"])
        require(center.shape == spread.shape == (2,) and (spread >= 0).all(), "Invalid tap spread")
        row = {"axes_stricter_guard": int((3 * spread / np.maximum(np.abs(center), 1e-6) > .30).sum()),
               "bytes": item["tap_bytes"]}
        if k != "velocity":
            x = np.array(item["basis"])
            require(x.shape == ref.shape and np.isfinite(x).all(), "Invalid reference direction")
            cosine = (ref * x).sum(-1) / (np.linalg.norm(x, axis=1)*np.linalg.norm(ref, axis=1))
            require(np.allclose(cosine, item["cosine_to_branched"], atol=2e-6), "Wrong source cosine")
            row["cosine"] = float(cosine.mean())
            if k.startswith("random_"):
                require(np.allclose(x @ x.T, base @ base.T, atol=2e-5, rtol=2e-5), "Gram drift")
        stats[k] = row
    return stats


def direction_audit(root: Path, seeds: tuple = p1.DEV_SEEDS) -> dict:
    raw, files, means, tests, states = {}, {}, {}, {}, {}
    for arm in ARMS:
        raw[arm] = {s: {k: [] for k in direction.DIRECTIONS} for s in rm.SETTINGS}
        for seed in seeds:
            path = root / "direction" / f"direction-{seed}-{arm}.json"
            item = read(path)
            files[path.name] = sha256(path.read_bytes()).hexdigest()
            check_files(item["file_sha256"])
            anchor = root / "projector" / f"projector-{seed}-{arm}.json"
            deferred = read(root / "deferred" / f"deferred-{seed}-{arm}.json")
            require((item["seed"], item["arm"], item["split"]) == (seed, arm, "dev")
                    and item["file_sha256"] == direction.hashes() and item["source_taps"] == 32
                    and item["anchor_sha256"] == sha256(anchor.read_bytes()).hexdigest()
                    and item["trained_model_sha256"] == read(anchor)["trained_model_sha256"]
                    == deferred["trained_model_sha256"], "Changed policy or tap")
            src = item["source_branches"]
            require(states.setdefault(seed, src) == src and src["counterfactual_steps"] == 320
                    and src["different_commands"] == 288 and len(src["state_sha256"]) == 64,
                    "Counterfactual does not use identical source states")
            basis = verify_basis(item["sources"])
            nominal = None
            for s in rm.SETTINGS:
                table = item["panels"][s]
                require(set(table) == set(direction.DIRECTIONS), "Missing direction comparison")
                parent = deferred["panels"][s]
                same = {k: {label: values[:12] for label, values in a.items()} for k, a in table.items()}
                if nominal is None:
                    nominal = same
                require(same == nominal, "Inconsistent nominal controls")
                require(table["jepa"]["gains"] == parent["gains"], "Changed response estimate")
                for i, trace in enumerate(parent["arms"]["aligned"]["trace"]):
                    actuator = np.asarray(trace, dtype=np.float32)[:, :2]
                    last = trace[-1]
                    success = int(last[8] <= p1.GOAL_RADIUS and last[9] < .4 and not last[10])
                    require(sha256(actuator.tobytes()).hexdigest() == table["jepa"]["actions"][i]
                            and len(trace) == table["jepa"]["steps"][i]
                            and table["jepa"]["outcomes"][i] == [success, last[10]], "Aligned replication failed")
                for k, record in table.items():
                    y, g = np.asarray(record["outcomes"]), np.asarray(record["gains"])
                    require(y.shape == g.shape == (36, 2) and (abs(g) > 0).all() and np.isfinite(g).all()
                            and np.isin(y, [0, 1]).all() and (y.sum(-1) <= 1).all(), "Bad episode panel")
                    require(len(record["actions"]) == len(record["steps"]) == 36 and all(
                        len(d) == 64 and 1 <= t <= p1.MAX_NAV_STEPS and (t == p1.MAX_NAV_STEPS or ok)
                        for d, t, ok in zip(record["actions"], record["steps"], y.sum(-1))), "Wrong duration")
                    x = y[12:, 0]
                    ref = np.asarray(table["jepa"]["outcomes"])[12:, 0]
                    row = {**basis[k], "success": float(x.mean()), "nominal": float(y[:12, 0].mean()),
                           "collision": float(y[12:, 1].mean()), "enabled": int((g[12:] != 1.).any(1).sum()),
                           "saved_by_jepa": int((ref > x).sum()), "lost_by_jepa": int((ref < x).sum())}
                    raw[arm][s][k].append(row)
        means[arm] = {}
        for s, data in raw[arm].items():
            means[arm][s] = {k: compact(rows) for k, rows in data.items()}
            for k in data:
                if k != "jepa":
                    tests[f"{arm}/{s}/jepa-{k}"] = tuple([r["success"] for r in data[m]] for m in ("jepa", k))
    return {"files": files, "seeds": seeds, "split": "dev", "comparisons": family(tests),
            "per_seed": raw, "means": means}


def ablation_audit(root: Path, seeds: tuple = p1.DEV_SEEDS) -> dict:
    raw, files, means, tests = {}, {}, {}, {}
    for arm in ARMS:
        raw[arm] = {s: {k: [] for k in long.METHODS} for s in rm.SETTINGS}
        for seed in seeds:
            path = root / "long_feedback" / f"long-{seed}-{arm}.json"
            item = read(path)
            files[path.name] = sha256(path.read_bytes()).hexdigest()
            check_files(item["file_sha256"])
            parent = root / "deferred" / f"deferred-{seed}-{arm}.json"
            anchor = read(parent)
            require((item["seed"], item["arm"], item["split"]) == (seed, arm, "dev")
                    and item["file_sha256"] == long.hashes() and item["masked_residuals"] == [3, 5]
                    and item["jacobians"] == [1, 3, 5]
                    and item["parent_sha256"] == sha256(parent.read_bytes()).hexdigest()
                    and item["trained_model_sha256"] == anchor["trained_model_sha256"], "Mismatched ablation")
            for s in rm.SETTINGS:
                table = item["panels"][s]
                p = anchor["panels"][s]
                require(set(table) == set(long.METHODS), "Missing paired arms")
                for k, masked in table.items():
                    actual = p["arms"][k]
                    require(actual["qr_bytes_per_slot"] == masked["qr_bytes_per_slot"]
                            and len(masked["first_difference"]) == 36, "Unmatched capacity")
                    for t, full, off in zip(masked["first_difference"], actual["trace"], masked["trace"]):
                        if t == -1:
                            require(full == off, "Changed a trajectory without changing an action")
                        else:
                            require(6 <= t < min(len(full), len(off)) and full[:t] == off[:t]
                                    and full[t][:2] != off[t][:2] and full[t][2:8] == off[t][2:8]
                                    and max(full[t][6:8]) > 0., "Early or confounded divergence")
                    # Treat the masked trajectory as reference for the final pair counts.
                    left = check_arm(actual, p["arms"]["aligned"], np.array(p["gains"]), CONFIGS[k])
                    right = check_arm(masked, p["arms"]["aligned"], np.array(p["gains"]), CONFIGS[k])
                    def successes(traces):
                        return np.array([int(a[-1][8] <= p1.GOAL_RADIUS and a[-1][9] < .4 and not a[-1][10])
                                         for a in traces[12:]])
                    a, b = successes(actual["trace"]), successes(masked["trace"])
                    row = {"full": left["success"], "hold_slope": right["success"],
                           "nominal_full": left["nominal"], "nominal_hold_slope": right["nominal"],
                           "saved": int((a > b).sum()), "lost": int((a < b).sum()),
                           "changed": int(sum(x >= 0 for x in masked["first_difference"][12:]))}
                    raw[arm][s][k].append(row)
        means[arm] = {}
        for s, table in raw[arm].items():
            means[arm][s] = {k: compact(rows) for k, rows in table.items()}
            for k, rows in table.items():
                tests[f"{arm}/{s}/{k}"] = tuple([r[m] for r in rows] for m in ("full", "hold_slope"))
    return {"files": files, "seeds": seeds, "split": "dev", "comparisons": family(tests),
            "per_seed": raw, "means": means}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--study", choices=("long_feedback", "direction"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, fn in (("direction", direction_audit), ("long_feedback", ablation_audit)):
        if args.study and name != args.study:
            continue
        results = fn(args.root)
        path = args.root / f"{name}_summary.json"
        if args.verify or path.exists():
            require(read(path) == json.loads(json.dumps(results)), f"Wrong {name} summary")
        else:
            p1.save_strict_json(path, results)
        print("Audited", len(results["files"]), name, "cells")


if __name__ == "__main__":
    main()
