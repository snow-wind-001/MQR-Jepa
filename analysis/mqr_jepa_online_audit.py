"""Check pre-update online feedback and recompute per-seed controls from original traces."""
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
from analysis.mqr_jepa_probe_audit import compact
from analysis.mqr_jepa_route_a_audit import RESULTS, check_files, check_integrity, family, p1, read, require
from experiments.mqr_jepa_online_transport import CONFIGS, HORIZONS, probe, rm


def score_trace(arm: dict, base: dict, config, gains: np.ndarray) -> dict:
    """Distinguish eligibility, nonzero deltas, actual paired action differences and outcomes."""
    y, ref = np.asarray(arm["outcomes"]), np.asarray(base["outcomes"])
    require(y.shape == ref.shape == (36, 2) and np.isin(y, (0, 1)).all()
            and (y.sum(1) <= 1).all() and len(arm["trace"]) == 36, "Invalid episode denominator")
    selected, changed, diverged, raw, online, n = 0, 0, 0, 0., 0., 0
    for i, data in enumerate(arm["trace"]):
        x = np.asarray(data)
        b = np.asarray(base["trace"][i])
        require(x.shape[1:] == (6,) and 0 < len(x) <= 50 and (len(x) == 50 or y[i].sum())
                and np.isfinite(x).all() and (np.abs(x[:, :2]) <= 1).all(), "Invalid actions")
        require(np.isin(x[:, 2], (0, 1)).all() and (x[:, 3:] >= 0).all(), "Invalid feedback trace")
        require(x[0, 4] == x[0, 5] and x[0, 3] == x[0, 2] == 0., "Feedback before first transition")
        exposure = bool((gains[i] != 1.).any())
        prior_score = np.concatenate(([0.], np.cumsum(x[:-1, 4] - x[:-1, 5])))
        require(not (x[x[:, 2] == 0, 3] != 0.).any(), "Nonzero change outside the feedback guard")
        t = np.arange(len(x))
        if config.guard:
            active = exposure & (t >= 2) & (prior_score > 0)
            require(np.all((active == x[:, 2]) | ((t >= 2) & (np.abs(prior_score) < 2e-5))),
                    "Guard saw the future or rejected prequential gain")
        else:
            require(np.array_equal(exposure & (t > 0), x[:, 2]), "Wrong unguarded eligibility")
        if not config.strength:
            require((x[:, 3] == 0.).all(), "Zero-strength control changed actions")
        k = min(len(b), len(x))
        diff = (x[:k, :2] != b[:k, :2]).any(1)
        require(not diff[0], "Different initial proposal")
        if not diff.any():
            require((y[i] == ref[i]).all() and len(x) == len(b), "Outcome drift without a change in control")
        elif config.strength:
            require(x[np.flatnonzero(diff)[0], 3] > 0, "First action difference without feedback")
        if i >= 12:
            selected += int(x[:, 2].sum())
            changed += int((x[:, 3] > 1e-6).sum())
            diverged += int(diff.any())
            raw += x[:, 4].sum()
            online += x[:, 5].sum()
            n += len(x)
    a, b = (x[12:, 0] for x in (y, ref))
    result = {"success": float(a.mean()), "nominal_success": float(y[:12, 0].mean()),
              "collision": float(y[12:, 1].mean()), "eligible_fraction": selected/n,
              "modified_fraction": changed/n, "episodes_changed": diverged, "steps": n,
              "rescued": int((a > b).sum()), "harmed": int((a < b).sum()),
              "trajectory_mse_ratio": float(online/raw), "qr_bytes_per_slot": arm["qr_bytes_per_slot"]}
    result.update({f"shift_{i}": float(v.mean()) for i, v in enumerate(a.reshape(3, 8))})
    return result


def check_prequential(panel: dict) -> dict:
    output = {}
    require(set(panel["prequential"]) == {k for k in CONFIGS if k.startswith("online_")},
            "Incomplete prediction comparison")
    for h in HORIZONS:
        common = None
        for key, raw in panel["prequential"].items():
            values = np.asarray(raw[str(h)])
            require(values.shape == (36, 4) and (values >= 0).all() and np.isfinite(values).all(),
                    "Invalid multi-step diagnostics")
            require((values[:, 0] <= 19-h).all() and np.array_equal(values[:, 0], values[:, 0].astype(int)),
                    "Incorrect prediction count")
            first = np.asarray(raw["1"])[:, 0]
            require(np.all(first >= 1) and np.array_equal(values[:, 0], np.maximum(0, first - h + 1)),
                    "Misaligned horizon windows")
            if common is None:
                common = values[:, :3]
            require(np.array_equal(common, values[:, :3]), "Prediction windows or frozen predictions changed")
            avg = values[12:, 1:] / np.maximum(values[12:, :1], 1)
            avg = avg[values[12:, 0] > 0].mean(0)
            output.setdefault(key, {})[str(h)] = {"frozen": float(avg[1]/avg[0]),
                                                   "online": float(avg[2]/avg[0]),
                                                   "ratio": float(avg[2]/avg[1])}
    return output


def audit(root: Path = RESULTS, seeds: tuple = p1.DEV_SEEDS) -> dict:
    files = {}
    per_seed = {a: {s: {k: [] for k in CONFIGS} for s in rm.SETTINGS} for a in rm.ARMS}
    for seed in seeds:
        hashes = {}
        for arm in rm.ARMS:
            path = root / "online" / f"online-{seed}-{arm}.json"
            r = read(path)
            files[path.name] = sha256(path.read_bytes()).hexdigest()
            check_files(r["file_sha256"])
            require((r["seed"], r["arm"], r["split"]) == (seed, arm, "dev"), "Online cell mismatch")
            require(r["methods"] == {k: asdict(cfg) for k, cfg in CONFIGS.items()}, "Changed feedback design")
            require([r[k] for k in ("taps", "n_target_demonstrations", "n_target_support_episodes",
                                     "n_probe_transitions")] == [32, 0, 0, 10], "Unexpected support")
            orig = read(root / "response_memory" / f"response-memory-{seed}-{arm}.json")
            for k in ("trained_model_sha256", "source_key", "gpu_uuid", "torch", "mujoco"):
                require(orig[k] == r[k], f"Unmatched {k}")
            nominal = None
            for setting in rm.SETTINGS:
                panel = r["panels"][setting]
                old = orig["panels"][setting]
                check_integrity(panel["integrity"])
                require(panel["protocol"] == probe.protocol(setting) and panel["start_keys"] == old["start_keys"],
                        "Changed geometry or physics")
                require(panel["excitation_sha256"] == hashes.setdefault(setting, panel["excitation_sha256"]),
                        "Unmatched pre-sampled actions")
                controls = panel["arms"]
                require(set(controls) == set(CONFIGS), "Incomplete controls")
                require(old["arms"]["jepa_ring"]["outcomes"] == controls["probe"]["outcomes"]
                        and old["arms"]["jepa_ring"]["gains"] == panel["gains"], "Probe replication failed")
                check = [v["outcomes"][:12] for v in controls.values()]
                if nominal is None:
                    nominal = check
                require(nominal == check, "Unexpected nominal drift")
                predictions = check_prequential(panel)
                for name, cfg in CONFIGS.items():
                    row = score_trace(controls[name], controls["aligned"], cfg, np.asarray(panel["gains"]))
                    for h, values in predictions.get(name, {}).items():
                        row.update({f"fixed_{h}_{k}": v for k, v in values.items()})
                    per_seed[arm][setting][name].append(row)
    means = {arm: {s: {k: compact(rows) for k, rows in a.items()} for s, a in tables.items()}
             for arm, tables in per_seed.items()}
    tests = {f"{arm}/{s}/{k}": ([r["success"] for r in v["online_ring"]], [r["success"] for r in v[k]])
             for arm, tables in per_seed.items() for s, v in tables.items()
             for k in ("probe", "aligned", "online_state", "online_action", "online_bias", "unguarded")}
    return {"seeds": seeds, "split": "dev", "files": files, "means": means, "per_seed": per_seed,
            "comparisons": family(tests)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = audit(args.root)
    path = args.root / "online_summary.json"
    if args.verify or path.exists():
        require(read(path) == json.loads(json.dumps(result)), "Online summary mismatch")
    else:
        p1.save_strict_json(path, result)
    print("Recomputed", len(result["files"]), "cells")


if __name__ == "__main__":
    main()
