"""Recompute intervention effects and normalized residual errors from the P1 replay."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_probe_audit import compact
from analysis.mqr_jepa_route_a_audit import RESULTS, check_files, family, p1, read, require
from experiments.mqr_jepa_feedback_replay import COLUMNS, FEATURES, FORKS, independent_plans, rm


def classify(row: dict, radius: float) -> dict:
    """Use control-step samples. Passing the goal plane need not mean entering the goal disk."""
    path = np.array(row["measurements"])
    require(path.ndim == 2 and path.shape[1] == 5 and 1 <= len(path) <= p1.MAX_NAV_STEPS
            and np.isfinite(path).all() and (path[:, :2] >= 0.).all()
            and np.isin(path[:, -2:], (0, 1)).all(), "Invalid measurements")
    d, speed, axis, contact, wall = path.T
    reached = d <= radius
    success = reached & (speed < .40) & ~wall.astype(bool)
    terminal = (wall > 0) | success
    require(not terminal[:-1].any() and (len(path) == p1.MAX_NAV_STEPS or terminal[-1]),
            "Invalid stopping time")
    entered = np.flatnonzero(reached)
    label = ("success" if success[-1] else "wall" if wall[-1] else
             "no_contact" if not contact.any() else "fast_entry" if reached.any() else
             "passed_plane" if (axis > 0).any() else "short")
    return {"label": label, "success": int(success[-1]), "wall": int(wall[-1]),
            "min_distance": float(d.min()), "final_distance": float(d[-1]),
            "first_entry_speed": float(speed[entered[0]]) if len(entered) else None,
            "passed": int((axis > 0).any()), "contact_steps": int(contact.sum()),
            "steps": len(path)}


def verify_trace(path: dict, actions: list) -> None:
    """Compare all serialized actuator values, not just the outcome flags."""
    arr = np.asarray(actions, dtype=np.float32)[:, :2]
    require(sha256(arr.tobytes()).hexdigest() == path["action_sha256"]
            and len(arr) == len(path["measurements"]), "Action replay mismatch")


def branches(logs: dict, parent: dict) -> dict:
    radius = p1.make_p1_env_config().goal_radius
    require(logs["goal_radius"] == radius, "Goal threshold changed")
    require(all(len(logs[k]) == 36 for k in (*FORKS, "switch")), "Missing trajectories")
    classified = {k: [] for k in FORKS}
    for i, when in enumerate(logs["switch"]):
        left, right = [parent["arms"][k] for k in ("aligned", "online_ring")]
        a, b, c = [logs[k][i] for k in FORKS]
        x, y = (np.asarray(r["trace"][i], dtype=np.float32)[:, :2] for r in (left, right))
        stop = min(len(x), len(y))
        changes = np.flatnonzero((x[:stop] != y[:stop]).any(1))
        require(when == (int(changes[0]) if len(changes) else -1), "Incorrect fork time")
        require(len(a["reset"]) == 64 and a["reset"] == b["reset"] == c["reset"], "Reset mismatch")
        verify_trace(a, left["trace"][i])
        verify_trace(c, right["trace"][i])
        if when == -1:
            require(a == b == c, "Divergence without intervention")
        else:
            require(when >= 2 and right["trace"][i][when][3] > 0, "Intervention before evidence")
            prefix = sha256(x[:when].tobytes()).hexdigest()
            require(a["prefix_actions"] == b["prefix_actions"] == c["prefix_actions"] == prefix
                    and a["before"] == b["before"] == c["before"] and len(a["before"]) == 64
                    and b["after"] == c["after"] and len(b["after"]) == 64, "Unmatched fork")
            require(a["at_fork"] == x[when].tolist() and b["at_fork"] == c["at_fork"] == y[when].tolist(),
                    "Wrong first intervention")
            require(a["measurements"][:when] == b["measurements"][:when] == c["measurements"][:when]
                    and b["measurements"][when] == c["measurements"][when], "Mismatched history")
        for name in FORKS:
            result = classify(logs[name][i], radius)
            if name != "first":
                expect = (left if name == "aligned" else right)["outcomes"][i]
                require([result["success"], result["wall"]] == expect, "Failed to reproduce original outcome")
            classified[name].append(result)
    return classified


def compare(paths: dict, switches: list, segment: slice) -> dict:
    labels = ("success", "wall", "no_contact", "fast_entry", "passed_plane", "short")
    n = len(switches[segment])
    outcome = {k: np.array([r["success"] for r in v[segment]]) for k, v in paths.items()}
    base = outcome["aligned"]
    result = {"n": n, "changed": sum(t >= 0 for t in switches[segment])}
    for fork, scores in outcome.items():
        rows = paths[fork][segment]
        result[fork] = float(scores.mean())
        result[fork + "/saved"] = int((scores > base).sum())
        result[fork + "/lost"] = int((scores < base).sum())
        result[fork + "/min_distance"] = float(np.mean([r["min_distance"] for r in rows]))
        result[fork + "/contacts"] = float(np.mean([r["contact_steps"] for r in rows]))
        for label in labels[1:]:
            mask = np.array([r["label"] == label for r in rows])
            result[fork + "/" + label] = int(mask.sum())
            result[fork + "/lost_" + label] = int((mask & (base > 0)).sum())
    result["rescued_after_first"] = int((outcome["full"] > outcome["first"]).sum())
    result["harmed_after_first"] = int((outcome["full"] < outcome["first"]).sum())
    return result


def prediction_metrics(panel: dict, lengths: list) -> dict:
    """Each eligible episode receives equal weight before taking an error ratio."""
    require(len(panel["path_sha256"]) == 64 and panel["steps"] == lengths
            and set(panel["predictions"]) == set(FEATURES), "Unexpected forecast path")
    result = {}
    for h in (1, 3, 5):
        common = None
        for k in FEATURES:
            path = panel["predictions"][k]
            require(set(path) == {"1", "3", "5"}, "Missing horizon")
            x = np.asarray(path[str(h)])
            require(x.shape == (36, 7) and np.isfinite(x).all() and (x >= 0).all()
                    and np.array_equal(x[:, 0], np.maximum(np.array(lengths)-h+1, 0)), "Forecast alignment")
            if common is None:
                common = x[:, :3]
            require(np.array_equal(common, x[:, :3]), "Changed forecast origins or frozen model")
            if h == 1:
                require(np.allclose(x[:, 3], x[:, 4], atol=1e-6), "One-step forecasts differ")
            require((x[:, 6] <= np.maximum(x[:, 0]-2*h, 0) + 1e-5).all(), "Early residual admission")
            short = x[:, 0] <= h
            require(np.array_equal(x[short, 2], x[short, 4]) and not x[x[:, 0] == 0].any(),
                    "Forecast used an unfinished window")
            vals = x[12:][x[12:, 0] > 0]
            require(len(vals) > 0, "No eligible targets")
            avg = (vals[:, 1:] / vals[:, :1]).mean(0)
            for i, name in enumerate(("recursive", "direct", "scaled")):
                result[f"{k}/{h}/{name}"] = float(avg[i+2] / avg[1])
            result[f"{k}/{h}/weight"] = float(avg[-1])
            result[f"frozen/{h}/persistence"] = float(avg[1] / avg[0])
            result[f"eligible/{h}"] = len(vals)
    return result


def audit(root: Path = RESULTS, seeds: tuple = p1.DEV_SEEDS) -> dict:
    files, raw, means, tests = {}, {}, {}, {}
    for arm in rm.ARMS:
        raw[arm] = {s: {} for s in rm.SETTINGS}
        for seed in seeds:
            path = root / "forks" / f"fork-{seed}-{arm}.json"
            item = read(path)
            files[path.name] = sha256(path.read_bytes()).hexdigest()
            check_files(item["file_sha256"])
            old = root / "online" / f"online-{seed}-{arm}.json"
            require(item["parent_sha256"] == sha256(old.read_bytes()).hexdigest(), "Unknown recorded study")
            ref = read(old)
            require((item["seed"], item["split"], item["arm"]) == (seed, "dev", arm)
                    and item["trained_model_sha256"] == ref["trained_model_sha256"]
                    and item["prediction_columns"] == list(COLUMNS), "Incorrect model or labels")
            plans = independent_plans(seed * 100000 + 93500, 20, 18)
            plan_hash = sha256(np.concatenate([plans, plans[12:], plans[12:]]).tobytes()).hexdigest()
            for setting in rm.SETTINGS:
                panel = item["panels"][setting]
                original = ref["panels"][setting]
                control = branches(panel, original)
                table = raw[arm][setting]
                segments = {"nominal": slice(12), "targets": slice(12, 36)}
                for i in (12, 20, 28):
                    segments[original["labels_evaluation_only"][i]] = slice(i, i+8)
                for name, seg in segments.items():
                    table.setdefault(name, []).append(compare(control, panel["switch"], seg))
                require(panel["preset"]["plan_sha256"] == plan_hash, "Unexpected pre-sampled controls")
                fixed = panel["preset"]["steps"]
                require(len(fixed) == 36 and all(0 < x <= 18 for x in fixed), "Preset length")
                for label, lengths in (("recorded", [r["steps"] for r in control["aligned"]]), ("preset", fixed)):
                    table.setdefault(label, []).append(prediction_metrics(panel[label], lengths))
        means[arm] = {}
        for s, table in raw[arm].items():
            means[arm][s] = {k: compact(rows) for k, rows in table.items()}
            for a, b in (("full", "aligned"), ("first", "aligned"), ("full", "first")):
                tests[f"{arm}/{s}/{a}-{b}"] = tuple([r[k] for r in table["targets"]] for k in (a, b))
    return {"split": "dev", "seeds": seeds, "files": files, "means": means,
            "per_seed": raw, "comparisons": family(tests)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = audit(args.root)
    path = args.root / "fork_summary.json"
    if args.verify or path.exists():
        require(read(path) == json.loads(json.dumps(result)), "Recomputed effects differ")
    else:
        p1.save_strict_json(path, result)
    print("Recomputed", len(result["files"]), "paired action replays")


if __name__ == "__main__":
    main()
