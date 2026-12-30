"""Audit delayed evidence, implemented actuator bounds and paired closed-loop scores."""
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
from analysis.mqr_jepa_route_a_audit import RESULTS, check_files, family, p1, read, require
from experiments.mqr_jepa_deferred_feedback import ARMS, CONFIGS, TRACE, hashes, rm


def trial(trace: list, gain: np.ndarray, cfg) -> dict:
    """Recompute stopping time, intervention size and control success for one episode."""
    a = np.asarray(trace)
    require(a.ndim == 2 and a.shape[1] == len(TRACE) and 1 <= len(a) <= p1.MAX_NAV_STEPS
            and np.isfinite(a).all() and (np.abs(a[:, :4]) <= 1).all(), "Invalid control trace")
    time = np.arange(len(a))
    u, base, weights = a[:, :2], a[:, 2:4], a[:, 5:8]
    eligible = (gain != 1.).any() & (weights > 0.).any(1)
    require(np.array_equal(eligible, a[:, 4]) and np.all((weights >= 0.) & (weights <= 1.)),
            "Noncausal command eligibility")
    for j, h in enumerate((1, 3, 5)):
        require(not weights[(time < 2*h) | (h not in cfg.horizons), j].any(),
                "Score assigned before a held-out transition")
    delta = np.linalg.norm(u-base, axis=1)
    require(not delta[~eligible].any() and (cfg.strength or not delta.any()), "Invalid feedback gate")
    norm = np.linalg.norm(base, axis=1)
    if cfg.bound != "none":
        require((np.linalg.norm(u, axis=1) <= norm+2e-6).all()
                and (delta <= .35*norm+2e-6).all(), "Actuator limit violation")
        if cfg.bound == "rotate":
            mask = (np.abs(u) < 1.).all(1)
            require(np.allclose(np.linalg.norm(u[mask], axis=1), norm[mask], atol=2e-6, rtol=0.),
                    "Rotation changed an unsaturated norm")
    d, speed, wall, contact = a[:, 8:].T
    require((d >= 0).all() and (speed >= 0).all() and np.isin(a[:, 10:], (0, 1)).all(),
            "Invalid environment measurements")
    reached = d <= p1.GOAL_RADIUS
    success = reached & (speed < .4) & (wall == 0)
    finish = success | (wall > 0)
    require(not finish[:-1].any() and (finish[-1] or len(a) == p1.MAX_NAV_STEPS),
            "Unexpected termination")
    return {"success": int(success[-1]), "collision": int(wall[-1]),
            "fast_timeout": int(not finish[-1] and reached.any()),
            "changed": int((delta > 1e-6).sum()), "eligible": int(eligible.sum()),
            "steps": len(a), "min_distance": d.min(), "first_change": int(np.argmax(delta > 0.))
            if delta.any() else -1, "weight_sum": weights.sum(0)}


def check_arm(data: dict, ref: dict, gain: np.ndarray, cfg) -> dict:
    raw, original = data["trace"], ref["trace"]
    require(len(raw) == len(original) == 36, "Unpaired panel")
    rows = [trial(a, g, cfg) for a, g in zip(raw, gain)]
    truth = []
    for row, a, b in zip(rows, raw, original):
        k = row["first_change"]
        if k == -1:
            require([x[:4]+x[8:] for x in a] == [x[:4]+x[8:] for x in b],
                    "Same commands, different outcome")
        else:
            require(k < len(b) and [x[:4]+x[8:] for x in a[:k]] == [x[:4]+x[8:] for x in b[:k]]
                    and a[k][2:4] == b[k][:2] and a[k][:2] != b[k][:2], "First intervention mismatch")
        truth.append(int(b[-1][8] <= p1.GOAL_RADIUS and b[-1][9] < .4 and not b[-1][10]))
    y = np.array([r["success"] for r in rows])
    result = {"nominal": float(y[:12].mean()), "success": float(y[12:].mean()),
              "saved": int(sum(y[12:] > truth[12:])), "lost": int(sum(y[12:] < truth[12:])),
              "qr_bytes_per_slot": data["qr_bytes_per_slot"]}
    for j, values in enumerate(y[12:].reshape(3, 8)):
        result[f"shift_{j}"] = float(values.mean())
    for key in ("min_distance", "steps", "changed", "eligible", "collision", "fast_timeout"):
        result[key] = float(np.mean([r[key] for r in rows[12:]]))
    require(set(data["scores"]) == set(map(str, cfg.horizons)), "Missing score panel")
    for h in cfg.horizons:
        score = np.asarray(data["scores"][str(h)])
        counts = np.maximum(0, np.array([r["steps"] for r in rows])-h+1)
        require(score.shape == (36, 4) and (score >= 0).all() and np.isfinite(score).all()
                and np.array_equal(counts, score[:, 0]), "Wrong window count")
        # Scores correspond only to origins whose entire window was observed.
        j = (1, 3, 5).index(h)
        sums = [sum(v[5+j] for v in t[:n]) for t, n in zip(raw, counts)]
        require(np.allclose(sums, score[:, 3], atol=1e-5), "Changed forecast weights after observation")
        require(np.array_equal(score[counts <= 2*h, 1], score[counts <= 2*h, 2]), "Premature update")
        target = score[12:][score[12:, 0] > 0]
        avg = (target[:, 1:3] / target[:, :1]).mean(0)
        result[f"same_path_ratio_{h}"] = float(avg[1] / avg[0])
    return result


def audit(root: Path = RESULTS, seeds: tuple = p1.DEV_SEEDS, arms: tuple = ARMS) -> dict:
    files, raw, means, tests = {}, {}, {}, {}
    for arm in arms:
        raw[arm] = {s: {k: [] for k in CONFIGS} for s in rm.SETTINGS}
        for seed in seeds:
            path = root / "deferred" / f"deferred-{seed}-{arm}.json"
            data = read(path)
            files[path.name] = sha256(path.read_bytes()).hexdigest()
            check_files(data["file_sha256"])
            ref = root / "projector" / f"projector-{seed}-{arm}.json"
            require((data["seed"], data["arm"], data["split"]) == (seed, arm, "dev")
                    and data["file_sha256"] == hashes() and data["trace_columns"] == list(TRACE)
                    and data["configs"] == json.loads(json.dumps({k: asdict(v) for k, v in CONFIGS.items()}))
                    and data["trained_model_sha256"] == read(ref)["trained_model_sha256"]
                    and data["anchor_sha256"] == sha256(ref.read_bytes()).hexdigest()
                    and (data["source_trials"], data["probe_length"]) == (32, 10), "Protocol drift")
            prev = None
            if arm.endswith("hidden"):
                prev = read(root / "online" / f"online-{seed}-{arm.split('_')[0]}_sadl.json")
            reference = None
            for setting in rm.SETTINGS:
                panel = data["panels"][setting]
                gains = np.array(panel["gains"])
                controls = panel["arms"]
                require(gains.shape == (36, 2) and (np.abs(gains) > 0).all()
                        and np.isfinite(gains).all() and set(controls) == set(CONFIGS), "Malformed adaptation")
                nominal = {k: d["trace"][:12] for k, d in controls.items()}
                if reference is None:
                    reference = nominal
                require(nominal == reference, "Nominal traces changed")
                baseline = controls["aligned"]
                if prev:
                    parent = prev["panels"][setting]
                    require(parent["gains"] == panel["gains"] and all(
                        [v[:2] for v in a] == [v[:2] for v in b] for a, b in
                        zip(baseline["trace"], parent["arms"]["aligned"]["trace"])), "Wrong aligned control")
                for name, cfg in CONFIGS.items():
                    raw[arm][setting][name].append(check_arm(controls[name], baseline, gains, cfg))
        means[arm] = {}
        for s, table in raw[arm].items():
            means[arm][s] = {k: compact(rows) for k, rows in table.items()}
            for k in CONFIGS:
                if k != "ring":
                    tests[f"{arm}/{s}/ring-{k}"] = tuple([r["success"] for r in table[m]] for m in ("ring", k))
    return {"files": files, "seeds": seeds, "split": "dev", "per_seed": raw,
            "means": means, "comparisons": family(tests)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = audit(args.root)
    path = args.root / "deferred_summary.json"
    if args.verify or path.exists():
        require(read(path) == json.loads(json.dumps(data)), "Deferred summary mismatch")
    else:
        p1.save_strict_json(path, data)
    print("Recomputed", len(data["files"]), "deferred feedback cells")


if __name__ == "__main__":
    main()
