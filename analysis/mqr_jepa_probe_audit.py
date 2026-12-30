"""Check trained-source term ablations and causal ten-transition control responses.

Use the seed as the statistical unit, keeping every configuration and physics
panel separate. P1's three panels repeat nominal cases and are never pooled.
"""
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
from analysis.mqr_jepa_route_a_audit import (
    RESULTS, check_files, check_integrity, check_outcomes, close, family, p1, read, require,
)
from experiments.mqr_jepa_probe_response import METHODS, PROBE_LENGTH, protocol
from experiments.mqr_jepa_source_ablation import ABLATIONS

SETTINGS = ("current", "legacy", "contact")


def compact(rows: list[dict]) -> dict:
    keys = list(rows[0])
    require(all(list(r) == keys for r in rows), "Inconsistent scalar panel")
    values = np.asarray([list(r.values()) for r in rows], dtype=float)
    require(np.isfinite(values).all(), "Nonfinite metric")
    return dict(zip(keys, values.mean(0).tolist()))


def ablate_sources(root: Path = RESULTS, seeds: tuple = p1.DEV_SEEDS) -> dict:
    digests, model_digests = {}, {}
    by_arm = {k: [] for k in ABLATIONS}
    for seed in seeds:
        by_seed = {}
        for name, changes in ABLATIONS.items():
            path = root / "source_terms" / f"source-{seed}-{name}.json"
            r = read(path)
            require((r["seed"], r["split"], r["arm"]) == (seed, "dev", name), "Wrong source cell")
            check_files(r["file_sha256"])
            check_integrity(r["integrity"])
            digests[path.name] = sha256(path.read_bytes()).hexdigest()
            require(r["config"] == asdict(p1.RouteAP1Config(**changes)) and r["source"]["steps"] == 160,
                    "Wrong single-term control")
            require(r["n_eval"] == 24 and r["open_loop_split"] == [64, 32], "Different panel size")
            for policy in r["policies"].values():
                check_outcomes(policy["outcomes"], 24, policy["success"], policy["collision"])
            if name in ("full", "none"):
                arm = "raw_sadl" if name == "full" else "raw_unregularized"
                old = read(root / "features" / f"features-{seed}-{arm}.json")
                for k in ("policies", "test_starts_sha256", "metrics", "probes"):
                    require(r[k] == old[k], f"Frozen-source replication mismatch in {k}")
                require(r["source"]["source_key"] == old["source"]["source_key"], "Different sources")
            row = {**r["metrics"], **{f"{k}_success": v["success"] for k, v in r["policies"].items()},
                   "expert_action_r2": r["probes"]["expert_action_z"]["r2"],
                   "body_r2": r["probes"]["body_z"]["r2"],
                   "heldout_supply_loss": r["heldout_sadl"]["loss_s"]}
            for h, measures in r["open_loop"].items():
                losses = measures["normalized_error"]
                row.update({f"open_{h}_{k}": v for k, v in losses.items()})
                row.update({f"r2_{h}_{k}": v["r2"] for k, v in measures.items() if k != "normalized_error"})
                row[f"shuffle_gap_{h}"] = losses["shuffled_m"] - losses["full"]
                row[f"memory_readout_gain_{h}"] = measures["zm_plan"]["r2"] - measures["z_plan"]["r2"]
            by_arm[name].append(row)
            by_seed[name] = r
        for k in ("test_starts_sha256", "open_loop_sha256", "torch", "mujoco", "gpu_uuid"):
            require(len({r[k] for r in by_seed.values()}) == 1, f"Unmatched {k}")
        model_digests[str(seed)] = {k: r["trained_model_sha256"] for k, r in by_seed.items()}
    tests = {f"full-{arm}/{name}": ([r[name] for r in by_arm["full"]], [r[name] for r in rows])
             for arm, rows in by_arm.items() if arm != "full"
             for name in ("eff_rank_Z", "open_5_full", "direct_success", "mpc_success")}
    return {"split": "dev", "seeds": seeds, "input_sha256": digests, "models": model_digests,
            "means": {k: compact(v) for k, v in by_arm.items()}, "per_seed": by_arm, "comparisons": family(tests)}


def _outcome_means(arm: dict, ref: dict, labels: list, regimes: list) -> dict:
    x = np.asarray(arm["outcomes"])
    u = np.asarray(arm["first_actions"])
    g = np.asarray(arm["gains"])
    active = np.asarray(arm["enabled"])
    require(x.shape == u.shape == active.shape == g.shape == (36, 2), "Incomplete response cell")
    require(np.isin(x, [0, 1]).all() and (x.sum(1) <= 1).all(), "Invalid response outcomes")
    require(np.abs(u).max() <= 1 and np.abs(g).max() <= 2.60001, "Exceeded response bounds")
    require(np.array_equal(g[~active], np.ones_like(g[~active])), "Changed gain outside adaptation")
    require(len(arm["steps"]) == 36 and all(1 <= v <= 50 for v in arm["steps"]), "Budget mismatch")
    nominal = np.asarray(labels) == "nominal"
    target = ~nominal
    out = {
        "success": float(x[target, 0].mean()), "collision": float(x[target, 1].mean()),
        "nominal_success": float(x[nominal, 0].mean()), "nominal_collision": float(x[nominal, 1].mean()),
        "active_rate": float(active[target].any(-1).mean()),
        "nominal_active_rate": float(active[nominal].any(-1).mean()),
        "first_action_change": float(np.linalg.norm((u - ref["first_actions"])[target], axis=1).mean()),
    }
    for k in regimes:
        m = np.asarray(labels) == k
        out[f"{k}_success"] = float(x[m, 0].mean())
        out[f"{k}_collision"] = float(x[m, 1].mean())
    if arm["predictions"] is not None:
        expected_steps = np.asarray(ref["steps"])
        for h in (1, 3, 5):
            cell = arm["predictions"][str(h)]
            require(np.array_equal(cell["windows"], (expected_steps - h + 1).clip(min=0)),
                    "Mismatched prediction windows")
            require(cell["persistence"] == ref["predictions"][str(h)]["persistence"],
                    "Different prediction evaluation trajectories")
            keep = target & (expected_steps >= h)
            mse = np.asarray(cell["mse"])[keep].mean()
            persist = np.asarray(cell["persistence"])[keep].mean()
            require(persist > 1.e-12, "Degenerate persistence denominator")
            out[f"norm_{h}"] = float(mse / persist)
    return out


def check_response_cell(r: dict, seed: int, setting: str, p1_record: dict | None = None) -> dict:
    require(r["setting"] == setting and r["seed"] == seed and r["split"] == "dev", "Response ID mismatch")
    require(r["revision"] == "source-goal-matched-contact-v2" and r["protocol"] == protocol(setting),
            "Wrong response protocol")
    check_files(r["file_sha256"])
    check_integrity(r["integrity"])
    require(r["n_support_episodes"] == r["n_target_demonstrations"] == 0 and r["n_reference"] == 32
            and r["n_probe_transitions"] == PROBE_LENGTH, "Unfair support budget")
    require(len(set(r["start_keys"])) == 36, "Repeated trajectories")
    if setting == "contact":
        starts = r["public_initial_sha256"][12:]
        require(starts[:8] == starts[8:16] == starts[16:], "Unpaired contact geometries")
    labels = r["labels_evaluation_only"]
    regimes = list(protocol(setting))[1:]
    require(labels == ["nominal"]*12 + [k for k in regimes for _ in range(8)], "Unbalanced panel")
    arms = r["arms"]
    require(set(arms) == set(METHODS), "Incomplete arm comparison")
    if p1_record is not None:
        baseline = p1_record["arms"]["frozen_direct_actor"]
        require(p1_record["source_training"]["source_key"] == r["source_key"], "Source mismatch")
        require(arms["direct"]["outcomes"] == baseline["nominal_outcomes"] + baseline["target_outcomes"],
                f"Direct replication failed for {setting}/{seed}")
    values = {}
    for name, cfg in METHODS.items():
        expected_config = asdict(cfg) if cfg is not None else None
        require(arms[name]["config"] == expected_config, "Changed method")
        values[name] = _outcome_means(arms[name], arms["quiet_direct"], labels, regimes)
        if name != "direct":
            g = np.asarray(arms[name]["gains"])
            expected = (g * arms["quiet_direct"]["first_actions"]).clip(-1, 1)
            require(np.max(np.abs(expected - arms[name]["first_actions"])) < 2e-6, "First-action mismatch")
    ring, cosine = arms["jepa_ring"], arms["jepa_cosine"]
    difference = np.max(np.abs(np.asarray(ring["gains"]) - cosine["gains"]))
    require(difference < 1e-4, "Fixed-cosine response and ring calculation disagree")
    require(ring["predictions"] == arms["jepa_linear_inverse"]["predictions"],
            "Controller exponent should not affect matched predictions")
    return {"metrics": values, "max_cosine_gain_gap": float(difference),
            "cosine_outcome_differences": int(np.any(np.asarray(ring["outcomes"]) != cosine["outcomes"], 1).sum())}


def responses(root: Path = RESULTS, seeds: tuple = p1.DEV_SEEDS, *, verify_source: bool = True) -> dict:
    results = {}
    nominal_keys = {}
    for setting in SETTINGS:
        cells, inputs = [], {}
        for seed in seeds:
            path = root / "response" / f"response-{seed}-{setting}.json"
            r = read(path)
            inputs[path.name] = sha256(path.read_bytes()).hexdigest()
            other = None
            if verify_source:
                source = read(root / "source_terms" / f"source-{seed}-full.json")
                require(source["trained_model_sha256"] == r["trained_model_sha256"], "Weights differ")
                if setting in ("current", "legacy"):
                    reports = read(root / f"p1_paired_{setting}_dev.json")["per_seed_records"]
                    other = next(row for row in reports if row["seed"] == seed)
            nominal = [r["start_keys"][:12], r["trained_model_sha256"], r["source_goal_offset"],
                       [a["outcomes"][:12] for a in r["arms"].values()]]
            require(nominal == nominal_keys.setdefault(seed, nominal), "Nominal replication failed")
            cells.append(check_response_cell(r, seed, setting, other))
        stats = {method: [cell["metrics"][method] for cell in cells] for method in METHODS}
        tests = {f"jepa_ring-{name}/{key}": ([s[key] for s in stats["jepa_ring"]], [s[key] for s in stats[name]])
                 for name in ("quiet_direct", "jepa_sum", "jepa_no_m", "latent_ring", "velocity_sum",
                              "velocity_ring", "frame4", "jepa_linear_inverse", "jepa_shuffle")
                 for key in ("success", "collision", "norm_5")}
        results[setting] = {
            "input_sha256": inputs, "means": {k: compact(v) for k, v in stats.items()},
            "per_seed": stats, "comparisons": family(tests),
            "max_cosine_gain_gap": max(c["max_cosine_gain_gap"] for c in cells),
            "cosine_outcome_differences": sum(c["cosine_outcome_differences"] for c in cells),
        }
    return {"split": "dev", "seeds": seeds, "panels": results, "p1_verified": verify_source}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, fn in (("source_terms", ablate_sources), ("response", responses)):
        result = fn(args.root)
        path = args.root / f"{name}_summary.json"
        if args.verify or path.exists():
            require(read(path) == json.loads(json.dumps(result)), f"Summary mismatch in {name}")
        else:
            p1.save_strict_json(path, result)
        print(f"Verified {name} across {len(result['seeds'])} seeds")


if __name__ == "__main__":
    main()
