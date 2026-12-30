"""Combine v4 development runs. Exact sign flips use paired seeds, never steps or episodes."""

from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
from statistics import mean
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mqr.jepa.continual_stream_v4 import (
    ContinualStreamConfig, build_continual_stream_v4, verify_stream_antishortcut_gate,
)

SEEDS = (9401, 9403, 9405, 9407)
SUITES = ("pushcube_partial_contact", "pushcube_state_multievent")
STREAMS = ("legacyopt", "balancedopt", "fast", "opt", "early")
REPLAYS = {"opt": ("mqr_jepa_grow", 9407), "fast": ("mqr_jepa_grow", 9407),
           "legacyopt": ("selfsup_single_step", 9405)}


def check_streams() -> dict[str, Any]:
    """Repeat the standard preflight on a separate audit stream for every dev seed."""
    cfg = ContinualStreamConfig(episodes_per_phase=16)
    gates = {}
    for seed in SEEDS:
        audit_seed = seed * 1009 + 211
        stream = build_continual_stream_v4(seed=audit_seed, cfg=cfg)
        result = verify_stream_antishortcut_gate(stream.episodes, max_shortcut_acc=0.55)
        gates[str(seed)] = dict(audit_seed=audit_seed, **result)
    return gates


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    """Two-sided exact paired sign randomization, including ties."""
    if len(a) != len(SEEDS) or len(b) != len(SEEDS):
        raise ValueError("Missing development seeds")
    delta = [x - y for x, y in zip(a, b)]
    null = [abs(sum(x * sign for x, sign in zip(delta, signs)))
            for signs in itertools.product((-1, 1), repeat=len(delta))]
    return dict(a=mean(a), b=mean(b), differences=delta, gain=mean(delta),
                p_two=mean(v >= abs(sum(delta)) - 1e-12 for v in null))


def combine(directory: Path) -> dict[str, Any]:
    """Use only the named final protocols. Keep failed checks and all four paired seeds."""
    def read(name: str) -> dict:
        return json.loads((directory / f"{name}.json").read_text())

    gates = check_streams()
    tests = {}
    source = {}
    for name in ("base", *SUITES):
        runs = read(name)["records"]
        source[name] = runs
        def values(recipe: str) -> list[float]:
            rows = sorted((r for r in runs if r["recipe"] == recipe), key=lambda r: r["seed"])
            if tuple(r["seed"] for r in rows) != SEEDS or any(r["integrity"]["exact_overlap"] for r in rows):
                raise ValueError("Invalid held-out source data")
            return [r["closed"]["success_rate" if name == "base" else "cf_success"] for r in rows]
        for recipe in (("balanced", "vicreg", "vicreg_balanced") if name == "base" else ("vicreg_balanced",)):
            tests[f"{name}_{recipe}_vs_legacy"] = paired(values(recipe), values("legacy"))

    health = {}
    fields = ("eff_rank_H_phase1", "eff_rank_Z_phase1", "eff_rank_H", "eff_rank_Z",
              "collapse_seed_phase1", "collapse_seed", "tr_excess", "phase1_cf_success",
              "post_phase2_old_cf_success", "post_phase2_new_cf_success", "growth_admitted")
    for name in ("legacy", "balance"):
        raw = read(name)
        if not raw["smoke"] or not raw["antishortcut_gate"].get("skipped_for_smoke"):
            raise ValueError("Expected diagnostic Exp1 smoke inputs")
        health[name] = {"gate": raw["antishortcut_gate"], "thresholds": raw["collapse_criteria"],
                        "overrides": raw["source_training_overrides"]}
        for suite in SUITES:
            data = raw["suites"][suite]
            if tuple(data["seeds"]) != SEEDS:
                raise ValueError("Mismatched Exp1 seeds")
            health[name][suite] = {
                arm: {k: [rec["metrics"][k]["per_seed"][str(s)] for s in SEEDS] for k in fields}
                for arm, rec in data["arms"].items()}

    streams = {}
    keys = ("new_task_success", "R_old", "R_old_ref", "nominal_false_route_rate", "nominal_override_rate",
            "nominal_action_max_diff_all_steps", "D_revisit_ring_step_rate", "rings_added", "readouts_added",
            "dynamics_slots_added", "noise_false_growth_count", "cumulative_feedback", "cumulative_feedback_steps",
            "adapt_ms_p95", "D_revisit_new_growth_count", "D_revisit_wake_rate",
            "mid_episode_switch", "ring_execution", "prediction_gate_counts", "total_runtime_bytes")
    for name in STREAMS:
        raw = read(name)
        cfg = raw["meta"]["config"]
        if not (raw["stream_integrity_all_seeds_ok"] and raw["meta"]["smoke"]
                and tuple(raw["meta"]["seeds"]) == SEEDS and cfg["strict_prediction"]
                and cfg["persistent_routing"] == (name != "fast")
                and cfg.get("early_route_votes", False) == (name == "early")
                and cfg["balanced_base"] == (name != "legacyopt")
                and cfg["sadl_demand_type"] == ("vicreg" if name in {"fast", "opt", "early"} else "sigreg")):
            raise ValueError(f"Invalid Exp3 run {name}")
        arms = {}
        for arm, data in raw["arms"].items():
            rows = []
            for seed in SEEDS:
                r = data["per_seed"][str(seed)]
                if arm.startswith("selfsup") and (r["cumulative_feedback"] or r["cumulative_feedback_steps"]):
                    raise ValueError("Target feedback in self-supervised stream")
                m = dict(seed=seed, **{k: r[k] for k in keys})
                m["phases"] = {phase: {k: v[k] for k in ("n_episodes", "success_rate", "rings_added", "gauge_steps",
                                                         "action_steps", "nonzero_slot_steps", "non_nominal_episodes",
                                                         "D_ring_active_steps", "mean_step_latency_ms")}
                               for phase, v in r["per_phase"].items()}
                m["trials"] = r["ring_trials"]
                rows.append(m)
            arms[arm] = rows
        trials = [trial for r in arms["selfsup_grow"] for trial in r["trials"]]
        streams[name] = dict(meta=raw["meta"], arms=arms,
                             first_seed_preflight_passed=raw["antishortcut_audit"]["antishortcut_passed"],
                             stream_integrity_all_seeds_ok=raw["stream_integrity_all_seeds_ok"],
                             expert_audit=raw["expert_solvability_audit"],
                             strict_trials=dict(count=len(trials), committed=sum(t["committed"] for t in trials),
                                                status=Counter(t.get("future_status", "unscored") for t in trials),
                                                failures={k: Counter(f for t in trials for f in
                                                                     t.get(k, {}).get("failures", []))
                                                          for k in ("validation", "future")}))
        for experiment, reference in (("selfsup_grow", "selfsup_no_ring_growth"),
                                      ("selfsup_grow", "selfsup_single_step"),
                                      ("mqr_jepa_grow", "dynamic_no_ring_growth")):
            if experiment in arms:
                tests[f"{name}_{experiment}_vs_{reference}"] = paired(
                    [r["new_task_success"] for r in arms[experiment]],
                    [r["new_task_success"] for r in arms[reference]])

    for key in ("new_task_success", "R_old"):
        tests[f"opt_vs_legacyopt_selfsup_grow_{key}"] = paired(
            *[[r[key] for r in streams[n]["arms"]["selfsup_grow"]] for n in ("opt", "legacyopt")])

    replays = {}
    for name, (arm, seed) in REPLAYS.items():
        raw = read("recheck_" + name)
        if (raw["meta"]["config"] != streams[name]["meta"]["config"] or raw["meta"]["seeds"] != [seed]
                or not raw["stream_integrity_all_seeds_ok"]):
            raise ValueError(f"Replay protocol differs for {name}")
        row = raw["arms"][arm]["per_seed"][str(seed)]
        orig = streams[name]["arms"][arm][SEEDS.index(seed)]
        def actions(events: list[dict]) -> list[dict]:
            return [{k: v for k, v in e.items() if k != "reactivated"} for e in events]
        agreement = (actions(row["ring_execution"]) == actions(orig["ring_execution"])
                     and all(row[k] == orig[k] for k in ("new_task_success", "R_old", "cumulative_feedback")))
        replays[name] = dict(meta=raw["meta"], arm=arm, seed=seed, ring_counts_and_outcomes_match=agreement,
                             preflight_passed=raw["antishortcut_audit"]["antishortcut_passed"],
                             ring_execution=row["ring_execution"])

    oscillator = read("revisit")["records"]
    def synth(persistent: bool, grow: bool, key: str) -> list[float]:
        group = sorted((r for r in oscillator if r["persistent"] == persistent and r["growth"] == grow),
                       key=lambda r: r["seed"])
        if tuple(r["seed"] for r in group) != SEEDS:
            raise ValueError("Missing synthetic controls")
        return [r[key] for r in group]
    tests["synthetic_persistent_grow_vs_no_growth_rmse"] = paired(
        synth(True, True, "revisit_rmse"), synth(True, False, "revisit_rmse"))
    tests["synthetic_persistent_vs_original_misroute_steps"] = paired(
        synth(True, True, "calm_misroute_steps"), synth(False, True, "calm_misroute_steps"))
    fixed = read("fixed4")["records"]
    for seed in SEEDS:
        group = [r for r in fixed if r["seed"] == seed]
        if len(group) != 4 or any(
            not r["frozen_bank"] or r["frozen_bank"] != group[0]["frozen_bank"]
            or r["episodes"][:14] != group[0]["episodes"][:14] or len(r["pulse_probes"]) != 20
            for r in group
        ):
            raise ValueError("Mismatched fixed-bank controls")
        for r in group:
            r["false_wakes"] = sum(x["false_wake"] for x in r["pulse_probes"] if x["pulse_at"] >= 0)
            r["clean_false_wakes"] = sum(x["false_wake"] for x in r["pulse_probes"] if x["pulse_at"] < 0)

    def fixed_results(persistent: bool, early: bool, key: str) -> list[float]:
        group = sorted((r for r in fixed if r["persistent"] == persistent and r["early_route_votes"] == early),
                       key=lambda r: r["seed"])
        if tuple(r["seed"] for r in group) != SEEDS:
            raise ValueError("Missing fixed-bank control")
        return [r[key] for r in group]

    for key in ("false_wakes", "calm_misroute_steps", "reuse_steps", "revisit_rmse"):
        for early, label in ((False, "original"), (True, "early_single")):
            tests[f"fixed_early_persistent_vs_{label}_{key}"] = paired(
                fixed_results(True, True, key), fixed_results(False, early, key))
    return dict(development_only=True, seed_order=SEEDS, source=source, exp1_smoke=health,
                exp3_preflight_by_seed=gates, exp3_all_passed=all(g["antishortcut_passed"] for g in gates.values()),
                exp3=streams, exp3_replays=replays, synthetic=oscillator, fixed_bank=fixed, paired_seed_checks=tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = combine(args.directory)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")
    print(json.dumps(result["paired_seed_checks"], indent=2))
