"""Compare matched E1 memory controls without reselecting successful trials.

Report rescues and harms, action changes on common live prefixes, and the
per-training-seed changes over a balanced panel. Timing is descriptive only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import applied, audit, check, paired, read


# Each contrast is (intervention, control). Additional contrasts should be
# identified as exploratory if added after observing the corresponding data.
MATCHED = {
    "progress_ring": ("progress_swap", "progress_sum", "progress_last", "progress_endpoint",
                      "progress_always"),
    "retention_ring": ("retention_swap", "retention_sum", "retention_last", "retention_endpoint",
                       "retention_observed", "retention_error", "retention_fixed", "retention_reverse"),
    "inverse_ring": ("inverse_swap", "inverse_sum", "inverse_last", "inverse_parallel",
                     "inverse_cross", "inverse_isotropic", "inverse_scalar", "inverse_command",
                     "inverse_goal", "inverse_reverse"),
    "replan_ring": ("replan_swap", "replan_sum", "replan_endpoint", "replan_scalar",
                    "replan_observed", "replan_reverse", "replan_fixed"),
    "frame_ring": ("frame_swap", "frame_first_swap", "frame_second_swap", "frame_sum", "frame_ema",
                   "frame_last", "frame_reset", "frame_stateless", "frame_no_feedback",
                   "frame_reverse", "frame_no_terminal", "transport_command"),
    "transport_ring": ("transport_swap", "transport_sum", "transport_endpoint",
                       "transport_goal", "transport_command", "transport_reverse"),
    "path_ring": ("path_swap", "path_sum", "path_last", "endpoint", "ring"),
    "ring": ("reverse", "ema", "endpoint", "additive"),
    "motor_ring": ("motor_cache", "motor_random", "motor_reverse", "motor_additive"),
    "motor_additive": ("motor_mean",),
}


def compare(x: dict, y: dict) -> dict:
    """Matched memory variants on the same solve inputs. x is the intervention."""
    def config(r):
        return {k: v for k, v in r["adapter"].items() if k != "mode"}
    if (x["mode"], y["mode"]) == ("frame_ring", "transport_command"):
        # This is a different action law with matching Direct invocations.
        # It is a reference, not a one-factor ablation of the frame.
        check(x["adapter"]["gain"] == y["adapter"]["gain"], "Unmatched gains")
        check([p["unmodified_plan_sha256"] for p in x["trace"]["plans"]] ==
              [p["unmodified_plan_sha256"] for p in y["trace"]["plans"]], "Different Direct plans")
    else:
        check(config(x) == config(y), "Only the memory/control mode may differ")
    cell = paired(y, x)
    a, b = x["trace"], y["trace"]
    if x["mode"] == "progress_ring" and y["mode"].startswith("progress_"):
        for pa, pb in zip(a["plans"], b["plans"]):
            for field in ("slots", "forward_calls", "endpoint_mse", "persistence_mse", "eligible"):
                check(pa.get(field) == pb.get(field), "Different progress evidence: " + field)
            if y["mode"] != "progress_always":
                check(pa.get("admitted") == pb.get("admitted"), "Gate differs across memory controls")
            if y["mode"] != "progress_endpoint":
                check(pa["forecast_bytes"] == pb["forecast_bytes"], "Unmatched path memory")
    if x["mode"] == "path_ring" and y["mode"] in ("path_swap", "path_sum", "path_last"):
        for pa, pb in zip(a["plans"], b["plans"]):
            for field in ("slots", "forecast_bytes", "forward_calls", "endpoint_mse", "persistence_mse"):
                check(pa.get(field) == pb.get(field), "Unmatched path experiment: " + field)
    if x["mode"] == "frame_ring" and y["mode"].startswith("frame_"):
        for pa, pb in zip(a["plans"], b["plans"]):
            for field in ("slots", "forecast_bytes", "frame_writer_bytes", "frame_state_bytes", "forward_calls",
                          "unmodified_plan_sha256", "endpoint_mse", "persistence_mse"):
                check(pa.get(field) == pb.get(field), "Unmatched frame experiment: " + field)
    if x["mode"] == "replan_ring" and y["mode"].startswith("replan_"):
        for pa, pb in zip(a["plans"], b["plans"]):
            for field in ("slots", "forecast_bytes", "forward_calls", "endpoint_mse",
                          "persistence_mse", "incremental_gain_bytes"):
                check(pa.get(field) == pb.get(field), "Unmatched replan experiment: " + field)
    if x["mode"] == "retention_ring" and y["mode"].startswith("retention_"):
        for pa, pb in zip(a["plans"], b["plans"]):
            for field in ("slots", "forecast_bytes", "coefficient_bytes", "forward_calls",
                          "endpoint_mse", "persistence_mse", "actor_block", "before"):
                check(pa.get(field) == pb.get(field), "Unmatched actor input: " + field)
    if x["mode"] == "inverse_ring" and y["mode"].startswith("inverse_"):
        for pa, pb in zip(a["plans"], b["plans"]):
            for field in ("slots", "forecast_bytes", "forward_calls", "inverse_writer_bytes",
                          "inverse_state_bytes", "correction_bytes", "unmodified_plan_sha256",
                          "endpoint_mse", "persistence_mse"):
                check(pa.get(field) == pb.get(field), "Unmatched response experiment: " + field)
    if x["mode"] == "transport_ring" and y["mode"].startswith("transport_"):
        for pa, pb in zip(a["plans"], b["plans"]):
            for field in ("slots", "forecast_bytes", "motion_writer_bytes", "forward_calls",
                          "unmodified_plan_sha256", "endpoint_mse", "persistence_mse"):
                check(pa.get(field) == pb.get(field), "Unmatched transport experiment: " + field)
    return {
        "intervention": cell["adapted"], "control": cell["direct"], "n": cell["denominator"],
        "rescued": cell["rescued"], "harmed": cell["harmed"], "delta": cell["delta"],
        "replanned": cell["replanned"], "changed_sent": cell["changed_executed"],
        **action_effect(x, y),
    }


def action_effect(x: dict, y: dict) -> dict:
    """Compare inputs to dynamics after a possible hidden actuator and TwoRoom clipping."""
    p, q = applied(x), applied(y)
    count = min(len(p), len(q))
    alive = np.minimum(x["trace"]["live_steps"], y["trace"]["live_steps"])
    common = np.arange(25, count)[:, None] < alive[None, :]
    p, q = p[25:count], q[25:count]
    if x["task"] == "tworoom":
        p, q = (np.clip(t.astype(np.float32), -1., 1.) for t in (p, q))
    diff = np.zeros(common.shape, dtype=np.float64)
    diff[common] = np.linalg.norm(p[common].astype(np.float64) - q[common].astype(np.float64), axis=-1)
    changed = (diff > 0).any(0)
    diverge = np.not_equal(x["episode_successes"], y["episode_successes"])
    check(not (diverge & ~changed).any(), "Outcome differs without applied action change")
    return {"n_common_steps_after_feedback": int(common.sum()), "n_changed_after_dynamics_input": int(changed.sum()),
            "n_changed_l2_over_1e_4": int((diff > 1e-4).any(0).sum()),
            "l2_rms_after_feedback": float(np.square(diff[common]).mean()**.5) if common.any() else None}


def contrast(rows: list[tuple[dict, dict]]) -> dict:
    cell, seeds, tasks = {}, defaultdict(list), defaultdict(list)
    for x, y in rows:
        task, seed = x["task"], x["train_seed"]
        key = f"{task}-s{seed}-e{x['eval_seed']}"
        check(key not in cell, "Duplicate contrast")
        outcome = cell[key] = compare(x, y)
        seeds[str(seed)].append(outcome["delta"])
        tasks[task].append(outcome["delta"])
    return {
        "intervention": rows[0][0]["mode"], "control": rows[0][1]["mode"], "cells": cell,
        "macro_delta": float(np.mean([r["delta"] for r in cell.values()])),
        "train_seed_delta": {s: float(np.mean(v)) for s, v in seeds.items()},
        "task_delta": {t: float(np.mean(v)) for t, v in tasks.items()},
        "counts": {name: sum(r[name] for r in cell.values()) for name in (
            "intervention", "control", "n", "rescued", "harmed", "replanned", "changed_sent",
            "n_changed_after_dynamics_input", "n_changed_l2_over_1e_4")},
    }


def report(folder: Path) -> dict:
    check(audit(folder) == read(folder / "summary.json"), "Run the paired-action audit first")
    rows = defaultdict(dict)
    for path in sorted(folder.glob("*-s*-e*-*.json")):
        r = read(path)
        rows[r["task"], r["train_seed"], r["eval_seed"]][r["mode"]] = r
    modes = sorted(next(iter(rows.values())))
    comparisons = {
        f"{x}_minus_{y}": contrast([(cell[x], cell[y]) for cell in rows.values()])
        for x, controls in MATCHED.items() for y in controls if x in modes and y in modes
    }
    storage = {}
    for mode in modes:
        series = defaultdict(set)
        for (task, _, _), d in rows.items():
            for plan in d[mode]["trace"].get("plans", []):
                size, rem = divmod(plan["forecast_bytes"], plan["batch"])
                check(rem == 0, "Malformed memory size")
                series[task].add(size)
        if mode.startswith(("replan_", "retention_")):
            # The second solve uses a scalar, plus an intent axis only for replan.
            field, width = (("incremental_gain_bytes", 193) if mode.startswith("replan_")
                            else ("coefficient_bytes", 1))
            for cell in rows.values():
                plans = cell[mode]["trace"]["plans"]
                for i,p in enumerate(plans):
                    extra = p.get(field, 0)
                    check(extra == i*p["batch"]*width*4, "Wrong active gain size")
                    check((p["forecast_bytes"]-extra)*plans[0]["batch"] ==
                          plans[0]["forecast_bytes"]*p["batch"], "Forecast tensor size changed")
        else:
            check(all(len(v) == 1 for v in series.values()), "Unexpected trace size change")
        storage[mode] = {t: max(v) for t, v in series.items()}
    return {"per_slot_forecast_tensor_bytes": storage, "comparisons": comparisons}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = report(args.folder)
    path = args.folder / "memory_effects.json"
    if args.verify or path.exists():
        check(data == read(path), "Memory-effect report changed")
    else:
        path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    for key, row in data["comparisons"].items():
        print(key, row["counts"], "macro", round(row["macro_delta"], 5))


if __name__ == "__main__":
    main()
