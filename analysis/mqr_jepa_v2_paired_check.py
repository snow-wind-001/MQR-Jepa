"""Recompute v2 paired contrasts from existing JSON, without invoking any training.

Run with Python and NumPy. The unit of analysis is a whole seed. Additional
domain slices, P1 contrasts, and v3 holdout summaries are exploratory.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis/results/mqr_jepa_v2"
V3 = ROOT / ".rsi_workspace_v3/eval_runs"


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _test(diff: np.ndarray) -> dict:
    signs = np.asarray(list(product((-1, 1), repeat=len(diff))))
    perm = (signs * diff).mean(axis=1)
    return {
        "delta": float(diff.mean()),
        "wins": int((diff > 1e-12).sum()),
        "p_one": float((perm >= diff.mean() - 1e-12).mean()),
        "p_two": float((np.abs(perm) >= abs(diff.mean()) - 1e-12).mean()),
    }


def _holm(rows: dict, p: str = "p_two") -> None:
    adj = 0.0
    for i, row in enumerate(sorted(rows.values(), key=lambda x: x[p])):
        adj = min(1.0, max(adj, (len(rows) - i) * row[p]))
        row[p + "_holm"] = adj


def _compare(values: dict, ref: str, pairs: dict, reverse: bool = False) -> dict:
    rows = {}
    for key in pairs:
        method = key.split("_vs_")[-1]
        base = "mqr_zero_k4" if key.startswith("mqr_k4_vs_") else ref
        diff = values[base] - values[method]
        rows[key] = _test(-diff if reverse else diff)
    _holm(rows)
    for key, row in rows.items():
        for ours, theirs in (("delta", "mean_diff"), ("p_two", "p_exact_signflip"),
                             ("p_two_holm", "p_holm")):
            np.testing.assert_allclose(row[ours], pairs[key][theirs], atol=1e-12, rtol=0)
    return {"means": {k: float(v.mean()) for k, v in values.items()}, "contrasts": rows}


def _suites() -> dict:
    data = _read(DATA / "sota_robotics_benchmark_v2_fresh.json")
    seeds = data["seeds"]

    def vals(metric: dict) -> np.ndarray:
        return np.array([metric["per_seed"][str(s)] for s in seeds])

    out = {"seeds": seeds}
    for suite, cells, macro, pattern in (
        ("suite_a", "cells", "macro_all_po", ""),
        ("suite_a", "cells", "macro_zeroshot_16to64", "16to64"),
        ("suite_a", "cells", "macro_t2_temporal_order", "t2_order"),
        ("suite_b", "per_shift", "macro_all_shifts", ""),
    ):
        raw = data[suite]
        agg = raw[macro]
        group = [v["methods"] for k, v in raw[cells].items() if pattern in k]
        scores = {}
        for m, reported in agg["methods"].items():
            scores[m] = np.mean([vals(row[m]["success"]) for row in group], axis=0)
            np.testing.assert_allclose(scores[m], vals(reported), atol=1e-12, rtol=0)
        if suite == "suite_a":
            out[macro] = _compare(scores, "mqr_jepa_zero", agg["mqr_vs_baselines"])
        else:
            out[macro] = _compare(scores, "mqr_zero_k0", agg["comparisons"])
            methods = ("mqr_zero_k0", "jepa_ttt_selfsup_k0", "zero_shot_intact", "zero_shot_mqr")
            out["mean_fit_ms"] = {
                m: float(np.mean([vals(row[m]["adapt_ms"]) for row in group])) for m in methods[:2]
            }
            out["by_domain"] = {
                dom: {m: float(np.mean([vals(row["methods"][m]["success"])
                                        for name, row in raw[cells].items() if dom in name]))
                      for m in methods} for dom in ("tworoom", "reacher", "pushcube")
            }
            slices = {
                "outside_tworoom": [name for name in raw[cells] if not name.startswith("tworoom/")],
                "pushcube_single_factor": ["pushcube/" + label for label in
                                           ("mass_4x", "friction_2.3x", "gear_0.6x", "damping_3x")],
            }
            slices["pushcube_single_factor_except_mass"] = slices["pushcube_single_factor"][1:]
            out["exploratory_subsets"] = {}
            for subset, names in slices.items():
                sub = {m: np.mean([vals(raw[cells][s]["methods"][m]["success"])
                                   for s in names], axis=0) for m in methods}
                out["exploratory_subsets"][subset] = {
                    "means": {m: float(v.mean()) for m, v in sub.items()},
                    "k0_vs_unadapted_intact_uncorrected": _test(sub["mqr_zero_k0"] - sub["zero_shot_intact"]),
                }
    for suite, field, key, ref in (
        ("suite_c", "shifted_success", "comparisons_shifted_success", "mqr_surprise_bank"),
        ("suite_c", "true_task_id_free_f_old", "comparisons_forgetting_reduction", "mqr_surprise_bank"),
        ("suite_d", "success", "mqr_vs_baselines", "mqr_jepa_zero"),
    ):
        for dom, group in data[suite]["domains"].items():
            scores = {k: vals(v[field]) for k, v in group["methods"].items()}
            out[f"{dom}_{field}"] = _compare(scores, ref, group[key], "forgetting" in key)
    return out


def _p1() -> dict:
    data = _read(DATA / "p1_dynamics_ablation.json")
    n = data["n_eval_per_seed"]
    scenarios = list(data["scenarios"].values())
    arms = {}
    for method in scenarios[0]["arms"]:
        rates = np.array([s["arms"][method]["per_seed"] for s in scenarios])
        # Four decimal places in the file, with fixed counts in each cell.
        counts = np.rint(n * rates)
        np.testing.assert_allclose(counts / n, rates, atol=0.000051, rtol=0)
        arms[method.split("_")[0]] = counts.mean(axis=0) / n
    return {
        "seeds": data["seeds"],
        "means": {k: float(v.mean()) for k, v in arms.items()},
        "uncorrected": {f"{a}_vs_{b}": _test(arms[a] - arms[b]) for a, b in
                        (("A2b", "A6a"), ("A0", "A1"), ("A2b", "A2"), ("A4", "A0"))},
    }

def _rsi() -> dict:
    base, final, compare = [_read(DATA / f"rsi_v2_oneshot_fresh_{name}.json")
                            for name in ("baseline", "final", "compare")]
    families = list(base["family_means"])
    seeds = base["seeds"]
    matrix = np.array([[[run["per_case"][f"{f}@{s}"] for s in seeds] for f in families]
                       for run in (base, final)])
    diff = matrix[1] - matrix[0]
    for run in (base, final):
        assert [v for k, v in run["per_case"].items() if "@" not in k] == [1.0] * 4
    overall = compare["overall_seed_clustered"]
    np.testing.assert_allclose(diff.mean(axis=0), overall["seed_deltas"], atol=1e-12)
    factor = diff.size / (diff.size + 4)
    quality = _test(diff.mean(axis=0) * factor)
    np.testing.assert_allclose(quality["delta"], final["quality"] - base["quality"], atol=1e-12)
    quality["ci95_rescaled_from_reported_seed_bootstrap"] = [
        factor * overall[k] for k in ("ci95_low", "ci95_high")
    ]
    pillars = {}
    for prefix, name in (("po_", "po_memory_extrap"), ("zero_", "zero_expert_k0"),
                         ("fs_", "fewshot_k4_transfer"), ("continual_", "continual_taskid_free")):
        sample = diff[[f.startswith(prefix) for f in families]].mean(axis=0)
        np.testing.assert_allclose(sample, compare["pillars_seed_clustered"][name]["seed_deltas"], atol=1e-12)
        pillars[name] = _test(sample)
    for p, field in (("p_one", "p_holm_one_sided"), ("p_two", "p_holm_two_sided")):
        _holm(pillars, p)
        for name, row in pillars.items():
            np.testing.assert_allclose(row[p + "_holm"], compare["pillars_seed_clustered"][name][field])
    tr = np.array(["tworoom" in f for f in families])
    cont = {}
    for name, run in (("before", base), ("after", final)):
        results = [s["reacher_adapt_continual"]["continual"] for s in run["seed_details"].values()]
        cont[name] = {k: float(np.mean([r[k] for r in results])) for k in (
            "old_success_task_id_free", "shifted_success_mean", "old_false_activation_rate",
            "regime_routing_acc", "true_task_id_free_f_old")}
        cont[name]["score"] = run["family_means"]["continual_reacher_taskid_free"]
    return {
        "seeds": seeds, "quality": quality, "robotics": _test(diff.mean(axis=0)),
        "pillars": pillars, "tworoom_share_of_total_delta": float(diff[tr].sum() / diff.sum()),
        "exploratory_without_tworoom": _test(diff[~tr].mean(axis=0)),
        "reacher_continual": cont,
    }


def _holdout() -> dict:
    out = {}
    for name in ("v3_baseline_0", "r2_zero_fusion_v3_obs_zscore_act_balance"):
        data = _read(V3 / f"{name}_holdout_full.json")
        g = [s["reacher_tworoom_guard"] for s in data["seed_details"].values()]
        scores = {m: float(np.mean([v[m] for s in g for v in s["reacher_shifts"].values()]))
                  for m in ("k0", "k4")}
        scores["nominal"] = float(np.mean([s["reacher_nom"]["success_rate"] for s in g]))
        out[name] = {"seeds": data["seeds"], "reacher": scores}
        if name == "v3_baseline_0":
            visual = [s["visual_rgb_suite"]["vis_arm3d_pickplace_cnn"]["L16"]
                      for s in data["seed_details"].values()]
            out[name]["pickplace"] = {m: float(np.mean([v[m] for v in visual]))
                                      for m in ("grasped_rate", "lifted_rate", "success_rate")}
    return out


if __name__ == "__main__":
    summary = {"v2": _suites(), "p1": _p1(), "rsi": _rsi()}
    if V3.exists():
        summary["exploratory_v3_holdout"] = _holdout()
    print(json.dumps(summary, indent=2))

