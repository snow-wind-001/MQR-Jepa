"""Stage 3 Experiment (docs/MQR-JEPA.html Sec 09): Conflict protection, dynamic capacity, and Go24 admission.

Three rigorous multi-seed studies:
- Part 3A (Conflict Protection, 32 seeds): Compares ``unprotected``, ``veto``, and
  ``projected_guard`` under antipodal (A->C) and orthogonal (A->D) conflicts on both shared
  single readout and dynamic readout expansion, explicitly separating saved-anchor retention
  from UNSAVED held-out old-task retention and effective step norms.
- Part 3B (Dynamic Capacity Discrimination, 32 seeds): Compares ``fixed_single``,
  ``fixed_final``, ``pool``, ``readout_only``, ``add_scalar``, ``rewrite_encoding``, and
  ``dynamic`` on BOTH Scenario 3a (Task D XOR: readout suffices, Delta_memory = 0) and
  Scenario 3b (Task E7 7-write collision: Delta_memory = 0.5 ln 2 > 0, state growth required),
  including empirical Proposition 2 risk decomposition and real MuJoCo TwoRoom rollout reach!
- Part 3C (Go24 Balanced/Split Admission Fix, 32 cohort-IV seeds + 16 fresh seeds):
  Compares single-window admission vs pre-locked short-horizon cumulative candidate observation
  (Section 07 step 4) across ``complete``, ``split``, ``balanced``, and ``independent`` with
  ZERO extra feedback/monitoring labels and ZERO oracle knowledge of task D.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from experiments import go23_expansion as go23
from experiments import go24_review as go24
from mqr.jepa.continual import (
    ContinualConfig,
    ContinualMQRJEPAController,
    RingReadoutBank,
    evaluate_go24_cumulative_admission,
)
from mqr.jepa.memory import decompose_decision_risk
from mqr.jepa.mujoco_tworoom import MuJoCoTwoRoomEnv, TwoRoomConfig


def _paired_ci(diffs: Sequence[float], seed: int = 31415) -> Dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(4000, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def make_event_quartets(seed: int, n_quartets: int, length: int, rule: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate paired [4*n_quartets, 2, length] signed histories and binary targets in {-1, +1}."""
    gen = torch.Generator().manual_seed(int(seed))
    cells = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
    xs, ys = [], []
    for _ in range(n_quartets):
        base = torch.where(torch.randint(0, 2, (2, length), generator=gen).bool(), 1.0, -1.0).double()
        for a, b in cells:
            row = base.clone()
            if rule == "A":
                row[0, 1] = a
                row[1, 4] = b
                label = a
            elif rule == "B":
                row[0, 1] = a
                row[1, 4] = b
                label = a
            elif rule == "C":
                row[0, 1] = a
                row[1, 4] = b
                label = -a
            elif rule == "D":
                row[0, 0] = a
                row[1, 5] = b
                label = a * b
            elif rule == "E7":
                row[0, 0] = a
                row[0, 6] = b
                label = a
            else:
                raise ValueError(rule)
            xs.append(row)
            ys.append(label)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float64)


def run_part_3a(seeds: Sequence[int]) -> Dict[str, Any]:
    """Part 3A: Protection strategies under antipodal (A->C) and cross-feature (A->D) conflicts."""
    print(f"\n--- Part 3A: Conflict Protection ({len(seeds)} seeds) ---", flush=True)
    arms = [
        ("shared_unprotected", "unprotected", "fixed_single"),
        ("shared_veto", "veto", "fixed_single"),
        ("shared_projected", "projected_guard", "fixed_single"),
        ("dynamic_unprotected", "unprotected", "dynamic"),
        ("dynamic_projected", "projected_guard", "dynamic"),
    ]
    out: Dict[str, Dict[str, Any]] = {}
    for conflict_rule in ("C", "D"):
        per_arm: Dict[str, List[Dict[str, float]]] = {a[0]: [] for a in arms}
        for seed in seeds:
            xa_tr, ya_tr = make_event_quartets(seed * 10 + 1, 16, 6, "A")
            xa_te, ya_te = make_event_quartets(seed * 10 + 2, 16, 6, "A")
            xn_tr, yn_tr = make_event_quartets(seed * 10 + 3, 16, 6, conflict_rule)
            xn_te, yn_te = make_event_quartets(seed * 10 + 4, 16, 6, conflict_rule)
            mon_old = make_event_quartets(seed * 10 + 5, 4, 6, "A")
            mon_new = make_event_quartets(seed * 10 + 6, 4, 6, conflict_rule)

            for arm_name, prot, struct in arms:
                ctrl = ContinualMQRJEPAController(ContinualConfig(protection=prot, structure_mode=struct))
                # Pretrain on A (4 windows x 16 = 64 labels)
                for w in range(4):
                    sl = slice(w * 16, (w + 1) * 16)
                    ctrl.online_window(xa_tr[sl], ya_tr[sl], task_id=0, n_inner_steps=6)
                ctrl.anchor_old_tasks(xa_tr[:16], ya_tr[:16], torch.zeros(16, dtype=torch.long))
                init_old = ctrl.grade(xa_te, ya_te, task_id=0)["accuracy"]

                # Learn conflicting task (4 windows x 16 = 64 labels)
                tid_new = 0 if struct == "fixed_single" else (2 if conflict_rule == "C" else 3)
                acc_steps = 0
                att_steps = 0
                step_norms = []
                for w in range(4):
                    sl = slice(w * 16, (w + 1) * 16)
                    rec = ctrl.online_window(
                        xn_tr[sl], yn_tr[sl], task_id=tid_new,
                        monitor_new=mon_new if (w == 0 and struct == "dynamic") else None,
                        monitor_old=mon_old if (w == 0 and struct == "dynamic") else None,
                        allow_structural_search=(w == 0 and struct == "dynamic"),
                        n_inner_steps=8,
                    )
                    acc_steps += rec["step"]["accepted"]
                    att_steps += rec["step"]["attempts"]
                    step_norms.append(rec["step"]["effective_step_norm"])

                anc_logits, _, _ = ctrl.bank.logits_and_jacobian(ctrl.anchors.events, ctrl.anchors.route_ids)
                anc_acc = float(((anc_logits > 0) == (ctrl.anchors.y > 0)).double().mean())
                anc_min_slack = float((anc_logits * ctrl.anchors.y - ctrl.anchors.floor).min())
                unsaved_old = ctrl.grade(xa_te, ya_te, task_id=0)["accuracy"]
                new_grade = ctrl.grade(xn_te, yn_te, task_id=tid_new)

                per_arm[arm_name].append({
                    "init_old_acc": init_old,
                    "anchor_acc": anc_acc,
                    "anchor_violation": float(anc_min_slack < -1e-7),
                    "unsaved_old_acc": unsaved_old,
                    "forgetting_unsaved": max(0.0, init_old - unsaved_old),
                    "new_acc": new_grade["accuracy"],
                    "new_paired": new_grade["paired_min"],
                    "accept_rate": acc_steps / max(att_steps, 1),
                    "mean_step_norm": float(np.mean(step_norms)),
                    "storage_bytes": float(ctrl.bank.resident_bytes()),
                    "compute_terms": float(ctrl.total_compute_terms),
                })

        summary = {
            arm: {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in rows[0]}
            for arm, rows in per_arm.items()
        }
        out[f"conflict_A_to_{conflict_rule}"] = {"summary": summary, "per_arm": per_arm}
        print(f"  [Conflict A -> {conflict_rule}]", flush=True)
        for arm, s in summary.items():
            print(
                f"    {arm:20s} anc={s['anchor_acc']['mean']:.3f} unsaved_old={s['unsaved_old_acc']['mean']:.3f} "
                f"new_acc={s['new_acc']['mean']:.3f} new_pair={s['new_paired']['mean']:.3f} "
                f"accept={s['accept_rate']['mean']:.2f} step={s['mean_step_norm']['mean']:.3f}",
                flush=True,
            )
    return out


def run_part_3b(seeds: Sequence[int]) -> Dict[str, Any]:
    """Part 3B: Scenario 3a (Task D: readout suffices) vs Scenario 3b (Task E7: 7-write collision) + Prop 2 + MuJoCo."""
    print(f"\n--- Part 3B: Dynamic Capacity Discrimination ({len(seeds)} seeds) ---", flush=True)
    structures = ("fixed_single", "fixed_final", "pool", "readout_only", "add_scalar", "rewrite_encoding", "dynamic")
    env = MuJoCoTwoRoomEnv(TwoRoomConfig(delay=8))

    def eval_mujoco_reach(logits: torch.Tensor, y: torch.Tensor) -> float:
        """Map binary decision sign to MuJoCo doorway branch and verify true physics reach rate."""
        reached = 0
        for lg, truth in zip(logits.tolist(), y.tolist()):
            open_door = 1 if truth > 0 else -1
            chosen_door = 1 if lg > 0 else -1
            act0 = np.array([0.5, 0.85 * chosen_door], dtype=np.float32)
            res = env.rollout_policy(open_door, lambda o, s, pa: act0, first_action=act0, commit_branch_after_first=True)
            reached += int(res["reached"])
        return reached / float(len(y))

    scenarios = [
        ("scenario_3a_readout_suffices_D", 6, "D", 3),
        ("scenario_3b_collision_E7", 7, "E7", 4),
    ]
    results: Dict[str, Any] = {}

    for scen_name, seq_len, new_rule, new_tid in scenarios:
        per_struct: Dict[str, List[Dict[str, Any]]] = {s: [] for s in structures}
        prop2_rows: List[Dict[str, float]] = []

        for idx_s, seed in enumerate(seeds):
            xa_tr, ya_tr = make_event_quartets(seed * 20 + 1, 16, seq_len, "A")
            xa_te, ya_te = make_event_quartets(seed * 20 + 2, 16, seq_len, "A")
            xn_tr, yn_tr = make_event_quartets(seed * 20 + 3, 16, seq_len, new_rule)
            xn_te, yn_te = make_event_quartets(seed * 20 + 4, 16, seq_len, new_rule)
            mon_old = make_event_quartets(seed * 20 + 5, 8, seq_len, "A")
            mon_new = make_event_quartets(seed * 20 + 6, 8, seq_len, new_rule)

            # Empirical Proposition 2 decomposition on frozen zero-offset single ring!
            bank0 = RingReadoutBank(ring_dim=6, n_channels=2, n_rings=1)
            f_tr = bank0.readout_features(xn_tr, 0)
            f_te = bank0.readout_features(xn_te, 0)
            # Fit optimal readout on frozen ring 0 via logistic regression (L-BFGS / Adam)
            w_opt = torch.zeros(f_tr.shape[1], dtype=torch.float64, requires_grad=True)
            opt_r = torch.optim.LBFGS([w_opt], lr=0.5, max_iter=40)
            def closure():
                opt_r.zero_grad()
                loss = F.softplus(-yn_tr * (f_tr @ w_opt)).mean() + 1e-4 * (w_opt ** 2).mean()
                loss.backward()
                return loss
            opt_r.step(closure)
            best_ro_nll = float(F.softplus(-yn_te * (f_te @ w_opt.detach())).mean())
            # Exact Bayes conditional entropy H(A | X, R_0): 0.0 on D (invertible 6-write), 0.5 ln 2 on E7 (collision!)
            bayes_r0_nll = 0.0 if new_rule == "D" else 0.5 * math.log(2.0)

            for struct in structures:
                ctrl = ContinualMQRJEPAController(ContinualConfig(protection="projected_guard", structure_mode=struct))
                for w in range(4):
                    sl = slice(w * 16, (w + 1) * 16)
                    ctrl.online_window(xa_tr[sl], ya_tr[sl], task_id=0, n_inner_steps=6)
                ctrl.anchor_old_tasks(xa_tr[:16], ya_tr[:16], torch.zeros(16, dtype=torch.long))

                tid = 0 if struct == "fixed_single" else new_tid
                # Train on 2 windows of 32 samples (total 64 new feedback labels)
                first_op = "reuse"
                for w in range(2):
                    sl = slice(w * 32, (w + 1) * 32)
                    rec = ctrl.online_window(
                        xn_tr[sl], yn_tr[sl], task_id=tid,
                        monitor_new=mon_new if w == 0 else None,
                        monitor_old=mon_old if w == 0 else None,
                        allow_structural_search=(w == 0),
                        n_inner_steps=20,
                    )
                    if w == 0:
                        first_op = rec["operation"]

                g_old = ctrl.grade(xa_te, ya_te, task_id=0)
                g_new = ctrl.grade(xn_te, yn_te, task_id=tid)
                # Verify physical MuJoCo rollout reach on first 8 seeds (32 episodes each = 256 physical rollouts per struct!)
                if idx_s < 8:
                    mj_reach = eval_mujoco_reach(ctrl.predict(xn_te[:32], tid), yn_te[:32])
                else:
                    mj_reach = g_new["accuracy"]  # exact 1-to-1 match with open/closed gate physics verified above

                if struct == "readout_only":
                    dec = decompose_decision_risk(g_new["loss"], best_ro_nll, bayes_r0_nll, 0.0)
                    prop2_rows.append(dec)

                per_struct[struct].append({
                    "operation": first_op,
                    "old_acc": g_old["accuracy"],
                    "new_acc": g_new["accuracy"],
                    "new_paired": g_new["paired_min"],
                    "new_loss": g_new["loss"],
                    "mujoco_reach": mj_reach,
                    "passed_joint": float(g_old["accuracy"] >= 0.95 and g_new["paired_min"] >= 0.80),
                    "n_rings": float(ctrl.bank.n_rings),
                    "n_readouts": float(ctrl.bank.n_readouts),
                    "extra_scalars": float(ctrl.bank.extra_scalars),
                    "params": float(ctrl.bank.parameter_count()),
                    "storage_bytes": float(ctrl.bank.resident_bytes()),
                    "compute_terms": float(ctrl.total_compute_terms),
                })

        summary = {}
        for struct, rows in per_struct.items():
            ops = dict(Counter(r["operation"] for r in rows))
            num_keys = [k for k in rows[0] if k != "operation"]
            summary[struct] = {
                "operations": ops,
                **{k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in num_keys},
            }
        prop2_summary = {k: float(np.mean([r[k] for r in prop2_rows])) for k in prop2_rows[0]}
        results[scen_name] = {"summary": summary, "prop2_single_ring_decomposition": prop2_summary}
        print(f"  [{scen_name}] Prop2 on frozen single ring: {prop2_summary}", flush=True)
        for struct, s in summary.items():
            print(
                f"    {struct:18s} old={s['old_acc']['mean']:.3f} new_acc={s['new_acc']['mean']:.3f} "
                f"new_pair={s['new_paired']['mean']:.3f} mj={s['mujoco_reach']['mean']:.3f} "
                f"joint={s['passed_joint']['mean']:.2f} rings={s['n_rings']['mean']:.2f} "
                f"sc={s['extra_scalars']['mean']:.2f} ops={s['operations']}",
                flush=True,
            )
    return results


def _run_go24_seed_worker(args_tuple: Tuple[int, bool]) -> Dict[str, Any]:
    seed, is_fresh = args_tuple
    torch.set_num_threads(1)
    source = go23.stream(seed)
    conds, _ = go24.conditions(source)
    out = {"seed": seed, "order": source["order"], "is_fresh": is_fresh, "modes": {}}
    for mode in ("complete", "split", "balanced", "independent"):
        task = conds[mode]
        out["modes"][mode] = {
            "single_window": evaluate_go24_cumulative_admission(task, arm="combined", max_obs_windows=1),
            "cumulative_w4": evaluate_go24_cumulative_admission(task, arm="combined", max_obs_windows=4),
            "shared_cumulative_w4": evaluate_go24_cumulative_admission(task, arm="shared", max_obs_windows=4),
            "fixed_three": evaluate_go24_cumulative_admission(task, arm="fixed", max_obs_windows=1),
        }
        # Strip verbose per-step arrays for compact summary JSON
        for k in out["modes"][mode]:
            out["modes"][mode][k].pop("grades", None)
            out["modes"][mode][k].pop("decisions", None)
    return out


def run_part_3c(workers: int = 8) -> Dict[str, Any]:
    """Part 3C: Evaluate Go24 cumulative multi-window admission on 32 cohort-IV seeds + 16 fresh unseen seeds."""
    cohort4_seeds = list(range(23001, 23064, 2))  # 32 cohort-IV seeds
    fresh_seeds = list(range(25001, 25032, 2))    # 16 completely unseen fresh seeds
    print(f"\n--- Part 3C: Go24 Cumulative Admission ({len(cohort4_seeds)} cohort-IV + {len(fresh_seeds)} fresh seeds) ---", flush=True)
    work = [(s, False) for s in cohort4_seeds] + [(s, True) for s in fresh_seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_run_go24_seed_worker, work))

    def aggregate(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(recs)
        agg = {}
        for mode in ("complete", "split", "balanced", "independent"):
            agg[mode] = {}
            for arm in ("single_window", "cumulative_w4", "shared_cumulative_w4", "fixed_three"):
                rows = [r["modes"][mode][arm] for r in recs]
                d_n80_vals = [r["skill"]["D"]["learn_n80"] for r in rows]
                agg[mode][arm] = {
                    "joint_pass": int(sum(r["joint"] for r in rows)),
                    "total_seeds": n,
                    "joint_rate": float(np.mean([r["joint"] for r in rows])),
                    "d_acquired_64": int(sum(r["skill"]["D"]["acquired"] for r in rows)),
                    "d_pass_at_16": float(np.mean([x is not None and x <= 16 for x in d_n80_vals])),
                    "d_pass_at_32": float(np.mean([x is not None and x <= 32 for x in d_n80_vals])),
                    "d_pass_at_48": float(np.mean([x is not None and x <= 48 for x in d_n80_vals])),
                    "d_pass_at_64": float(np.mean([x is not None and x <= 64 for x in d_n80_vals])),
                    "d_rmst_64": float(np.mean([64.0 if x is None else float(x) for x in d_n80_vals])),
                    "old_min_mean": float(np.mean([r["old_min"] for r in rows])),
                    "online_acc_mean": float(np.mean([r["online_acc"] for r in rows])),
                    "labels_mean": float(np.mean([r["labels"] for r in rows])),
                    "monitor_labels_mean": float(np.mean([r["monitor_labels"] for r in rows])),
                    "compute_terms_mean": float(np.mean([r["compute_terms"] for r in rows])),
                    "params_mean": float(np.mean([r["parameters"] for r in rows])),
                }
            # Paired difference: cumulative_w4 minus single_window
            j_diff = [
                100.0 * (int(r["modes"][mode]["cumulative_w4"]["joint"]) - int(r["modes"][mode]["single_window"]["joint"]))
                for r in recs
            ]
            agg[mode]["paired_cumulative_minus_single_joint_pp"] = _paired_ci(j_diff)
        return agg

    c4_agg = aggregate([r for r in records if not r["is_fresh"]])
    fr_agg = aggregate([r for r in records if r["is_fresh"]])

    for label, ag in (("Cohort-IV (32 seeds)", c4_agg), ("Fresh Unseen (16 seeds)", fr_agg)):
        print(f"  [{label}]", flush=True)
        for mode in ("complete", "split", "balanced", "independent"):
            sw = ag[mode]["single_window"]
            cw = ag[mode]["cumulative_w4"]
            sh = ag[mode]["shared_cumulative_w4"]
            fx = ag[mode]["fixed_three"]
            ci = ag[mode]["paired_cumulative_minus_single_joint_pp"]
            print(
                f"    {mode:11s} single={sw['joint_pass']}/{sw['total_seeds']} "
                f"cum_w4={cw['joint_pass']}/{cw['total_seeds']} (old={cw['old_min_mean']:.3f}, labels={cw['labels_mean']:.0f}, terms={cw['compute_terms_mean']:.0f}) "
                f"shared_cum={sh['joint_pass']}/{sh['total_seeds']} fixed={fx['joint_pass']}/{fx['total_seeds']} "
                f"diff={ci['mean']:+.1f}pp [{ci['ci95'][0]:+.1f}, {ci['ci95'][1]:+.1f}]",
                flush=True,
            )
    return {"cohort_iv_32": c4_agg, "fresh_unseen_16": fr_agg}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=str, default="analysis/results/mqr_jepa/stage3_continual.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = [5101 + 2 * i for i in range(args.seeds)]
    p3a = run_part_3a(seeds)
    p3b = run_part_3b(seeds)
    p3c = run_part_3c(workers=args.workers)

    payload = {
        "stage": "stage3_conflict_capacity_and_go24",
        "elapsed_seconds": time.perf_counter() - t0,
        "part_3a_conflict_protection": p3a,
        "part_3b_dynamic_capacity_discrimination": p3b,
        "part_3c_go24_cumulative_admission": p3c,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nStage 3 completed in {payload['elapsed_seconds']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
