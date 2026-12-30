"""Stage 2 Experiment (docs/MQR-JEPA.html Sec 09): Separate orthogonal propagation, INTACT, and SADL.

Three structured factorial studies on MuJoCo 3.3.7 Partially Observable TwoRoom:
- Part 2A (World-Model / Control / SADL): Compares ``JEPA + Pure CEM``, ``JEPA + Pure CEM + SADL``,
  ``INTACT Direct (demand-only)``, ``INTACT Direct + SADL``, ``INTACT Guarded + SADL``, and
  ``INTACT Goal-Only + SADL`` with BatchNorm projector (measuring real encoder collapse,
  effective rank, SADL F_exc/F_tr/shuffled-null, worst-seed stability, planning latency, and
  closed-loop MuJoCo reach rate across 8 seeds).
- Part 2B (Delay x Interference x Memory Architecture x SADL): Sweeps delays
  ``L in {8, 16, 32, 64, 128, 256}`` separately under **silent wait** vs **continuous distractor
  writes**, comparing ``no_memory``, ``fixed_buffer``, ``shift_register``, ``gru``,
  ``orthogonal_ring`` (Givens), and ``orthogonal_cayley`` (Cayley) with matched ``state_dim=16``,
  plus paired ``no_sadl`` vs ``with_sadl`` ablations.
- Part 2C (Displacement Mode & Action-Leakage Control): Compares ``obs_diff`` (z_{t+1}-z_t),
  ``raw_diff`` (h_{t+1}-h_t), ``compensated_diff`` (delta_t = h_{t+1}-Q_t h_t paired with h_t),
  and the explicit ``action_leakage`` diagnostic control (Section 07).
"""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from experiments.mqr_jepa_stage1_history import (
    _build_physical_transitions,
    evaluate_tworoom_model,
    train_tworoom_model,
)
from mqr.jepa.mujoco_tworoom import (
    MuJoCoTwoRoomEnv,
    TwoRoomConfig,
    episodes_to_tensors,
    generate_tworoom_quartet_dataset,
)
from mqr.jepa.sadl import effective_rank, shuffled_transmission_null
from mqr.jepa.world_model import MQRJEPAWorldModel, WorldModelConfig


@torch.no_grad()
def _eval_representation_and_modes(
    model: MQRJEPAWorldModel,
    eval_eps,
    tr_cfg: TwoRoomConfig,
    *,
    device: torch.device,
    inference_mode: str,
    seed: int,
) -> Dict[str, float]:
    """Evaluate control (Direct / Guarded / Pure CEM) + full SADL representation diagnostics."""
    model.eval()
    batch = episodes_to_tensors(eval_eps, device=device)
    roll = model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
    z_last = roll["z_last"]
    r_last = roll["r_last"]
    _, z_goal = model.encode(batch["goal_obs"])

    # Compute SADL geometry + shuffled null on pooled encoder H vs projector Z!
    h_pool = roll["h_enc"].reshape(-1, model.cfg.enc_dim)
    z_pool = roll["z_seq"].reshape(-1, model.cfg.latent_dim)
    # Sample 128 frames deterministically for fast, unbiased null comparison (N=128 >> d=32)
    gen_sub = torch.Generator(device=device).manual_seed(seed + 55)
    sub_idx = torch.randperm(len(h_pool), generator=gen_sub, device=device)[: min(128, len(h_pool))]
    null_diag = shuffled_transmission_null(h_pool[sub_idx], z_pool[sub_idx], n_shuffles=64, seed=seed)

    # Also measure multi-step prediction MSE (3-step open-loop rollout through P_phi)
    env = MuJoCoTwoRoomEnv(tr_cfg)
    open_roll = {d: env.rollout_expert(d, chosen_door=d) for d in (-1, 1)}
    ms_errors = []
    for i, ep in enumerate(eval_eps[:16]):
        ro = open_roll[ep.open_door]
        z_cur = z_last[i : i + 1]
        r_cur = r_last[i : i + 1]
        for h_step in range(min(3, len(ro["actions"]))):
            a_t = torch.from_numpy(ro["actions"][h_step]).to(device).unsqueeze(0)
            z_cur = model.predict_next(z_cur, r_cur, a_t)
            _, z_gt = model.encode(torch.from_numpy(ro["obs"][h_step + 1]).to(device).unsqueeze(0))
            ms_errors.append(float(F.mse_loss(z_cur, z_gt)))
    multistep_mse = float(np.mean(ms_errors))

    # Select inference mode
    if inference_mode == "direct":
        t0 = time.perf_counter()
        act = model.act_direct(z_last, r_last, z_goal, batch["prev_action"])
        lat_ms = (time.perf_counter() - t0) * 1000.0 / len(eval_eps)
    elif inference_mode == "guarded":
        act, total_ms = model.act_guarded(z_last, r_last, z_goal, batch["prev_action"], n_candidates=32, horizon=3, seed=seed)
        lat_ms = total_ms / len(eval_eps)
    elif inference_mode == "pure_cem":
        act, total_ms = model.act_pure_cem(z_last, r_last, z_goal, n_samples=128, n_elites=16, n_iters=4, horizon=3, seed=seed)
        lat_ms = total_ms / len(eval_eps)
    else:
        raise ValueError(inference_mode)

    pred_sign = torch.where(act[:, 1] >= 0.0, 1.0, -1.0)
    correct = (pred_sign == batch["open_door"])
    g4 = correct.reshape(-1, 4)

    # Real MuJoCo physics verification (use CPU copy for batch=1 closed-loop policy)
    act_np = act.cpu().numpy()
    model_cpu = copy.deepcopy(model).cpu().eval() if inference_mode == "direct" else None
    r_last_cpu = r_last.detach().cpu()
    z_goal_cpu = z_goal.detach().cpu()
    branch_reach = 0
    e2e_reach = 0
    for i, ep in enumerate(eval_eps):
        rb = env.rollout_policy(ep.open_door, lambda o, s, pa: act_np[i], first_action=act_np[i], commit_branch_after_first=True)
        branch_reach += int(rb["reached"])
        if inference_mode == "direct":
            r_i = r_last_cpu[i : i + 1]
            zg_i = z_goal_cpu[i : i + 1]

            def pol(obs_np, step_idx, prev_a_np):
                o_t = torch.from_numpy(obs_np).unsqueeze(0)
                pa_t = torch.from_numpy(prev_a_np).unsqueeze(0)
                _, z_c = model_cpu.encode(o_t)
                return model_cpu.act_direct(z_c, r_i, zg_i, pa_t)[0].numpy()

            re = env.rollout_policy(ep.open_door, pol, first_action=act_np[i])
            e2e_reach += int(re["reached"])
        else:
            e2e_reach += int(rb["reached"])

    return {
        "first_action_acc": float(correct.double().mean()),
        "paired_relevant": float((g4[:, :2] & g4[:, 2:]).double().mean()),
        "quartet": float(g4.all(1).double().mean()),
        "mujoco_branch_reach": branch_reach / float(len(eval_eps)),
        "mujoco_e2e_reach": e2e_reach / float(len(eval_eps)),
        "multistep_pred_mse": multistep_mse,
        "latency_ms": lat_ms,
        "exc_h": null_diag["exc_h"],
        "exc_z": null_diag["exc_z"],
        "tr": null_diag["tr"],
        "tr_shuffled_null": null_diag["shuffled_mean"],
        "tr_excess": null_diag["tr_excess"],
        "eff_rank_h": null_diag["eff_rank_h"],
        "eff_rank_z": null_diag["eff_rank_z"],
    }


def run_part_2a(seeds: Sequence[int], device: torch.device, steps: int = 350) -> Dict[str, Any]:
    """Part 2A: Compare JEPA+CEM, INTACT Direct/Guarded, Goal-Only, and SADL under BatchNorm projector."""
    print("\n--- Part 2A: World Model / INTACT / SADL (BatchNorm projector) ---", flush=True)
    tr_cfg = TwoRoomConfig(delay=16, distractor_mode="silent")
    configs = [
        ("jepa_cem_demand", dict(use_sadl=False, use_demand_reg=True, use_local_intent=False, w_goal_act=0.0, w_local_act=0.0, projector_norm="batch"), "pure_cem"),
        ("jepa_cem_sadl", dict(use_sadl=True, use_demand_reg=True, use_local_intent=False, w_goal_act=0.0, w_local_act=0.0, projector_norm="batch"), "pure_cem"),
        ("direct_noreg", dict(use_sadl=False, use_demand_reg=False, use_local_intent=True, projector_norm="batch"), "direct"),
        ("direct_demand", dict(use_sadl=False, use_demand_reg=True, use_local_intent=True, projector_norm="batch"), "direct"),
        ("direct_sadl", dict(use_sadl=True, use_demand_reg=True, use_local_intent=True, projector_norm="batch"), "direct"),
        ("guarded_sadl", dict(use_sadl=True, use_demand_reg=True, use_local_intent=True, projector_norm="batch"), "guarded"),
        ("goal_only_sadl", dict(use_sadl=True, use_demand_reg=True, use_local_intent=False, w_local_act=0.0, projector_norm="batch"), "direct"),
    ]
    per_seed: Dict[str, List[Dict[str, float]]] = {c[0]: [] for c in configs}
    for seed in seeds:
        train_eps = generate_tworoom_quartet_dataset(seed * 10 + 1, n_quartets=16, config=tr_cfg, task_id=0)
        eval_eps = generate_tworoom_quartet_dataset(seed * 10 + 2, n_quartets=16, config=tr_cfg, task_id=0)
        for name, kw, inf_mode in configs:
            w_cfg = WorldModelConfig(
                obs_dim=tr_cfg.obs_dim, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16,
                memory_kind="orthogonal_ring", memory_wiring="dual_wired",
                lambda_d=0.05, lambda_s=0.25, **kw,
            )
            # For pure JEPA+CEM, do NOT supervise INTACT nav loss so pure world-model planning is tested cleanly!
            torch.manual_seed(seed)
            np.random.seed(seed)
            if inf_mode == "pure_cem":
                model = MQRJEPAWorldModel(w_cfg).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
                env = MuJoCoTwoRoomEnv(tr_cfg)
                batch = episodes_to_tensors(train_eps, device=device)
                trans = _build_physical_transitions(train_eps, env)
                t_obs = torch.from_numpy(trans["obs"]).to(device)
                t_act = torch.from_numpy(trans["act"]).to(device)
                t_next = torch.from_numpy(trans["next_obs"]).to(device)
                t_ep = torch.from_numpy(trans["ep_idx"]).to(device)
                model.train()
                for _ in range(steps):
                    opt.zero_grad()
                    roll = model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
                    loss, _ = model.training_loss(
                        batch["obs_seq"], batch["goal_obs"], batch["prev_action"],
                        batch["first_action"], batch["next_obs"],
                        write_mask=batch["write_mask"],
                        extra_trans=(t_obs, t_act, t_next, roll["r_last"][t_ep]),
                        precomputed_roll=roll,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
            else:
                model, _ = train_tworoom_model(train_eps, w_cfg, tr_cfg, seed=seed, steps=steps, device=device)
            res = _eval_representation_and_modes(model, eval_eps, tr_cfg, device=device, inference_mode=inf_mode, seed=seed)
            per_seed[name].append(res)

    summary = {}
    for name, rows in per_seed.items():
        summary[name] = {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
                "min": float(np.min([r[k] for r in rows])),
            }
            for k in rows[0]
        }
        s = summary[name]
        print(
            f"  {name:16s} acc={s['first_action_acc']['mean']:.3f} (min={s['first_action_acc']['min']:.3f}) "
            f"mj={s['mujoco_branch_reach']['mean']:.3f} lat={s['latency_ms']['mean']:.2f}ms "
            f"excH={s['exc_h']['mean']:.3f} tr={s['tr']['mean']:.3f}(null={s['tr_shuffled_null']['mean']:.3f}) "
            f"rkH={s['eff_rank_h']['mean']:.1f}",
            flush=True,
        )
    return {"summary": summary, "per_seed": per_seed}


def _part_2b_cell_worker(task_args) -> tuple[str, int, dict]:
    mode, delay, seeds, steps = task_args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    mem_arms = [
        ("no_memory", "no_memory", False),
        ("fixed_buffer", "fixed_buffer", False),
        ("shift_register", "shift_register", False),
        ("gru", "gru", False),
        ("gru_sadl", "gru", True),
        ("ortho_ring", "orthogonal_ring", False),
        ("ortho_ring_sadl", "orthogonal_ring", True),
        ("ortho_cayley_sadl", "orthogonal_cayley", True),
    ]
    tr_cfg = TwoRoomConfig(delay=delay, distractor_mode=mode, distractor_scale=0.65)
    cell_rows: Dict[str, List[Dict[str, float]]] = {a[0]: [] for a in mem_arms}
    for seed in seeds:
        train_eps = generate_tworoom_quartet_dataset(seed * 1000 + delay * 10 + 1, n_quartets=16, config=tr_cfg, task_id=0)
        eval_eps = generate_tworoom_quartet_dataset(seed * 1000 + delay * 10 + 2, n_quartets=12, config=tr_cfg, task_id=0)
        for arm_name, mem_kind, use_sadl in mem_arms:
            w_cfg = WorldModelConfig(
                obs_dim=tr_cfg.obs_dim, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16,
                memory_kind=mem_kind,
                memory_wiring=("no_memory" if mem_kind == "no_memory" else "dual_wired"),
                use_sadl=use_sadl,
                use_demand_reg=True,
                projector_norm="layer",
                window_slots=4,
                shift_slots=8,
            )
            n_st = steps if delay <= 64 else int(steps * 1.25)
            model, _ = train_tworoom_model(train_eps, w_cfg, tr_cfg, seed=seed, steps=n_st, device=device)
            ev = evaluate_tworoom_model(model, eval_eps, tr_cfg, device=device, seed=seed)
            ev["params"] = float(sum(p.numel() for p in model.parameters()))
            ev["ortho_err"] = float(model.memory.orthogonality_error())
            cell_rows[arm_name].append(ev)

    summary = {
        arm: {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
            }
            for k in rows[0]
        }
        for arm, rows in cell_rows.items()
    }
    print(f"  [done 2B] mode={mode:10s} L={delay:3d} ortho_sadl={summary['ortho_ring_sadl']['first_action_acc']['mean']:.2f} gru={summary['gru']['first_action_acc']['mean']:.2f} shift={summary['shift_register']['first_action_acc']['mean']:.2f}", flush=True)
    return mode, delay, summary


def run_part_2b(seeds: Sequence[int], delays: Sequence[int], workers: int = 12, steps: int = 300) -> Dict[str, Any]:
    """Part 2B: Memory Architecture x Delay (8..256) x Interference (silent vs continuous) x SADL across CPU workers."""
    print(f"\n--- Part 2B: Delay x Interference x Memory Architecture Sweep ({workers} CPU workers) ---", flush=True)
    jobs = [(mode, delay, list(seeds), steps) for mode in ("silent", "continuous") for delay in delays]
    results: Dict[str, Dict[str, Dict[str, Any]]] = {"silent": {}, "continuous": {}}
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for mode, delay, summary in pool.map(_part_2b_cell_worker, jobs):
            results[mode][str(delay)] = summary

    for mode in ("silent", "continuous"):
        print(f"  [Regime: {mode}]", flush=True)
        for delay in delays:
            line = f"    L={delay:3d}: " + " | ".join(
                f"{a}={results[mode][str(delay)][a]['first_action_acc']['mean']:.2f}"
                for a in ("fixed_buffer", "shift_register", "gru", "ortho_ring_sadl", "ortho_cayley_sadl")
            )
            print(line, flush=True)
    return results


def _part_2c_seed_worker(task_args) -> Dict[str, Dict[str, float]]:
    seed, steps = task_args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    tr_cfg = TwoRoomConfig(delay=16, distractor_mode="continuous", distractor_scale=0.65)
    arms = [
        ("obs_diff", "obs_diff", False),
        ("raw_diff", "raw_diff", False),
        ("compensated_diff", "compensated_diff", False),
        ("leaked_action_ctrl", "compensated_diff", True),
    ]
    train_eps = generate_tworoom_quartet_dataset(seed * 20 + 1, n_quartets=16, config=tr_cfg, task_id=0)
    eval_eps = generate_tworoom_quartet_dataset(seed * 20 + 2, n_quartets=16, config=tr_cfg, task_id=0)
    out_seed: Dict[str, Dict[str, float]] = {}
    for name, disp_mode, leak in arms:
        w_cfg = WorldModelConfig(
            obs_dim=tr_cfg.obs_dim, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16,
            memory_kind="orthogonal_ring", memory_wiring="dual_wired",
            displacement_mode=disp_mode, use_sadl=True, projector_norm="layer",
            action_leakage_ablation=leak,
        )
        model, tr_m = train_tworoom_model(train_eps, w_cfg, tr_cfg, seed=seed, steps=steps, device=device)
        ev = evaluate_tworoom_model(model, eval_eps, tr_cfg, device=device, seed=seed)
        ev["train_local_act_loss"] = tr_m["loss_act_local"]
        ev["train_goal_act_loss"] = tr_m["loss_act_goal"]
        out_seed[name] = ev
    return out_seed


def run_part_2c(seeds: Sequence[int], workers: int = 6, steps: int = 350) -> Dict[str, Any]:
    """Part 2C: Displacement mode (obs_diff vs raw_diff vs compensated_diff) & action-leakage ablation."""
    print(f"\n--- Part 2C: Displacement Modes & Action-Leakage Control ({workers} CPU workers) ---", flush=True)
    arms = ("obs_diff", "raw_diff", "compensated_diff", "leaked_action_ctrl")
    per_seed: Dict[str, List[Dict[str, float]]] = {a: [] for a in arms}
    with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as pool:
        for sd in pool.map(_part_2c_seed_worker, [(s, steps) for s in seeds]):
            for a in arms:
                per_seed[a].append(sd[a])

    summary = {
        name: {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
            }
            for k in rows[0]
        }
        for name, rows in per_seed.items()
    }
    for name, s in summary.items():
        print(
            f"  {name:20s} acc={s['first_action_acc']['mean']:.3f} "
            f"mj_branch={s['mujoco_branch_reach']['mean']:.3f} "
            f"pred_mse={s['pred_mse']['mean']:.4f} "
            f"local_loss={s['train_local_act_loss']['mean']:.4f}",
            flush=True,
        )
    return {"summary": summary, "per_seed": per_seed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds-2b", type=int, default=4)
    parser.add_argument("--seeds-2c", type=int, default=6)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--delays", type=str, default="8,16,32,64,128,256")
    parser.add_argument("--output", type=str, default="analysis/results/mqr_jepa/stage2_ablation.json")
    args = parser.parse_args()

    delays = [int(x) for x in args.delays.split(",")]
    seeds_2b = [4301 + 2 * i for i in range(args.seeds_2b)]
    seeds_2c = [4401 + 2 * i for i in range(args.seeds_2c)]

    t0 = time.perf_counter()
    p2b = run_part_2b(seeds_2b, delays=delays, workers=args.workers)
    p2c = run_part_2c(seeds_2c, workers=min(args.workers, len(seeds_2c)))

    payload = {
        "stage": "stage2_delay_interference_and_displacement",
        "device": "cpu_parallel",
        "delays": delays,
        "elapsed_seconds": time.perf_counter() - t0,
        "part_2b_delay_interference_memory": p2b,
        "part_2c_displacement_and_leakage": p2c,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nStage 2B+2C completed in {payload['elapsed_seconds']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
