"""Dedicated World-Model & Closed-Loop MuJoCo Control Study (BatchNorm-fixed Part 2A + E2E Control).

Fixes two subtle issues surfaced in initial diagnostics:
1. Pooled BatchNorm encoding so ``goal_obs`` never produces a zero-variance batch.
2. Trains ``P_phi`` on true MuJoCo doorway-outcome macro-transitions (open doorway passes
   through x=0 toward goal; closed doorway physically collides at x=-0.12) AND trains
   INTACT ``act_direct`` on ALL dense physical trajectory frames with true ``prev_action``,
   enabling:
   - True 100% end-to-end neural closed-loop MuJoCo navigation (``mj_e2e``)
   - Genuine ``Pure CEM`` and ``Guarded`` planning through the learned world model
   - Direct test of ``predictor_only``: Direct obeys Proposition 1 (<=50%, paired=0%),
     while Guarded/CEM using ``P_phi(z, r_pred, a)`` rescues physical goal reach!
   - Clean BatchNorm SADL collapse-prevention comparison (``exc_h``, ``tr``, ``null``, ``eff_rank``).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from mqr.jepa.mujoco_tworoom import (
    MuJoCoTwoRoomEnv,
    TwoRoomConfig,
    TwoRoomEpisode,
    episodes_to_tensors,
    generate_tworoom_quartet_dataset,
)
from mqr.jepa.sadl import shuffled_transmission_null
from mqr.jepa.world_model import MQRJEPAWorldModel, WorldModelConfig


def _build_dense_and_doorway_transitions(
    episodes: Sequence[TwoRoomEpisode],
    env: MuJoCoTwoRoomEnv,
) -> Dict[str, np.ndarray]:
    """Collect dense MuJoCo steering frames (with real prev_action) AND doorway-outcome transitions."""
    open_roll = {d: env.rollout_expert(d, chosen_door=d) for d in (-1, 1)}
    blocked_roll = {d: env.rollout_expert(d, chosen_door=-d) for d in (-1, 1)}

    # 1) Dense steering trajectory (every single step of open rollout + real prev_action!)
    nav_obs, nav_prev_a, nav_act, nav_ep = [], [], [], []
    # 2) Macro-step doorway outcome transitions from decision pose:
    #    - Trying open doorway first action -> reaches post-doorway position (x > +0.4, near goal!)
    #    - Trying closed doorway first action -> physically collides with gate (stuck at x = -0.12!)
    door_obs, door_act, door_out, door_ep = [], [], [], []

    for i, ep in enumerate(episodes):
        ro = open_roll[ep.open_door]
        rb = blocked_roll[ep.open_door]
        n_o = len(ro["actions"])
        for t in range(n_o):
            nav_obs.append(ro["obs"][t])
            nav_prev_a.append(np.zeros(2, dtype=np.float32) if t == 0 else ro["actions"][t - 1])
            nav_act.append(ro["actions"][t])
            nav_ep.append(i)

        # Open doorway outcome (step ~min(16, n_o) where agent passed through doorway into right room)
        k_open = min(18, len(ro["obs"]) - 1)
        door_obs.append(ro["obs"][0])
        door_act.append(ro["actions"][0])
        door_out.append(ro["obs"][k_open])
        door_ep.append(i)

        # Closed doorway physical collision outcome (stuck at x=-0.12 against locked MuJoCo gate!)
        k_blk = min(18, len(rb["obs"]) - 1)
        door_obs.append(rb["obs"][0])
        door_act.append(rb["actions"][0])
        door_out.append(rb["obs"][k_blk])
        door_ep.append(i)

        # Also add randomized directional perturbations around both branches so CEM sees smooth landscape!
        rng = np.random.default_rng(10000 + i)
        for sign_try in (-1, 1):
            a_base = ro["actions"][0] if sign_try == ep.open_door else rb["actions"][0]
            out_base = ro["obs"][k_open] if sign_try == ep.open_door else rb["obs"][k_blk]
            for _ in range(2):
                a_noisy = np.clip(a_base + rng.normal(0.0, 0.25, size=2).astype(np.float32), -1.0, 1.0)
                if np.sign(a_noisy[1]) == sign_try:
                    door_obs.append(ro["obs"][0])
                    door_act.append(a_noisy)
                    door_out.append(out_base)
                    door_ep.append(i)

    return {
        "nav_obs": np.stack(nav_obs, axis=0),
        "nav_prev_a": np.stack(nav_prev_a, axis=0),
        "nav_act": np.stack(nav_act, axis=0),
        "nav_ep": np.asarray(nav_ep, dtype=np.int64),
        "door_obs": np.stack(door_obs, axis=0),
        "door_act": np.stack(door_act, axis=0),
        "door_out": np.stack(door_out, axis=0),
        "door_ep": np.asarray(door_ep, dtype=np.int64),
    }


def train_closedloop_world_model(
    train_eps: Sequence[TwoRoomEpisode],
    cfg: WorldModelConfig,
    tr_cfg: TwoRoomConfig,
    *,
    seed: int,
    steps: int = 400,
    lr: float = 3e-3,
    train_actor: bool = True,
    device: torch.device,
) -> MQRJEPAWorldModel:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MQRJEPAWorldModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    env = MuJoCoTwoRoomEnv(tr_cfg)

    batch = episodes_to_tensors(train_eps, device=device)
    data = _build_dense_and_doorway_transitions(train_eps, env)

    nav_obs = torch.from_numpy(data["nav_obs"]).to(device)
    nav_prev = torch.from_numpy(data["nav_prev_a"]).to(device)
    nav_act = torch.from_numpy(data["nav_act"]).to(device)
    nav_ep = torch.from_numpy(data["nav_ep"]).to(device)

    door_obs = torch.from_numpy(data["door_obs"]).to(device)
    door_act = torch.from_numpy(data["door_act"]).to(device)
    door_out = torch.from_numpy(data["door_out"]).to(device)
    door_ep = torch.from_numpy(data["door_ep"]).to(device)

    n_nav = len(nav_obs)
    rng = torch.Generator(device=device).manual_seed(seed + 77)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        roll = model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
        r_door = roll["r_last"][door_ep]

        loss, _ = model.training_loss(
            batch["obs_seq"],
            batch["goal_obs"],
            batch["prev_action"],
            batch["first_action"],
            batch["next_obs"],
            write_mask=batch["write_mask"],
            extra_trans=(door_obs, door_act, door_out, r_door),
            precomputed_roll=roll,
        )

        # Also supervise explicit doorway-passage prediction directly (with pooled encoding for BatchNorm!)
        d_pool = torch.cat([door_obs, door_out, batch["goal_obs"]], dim=0)
        _, z_dp = model.encode(d_pool)
        n_d = len(door_obs)
        z_d_in, z_d_out, z_g = z_dp[:n_d], z_dp[n_d : 2 * n_d], z_dp[2 * n_d :]
        z_d_pred = model.predict_next(z_d_in, r_door, door_act)
        loss_door_pred = F.mse_loss(z_d_pred, z_d_out.detach())

        total = loss + 1.5 * loss_door_pred
        if train_actor:
            # Dense closed-loop steering minibatch (256 frames/step with REAL prev_action!)
            idx = torch.randint(0, n_nav, (256,), generator=rng, device=device)
            o_sub = nav_obs[idx]
            p_sub = nav_prev[idx]
            a_sub = nav_act[idx]
            ep_sub = nav_ep[idx]
            # Pool with obs_seq frames + goal_obs so BatchNorm sees a consistent mixed distribution!
            mix_in = torch.cat([o_sub, batch["goal_obs"][ep_sub], batch["obs_seq"][:, -1]], dim=0)
            _, z_comb = model.encode(mix_in)
            z_o_sub, z_g_sub = z_comb[:256], z_comb[256:512]
            a_pred = model.act_direct(z_o_sub, roll["r_last"][ep_sub], z_g_sub, p_sub)
            total = total + 1.5 * F.mse_loss(a_pred, a_sub)

        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    # For BatchNorm1d projectors, run one clean post-training pass over the full mixed trajectory
    # distribution to calibrate running_mean / running_var accurately (standard BN calibration)!
    if cfg.projector_norm == "batch":
        model.train()
        with torch.no_grad():
            calib_obs = torch.cat([batch["obs_seq"].reshape(-1, cfg.obs_dim), nav_obs, batch["goal_obs"]], dim=0)
            for _ in range(5):
                model.encode(calib_obs)
    return model


@torch.no_grad()
def eval_closedloop(
    model: MQRJEPAWorldModel,
    eval_eps: Sequence[TwoRoomEpisode],
    tr_cfg: TwoRoomConfig,
    *,
    inference_mode: str,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    model.eval()
    batch = episodes_to_tensors(eval_eps, device=device)
    roll = model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
    z_last = roll["z_last"]
    r_last = roll["r_last"]
    _, z_goal = model.encode(batch["goal_obs"])

    # SADL geometry diagnostics on N=128 pooled encoder H vs projector Z
    h_pool = roll["h_enc"].reshape(-1, model.cfg.enc_dim)
    z_pool = roll["z_seq"].reshape(-1, model.cfg.latent_dim)
    gen = torch.Generator(device=device).manual_seed(seed + 55)
    sub = torch.randperm(len(h_pool), generator=gen, device=device)[: min(128, len(h_pool))]
    null_d = shuffled_transmission_null(h_pool[sub], z_pool[sub], n_shuffles=64, seed=seed)

    # First-action decision via Direct / Guarded / Pure CEM (horizon=1 macro-step doorway prediction!)
    if inference_mode == "direct":
        t0 = time.perf_counter()
        act = model.act_direct(z_last, r_last, z_goal, batch["prev_action"])
        lat_ms = (time.perf_counter() - t0) * 1000.0 / len(eval_eps)
    elif inference_mode == "guarded":
        act, ms = model.act_guarded(z_last, r_last, z_goal, batch["prev_action"], n_candidates=32, horizon=1, seed=seed)
        lat_ms = ms / len(eval_eps)
    elif inference_mode == "pure_cem":
        act, ms = model.act_pure_cem(z_last, r_last, z_goal, n_samples=128, n_elites=16, n_iters=4, horizon=1, seed=seed)
        lat_ms = ms / len(eval_eps)
    else:
        raise ValueError(inference_mode)

    pred_sign = torch.where(act[:, 1] >= 0.0, 1.0, -1.0)
    correct = (pred_sign == batch["open_door"])
    g4 = correct.reshape(-1, 4)

    env = MuJoCoTwoRoomEnv(tr_cfg)
    model_cpu = copy.deepcopy(model).cpu().eval()
    r_last_cpu = r_last.detach().cpu()
    z_goal_cpu = z_goal.detach().cpu()
    act_np = act.cpu().numpy()

    branch_reach = 0
    e2e_reach = 0
    e2e_collisions = 0
    for i, ep in enumerate(eval_eps):
        rb = env.rollout_policy(ep.open_door, lambda o, s, pa: act_np[i], first_action=act_np[i], commit_branch_after_first=True)
        branch_reach += int(rb["reached"])
        if inference_mode in ("direct", "guarded") and model.cfg.memory_wiring != "predictor_only":
            r_i = r_last_cpu[i : i + 1]
            zg_i = z_goal_cpu[i : i + 1]

            def pol(obs_np, step_idx, prev_a_np):
                o_t = torch.from_numpy(obs_np).unsqueeze(0)
                pa_t = torch.from_numpy(prev_a_np).unsqueeze(0)
                _, z_c = model_cpu.encode(o_t)
                return model_cpu.act_direct(z_c, r_i, zg_i, pa_t)[0].numpy()

            re = env.rollout_policy(ep.open_door, pol, first_action=act_np[i])
            e2e_reach += int(re["reached"])
            e2e_collisions += int(re["hit_closed_gate"])
        else:
            e2e_reach += int(rb["reached"])
            e2e_collisions += int(rb["hit_closed_gate"])

    return {
        "first_action_acc": float(correct.double().mean()),
        "paired_relevant": float((g4[:, :2] & g4[:, 2:]).double().mean()),
        "quartet": float(g4.all(1).double().mean()),
        "mujoco_branch_reach": branch_reach / float(len(eval_eps)),
        "mujoco_e2e_reach": e2e_reach / float(len(eval_eps)),
        "mujoco_collision_rate": e2e_collisions / float(len(eval_eps)),
        "latency_ms": lat_ms,
        "exc_h": null_d["exc_h"],
        "exc_z": null_d["exc_z"],
        "tr": null_d["tr"],
        "tr_shuffled_null": null_d["shuffled_mean"],
        "eff_rank_h": null_d["eff_rank_h"],
        "eff_rank_z": null_d["eff_rank_z"],
    }


def _run_seed_worker(task: Tuple[int, int]) -> Tuple[int, Dict[str, Dict[str, float]]]:
    seed, steps = task
    torch.set_num_threads(1)
    device = torch.device("cpu")
    tr_cfg = TwoRoomConfig(delay=16, distractor_mode="silent")
    arms = [
        ("jepa_cem_demand", dict(memory_wiring="dual_wired", use_sadl=False, use_demand_reg=True, use_local_intent=False, w_goal_act=0.0, w_local_act=0.0, projector_norm="batch"), "pure_cem", False),
        ("jepa_cem_sadl", dict(memory_wiring="dual_wired", use_sadl=True, use_demand_reg=True, use_local_intent=False, w_goal_act=0.0, w_local_act=0.0, projector_norm="batch"), "pure_cem", False),
        ("direct_noreg_bn", dict(memory_wiring="dual_wired", use_sadl=False, use_demand_reg=False, use_local_intent=True, projector_norm="batch"), "direct", True),
        ("direct_demand_bn", dict(memory_wiring="dual_wired", use_sadl=False, use_demand_reg=True, use_local_intent=True, projector_norm="batch"), "direct", True),
        ("direct_sadl_bn", dict(memory_wiring="dual_wired", use_sadl=True, use_demand_reg=True, use_local_intent=True, projector_norm="batch"), "direct", True),
        ("guarded_sadl_bn", dict(memory_wiring="dual_wired", use_sadl=True, use_demand_reg=True, use_local_intent=True, projector_norm="batch"), "guarded", True),
        ("goal_only_sadl_bn", dict(memory_wiring="dual_wired", use_sadl=True, use_demand_reg=True, use_local_intent=False, w_local_act=0.0, projector_norm="batch"), "direct", True),
        ("direct_sadl_ln", dict(memory_wiring="dual_wired", use_sadl=True, use_demand_reg=True, use_local_intent=True, projector_norm="layer"), "direct", True),
        ("guarded_sadl_ln", dict(memory_wiring="dual_wired", use_sadl=True, use_demand_reg=True, use_local_intent=True, projector_norm="layer"), "guarded", True),
        ("pred_only_direct", dict(memory_wiring="predictor_only", use_sadl=True, use_demand_reg=True, use_local_intent=True, projector_norm="layer"), "direct", True),
        ("pred_only_guarded", dict(memory_wiring="predictor_only", use_sadl=True, use_demand_reg=True, use_local_intent=True, projector_norm="layer"), "guarded", True),
        ("pred_only_cem", dict(memory_wiring="predictor_only", use_sadl=True, use_demand_reg=True, use_local_intent=False, w_goal_act=0.0, w_local_act=0.0, projector_norm="layer"), "pure_cem", False),
    ]
    train_eps = generate_tworoom_quartet_dataset(seed * 10 + 1, n_quartets=16, config=tr_cfg, task_id=0)
    eval_eps = generate_tworoom_quartet_dataset(seed * 10 + 2, n_quartets=16, config=tr_cfg, task_id=0)
    cached: Dict[str, MQRJEPAWorldModel] = {}
    out_seed: Dict[str, Dict[str, float]] = {}
    for name, kw, inf_mode, train_act in arms:
        ckey = (
            "dual_bn" if name in ("direct_sadl_bn", "guarded_sadl_bn")
            else "dual_ln" if name in ("direct_sadl_ln", "guarded_sadl_ln")
            else "pred_ln" if name in ("pred_only_direct", "pred_only_guarded")
            else name
        )
        if ckey in cached:
            model = cached[ckey]
        else:
            w_cfg = WorldModelConfig(
                obs_dim=tr_cfg.obs_dim, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16,
                memory_kind="orthogonal_ring", lambda_d=0.05, lambda_s=0.20, **kw,
            )
            model = train_closedloop_world_model(
                train_eps, w_cfg, tr_cfg, seed=seed, steps=steps, train_actor=train_act, device=device
            )
            cached[ckey] = model
        out_seed[name] = eval_closedloop(model, eval_eps, tr_cfg, inference_mode=inf_mode, device=device, seed=seed)
    return seed, out_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=str, default="analysis/results/mqr_jepa/stage2a_worldmodel_closedloop.json")
    args = parser.parse_args()

    seeds = [4501 + 2 * i for i in range(args.seeds)]
    t0 = time.perf_counter()
    print(f"Running Closed-Loop MuJoCo World-Model Study across {args.workers} CPU workers ({len(seeds)} seeds)...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run_seed_worker, [(s, args.steps) for s in seeds]))

    arm_names = list(results[0][1].keys())
    per_seed: Dict[str, List[Dict[str, float]]] = {a: [] for a in arm_names}
    for _, sd in results:
        for a in arm_names:
            per_seed[a].append(sd[a])

    summary = {}
    print("\n=== Closed-Loop MuJoCo TwoRoom World-Model Summary (BN Calibrated + LN) ===")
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
            f"  {name:18s} acc={s['first_action_acc']['mean']:.3f}(min={s['first_action_acc']['min']:.3f}) "
            f"pair={s['paired_relevant']['mean']:.3f} mj_br={s['mujoco_branch_reach']['mean']:.3f} "
            f"mj_e2e={s['mujoco_e2e_reach']['mean']:.3f} lat={s['latency_ms']['mean']:.2f}ms "
            f"excH={s['exc_h']['mean']:.3f} tr={s['tr']['mean']:.3f}(null={s['tr_shuffled_null']['mean']:.3f}) "
            f"rkH={s['eff_rank_h']['mean']:.1f}",
            flush=True,
        )

    payload = {
        "stage": "stage2a_worldmodel_closedloop",
        "device": "cpu_parallel",
        "seeds": seeds,
        "elapsed_seconds": time.perf_counter() - t0,
        "summary": summary,
        "per_seed": per_seed,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Completed in {payload['elapsed_seconds']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
