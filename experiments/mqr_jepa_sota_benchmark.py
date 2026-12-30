"""Rigorous Head-to-Head SOTA Embodied Robotics Benchmark for MQR-INTACT-JEPA.

Evaluates the RSI-tuned ``MQR-INTACT-JEPA`` (combining ``MQRJEPAWorldModel``,
``FewShotMQRJEPAWorldModel``, and ``MQRJEPATransferAdapter``) fairly against ALL six
matched-budget SOTA baselines across real MuJoCo 3.3.7 physics domains:

- SOTA Baselines (parameter-matched >= MQR budget, identical training data & step budgets):
  1. ``intact_direct``       : INTACT-JEPA v2 Direct (no SADL supply term, Markovian)
  2. ``intact_sadl_direct``  : INTACT-JEPA + SADL (Direct, 0-candidate fast action)
  3. ``intact_sadl_guarded`` : INTACT-JEPA + SADL (Guarded predictor candidate scoring)
  4. ``lewm_cem``            : LeWM / V-JEPA (Pure-CEM + SADL action-chunk MPC, no actor)
  5. ``memjepa_gru``         : MemJEPA (GRU memory dual-wired to predictor & INTACT actor + SADL)
  6. ``window_intact``       : Window-INTACT (explicit recent-k-frame observation stack + SADL)
  7. ``jepa_ttt``            : JEPA-TTT (frozen encoder/projector + online test-time gradient
                               adaptation of predictor & actor on K target demos)

- Three Embodied Robotics Benchmarks (ALL real ``mujoco.mj_step`` collision-free closed-loop rollouts):
  * Benchmark 1 (Standard Markovian Robotics):
      MuJoCo Reacher, PushCube, TwoRoom (Full-Obs) -> success rate, final distance,
      inference latency (ms/step, Hz), parameter count.
  * Benchmark 2 (Non-Markovian / Occluded Long-Horizon Robotics, continuous distractors):
      PO-TwoRoom (L=16, 64, 128), PO-Reacher (L=32, 64), PO-PushCube (L=32), plus
      Zero-Shot Delay Extrapolation (L_train=16 -> L_test=64 continuous).
  * Benchmark 3 (Few-Shot Shifted-Physics & Unseen-Rule Transfer, K=0, 1, 4, 8, 16):
      Shifted Reacher (coupled_drift & heavy_damped), Shifted PushCube (slippery_ice & heavy_rubber),
      Shifted TwoRoom (phys_gear_bias & geom_asymmetric), and Unseen PO Rules
      (TwoRoom Rule C reverse, TwoRoom Rule D XOR, PO-Reacher Rule C reverse),
      measuring BOTH target-world closed-loop MuJoCo success AND source-world retention (F_old).

Outputs complete multi-seed results with paired 95% bootstrap CIs and exact sign-flip
permutation p-values to ``analysis/results/mqr_jepa/sota_robotics_benchmark.json``.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from mqr.jepa.fewshot import FewShotMQRJEPAWorldModel
from mqr.jepa.memory import OrthogonalRingMemory
from mqr.jepa.mujoco_robotics import (
    MuJoCoPushCubeEnv,
    MuJoCoReacherEnv,
    PUSHCUBE_PHYSICS_SHIFTS,
    PushCubeConfig,
    REACHER_PHYSICS_SHIFTS,
    ReacherConfig,
    RoboticsEpisode,
    build_dense_trajectory_tensors,
    episodes_to_robotics_tensors,
    generate_pushcube_dataset,
    generate_reacher_dataset,
    generate_tworoom_robotics_dataset,
    rollout_robotics_episode,
    tworoom_episode_to_robotics,
    verify_all_robotics_physics,
)
from mqr.jepa.mujoco_transfer import (
    PRESET_SHIFTS,
    ShiftedMuJoCoTwoRoomEnv,
    generate_shifted_quartet_dataset,
)
from mqr.jepa.mujoco_tworoom import MuJoCoTwoRoomEnv, TwoRoomConfig
from mqr.jepa.sota_baselines import (
    SOTABaselineConfig,
    SOTABaselineWorldModel,
    adapt_jepa_ttt,
    collect_exploratory_physics_transitions,
    count_parameters,
    evaluate_sota_baseline,
    finetune_baseline_kshot,
    match_hidden_dim,
    train_sota_baseline,
    verify_fair_parameter_budgets,
)
from mqr.jepa.transfer import MQRJEPATransferAdapter
from mqr.jepa.world_model import MQRJEPAWorldModel, WorldModelConfig


# ---------------------------------------------------------------------------
# Statistical Helpers: Paired 95% Bootstrap CI & Exact Permutation p-Value
# ---------------------------------------------------------------------------


def paired_bootstrap_and_permutation(
    mqr_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute paired difference, 95% bootstrap CI, and exact two-sided sign-flip p-value."""
    a = np.asarray(mqr_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and len(a) >= 1
    diffs = a - b
    n = len(diffs)
    mean_diff = float(diffs.mean())
    if n == 1:
        return {
            "mean_diff": mean_diff,
            "ci95_lo": mean_diff,
            "ci95_hi": mean_diff,
            "perm_p_two_sided": 1.0,
            "n_seeds": 1,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))

    obs_abs = abs(mean_diff)
    if n <= 12:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        perm_means = np.abs((signs * diffs[None, :]).mean(axis=1))
        p_val = float(np.mean(perm_means >= obs_abs - 1e-12))
    else:
        signs = rng.choice((-1.0, 1.0), size=(10000, n))
        perm_means = np.abs((signs * diffs[None, :]).mean(axis=1))
        p_val = float((np.sum(perm_means >= obs_abs - 1e-12) + 1) / (len(perm_means) + 1))

    return {
        "mean_diff": mean_diff,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "perm_p_two_sided": p_val,
        "n_seeds": int(n),
    }


def summarize_metric_list(rows: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate list of per-seed metric dicts into mean/std/min/max."""
    keys = list(rows[0].keys())
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.asarray([float(r[k]) for r in rows], dtype=np.float64)
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    return out


# ---------------------------------------------------------------------------
# Fair Shared Trainer & Evaluator for RSI-Tuned MQR-INTACT-JEPA
# ---------------------------------------------------------------------------


def train_mqr_intact_world_model(
    train_episodes: Sequence[RoboticsEpisode],
    *,
    obs_dim: int,
    action_dim: int = 2,
    env: Optional[Any] = None,
    seed: int = 0,
    steps: int = 500,
    lr: float = 3e-3,
    batch_nav: int = 256,
    state_dim: int = 16,
    hidden_dim: int = 64,
    use_rsi_write_bottleneck: bool = True,
    device: torch.device | str = "cpu",
) -> MQRJEPAWorldModel:
    """Train RSI-tuned ``MQRJEPAWorldModel`` using the EXACT same optimizer, steps, and data as SOTA baselines."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    cfg = WorldModelConfig(
        obs_dim=obs_dim,
        action_dim=action_dim,
        action_space="continuous",
        enc_dim=32,
        latent_dim=16,
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        memory_kind="orthogonal_ring",
        memory_wiring="dual_wired",
        displacement_mode="compensated_diff",
        projector_norm="layer",
        use_local_intent=True,
        use_sadl=True,
        use_demand_reg=True,
        lambda_d=0.05,
        lambda_s=0.15,
        w_pred=1.0,
        w_goal_act=1.0,
        w_local_act=0.5,
    )
    model = MQRJEPAWorldModel(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    # Pull RSI-locked Cauchy write-energy bottleneck parameters strictly from MQRJEPATransferAdapter
    tr_cfg = MQRJEPATransferAdapter().cfg
    ws_weight = float(getattr(tr_cfg, "source_write_sparsity_weight", 0.0)) if use_rsi_write_bottleneck else 0.0
    ws_tau = float(getattr(tr_cfg, "source_write_sparsity_tau", 0.25))

    ep_t = episodes_to_robotics_tensors(train_episodes, device=dev)
    dense = build_dense_trajectory_tensors(train_episodes, macro_horizon=3, device=dev)
    n_dense = dense["obs"].shape[0]
    has_history = ep_t["obs_seq"].shape[1] > 2

    expl_t = None
    if env is not None:
        expl_np = collect_exploratory_physics_transitions(
            env, train_episodes, n_random_per_ep=8, hold_steps=1, seed=seed + 31
        )
        expl_t = {
            "obs": torch.from_numpy(expl_np["obs"]).to(dev),
            "action": torch.from_numpy(expl_np["action"]).to(dev),
            "next_obs": torch.from_numpy(expl_np["next_obs"]).to(dev),
            "ep_idx": torch.from_numpy(expl_np["ep_idx"]).to(dev),
        }

    rng = torch.Generator(device=dev).manual_seed(int(seed) + 77)
    prev_action_dropout = 0.35  # RSI r5/r6 anti-copycat prev_action dropout
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        roll = model.rollout_memory(ep_t["obs_seq"], write_mask=ep_t["write_mask"])
        r_dec = roll["r_last"]
        _, z_goal = model.encode(ep_t["goal_obs"])

        # Dense closed-loop trajectory minibatch (identical batch size as SOTA baselines!)
        mb = min(batch_nav, n_dense)
        idx = torch.randint(0, n_dense, (mb,), generator=rng, device=dev)
        ep_sub = dense["ep_idx"][idx]
        o_sub = dense["obs"][idx]
        on_sub = dense["next_obs"][idx]
        r_sub = r_dec[ep_sub]
        zg_sub = z_goal[ep_sub]
        a_sub = dense["action"][idx]
        pa_sub = dense["prev_action"][idx]

        loss_base, _ = model.training_loss(
            ep_t["obs_seq"],
            ep_t["goal_obs"],
            ep_t["prev_action"],
            ep_t["first_action"],
            ep_t["next_obs"],
            write_mask=ep_t["write_mask"],
            extra_trans=(o_sub, a_sub, on_sub, r_sub),
            precomputed_roll=roll,
        )

        _, z_o = model.encode(o_sub)
        _, z_n = model.encode(on_sub)
        if prev_action_dropout > 0.0:
            keep = (torch.rand(mb, 1, generator=rng, device=dev) > prev_action_dropout).to(dtype=pa_sub.dtype)
            pa_in = keep * pa_sub
        else:
            pa_in = pa_sub

        a_sub_g = model.act_direct(z_o, r_sub, zg_sub, pa_in)
        loss_dense_act = F.mse_loss(a_sub_g, a_sub)
        a_sub_l = model._apply_action_head(z_o, r_sub, z_n - z_o, pa_in)
        loss_dense_loc = F.mse_loss(a_sub_l, a_sub)

        total = loss_base + 1.8 * loss_dense_act + 0.6 * loss_dense_loc

        # RSI-locked causal Cauchy / log-sum relative write-energy bottleneck on PO histories
        if has_history and ws_weight > 0.0 and "comp_diffs" in roll:
            bu_seq = roll["comp_diffs"]
            if isinstance(model.memory, OrthogonalRingMemory):
                bu_idle = model.memory.write_proj(roll["z_last"])
                if model.memory.normalize_write_dir:
                    bu_idle = F.normalize(bu_idle, dim=-1)
                bu_idle = bu_idle.unsqueeze(1)
            else:
                bu_idle = bu_seq[:, -1:]
            dev_sq = ((bu_seq[:, :-1] - bu_idle) ** 2).sum(dim=-1)
            tau2 = max(ws_tau * ws_tau, 1e-6)
            total = total + ws_weight * torch.log1p(dev_sq / tau2).mean()

        if expl_t is not None:
            mbe = min(128, expl_t["obs"].shape[0])
            idxe = torch.randint(0, expl_t["obs"].shape[0], (mbe,), generator=rng, device=dev)
            _, ze0 = model.encode(expl_t["obs"][idxe])
            _, ze1 = model.encode(expl_t["next_obs"][idxe])
            re = r_dec[expl_t["ep_idx"][idxe]]
            total = total + 0.75 * F.mse_loss(model.predict_next(ze0, re, expl_t["action"][idxe]), ze1.detach())

        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def evaluate_mqr_world_model(
    model: MQRJEPAWorldModel,
    env: Any,
    eval_episodes: Sequence[RoboticsEpisode],
    *,
    policy_factory: Optional[Callable[[torch.Tensor, torch.Tensor], Callable[[np.ndarray, int, np.ndarray], np.ndarray]]] = None,
    override_r_last: Optional[torch.Tensor] = None,
    override_first_actions: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Evaluate ``MQRJEPAWorldModel`` (or wrapped adapter) via REAL collision-free closed-loop MuJoCo rollouts."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    ep_t = episodes_to_robotics_tensors(eval_episodes, device="cpu")
    if override_r_last is not None:
        r_last = override_r_last.detach().cpu()
    else:
        roll = model_cpu.rollout_memory(ep_t["obs_seq"], write_mask=ep_t["write_mask"])
        r_last = roll["r_last"]
    _, z_goal = model_cpu.encode(ep_t["goal_obs"])

    successes: List[float] = []
    final_dists: List[float] = []
    first_accs: List[float] = []
    collisions: List[float] = []
    step_lat_ms: List[float] = []

    for i, ep in enumerate(eval_episodes):
        r_i = r_last[i : i + 1]
        zg_i = z_goal[i : i + 1]
        fa_i = (
            override_first_actions[i].detach().cpu().numpy().astype(np.float32)
            if override_first_actions is not None
            else None
        )

        if policy_factory is not None:
            inner_pol = policy_factory(r_i, zg_i)

            def policy_fn(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
                t0 = time.perf_counter()
                act = inner_pol(obs_np, step_idx, prev_a_np)
                step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                return act
        else:
            def policy_fn(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
                t0 = time.perf_counter()
                _, z_c = model_cpu.encode(torch.from_numpy(obs_np).unsqueeze(0))
                pa_t = torch.from_numpy(prev_a_np).unsqueeze(0)
                act = model_cpu.act_direct(z_c, r_i, zg_i, pa_t)[0].numpy()
                step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                return act

        res = rollout_robotics_episode(env, ep, policy_fn, first_action=fa_i)
        collided = bool(res.get("hit_barrier", False) or res.get("hit_closed_gate", False))
        successes.append(float(bool(res["reached"]) and not collided))
        final_dists.append(float(res["final_dist"]))
        first_accs.append(float(res.get("first_action_correct", res["reached"])))
        collisions.append(float(collided))

    fa = np.asarray(first_accs, dtype=np.float64)
    if len(fa) >= 4 and len(fa) % 4 == 0 and eval_episodes[0].mode == "po":
        g4 = (fa > 0.5).reshape(-1, 4)
        paired_rel = float((g4[:, :2] & g4[:, 2:]).mean())
    else:
        paired_rel = float(np.mean(successes))

    mean_lat = float(np.mean(step_lat_ms)) if step_lat_ms else 0.0
    return {
        "success_rate": float(np.mean(successes)),
        "final_dist": float(np.mean(final_dists)),
        "first_action_acc": float(np.mean(first_accs)),
        "paired_relevant": paired_rel,
        "collision_rate": float(np.mean(collisions)),
        "latency_ms": mean_lat,
        "control_hz": float(1000.0 / max(mean_lat, 1e-6)),
        "param_count": float(count_parameters(model_cpu)),
    }


# ---------------------------------------------------------------------------
# Fine-Grained Parallel Workers: (seed, task) -> High CPU Utilization!
# ---------------------------------------------------------------------------


def _run_bench1_job(args: Tuple[int, str, int, int]) -> Tuple[int, str, Dict[str, Dict[str, float]]]:
    seed, d_name, steps_markov, n_eval = args
    torch.set_num_threads(1)

    if d_name == "reacher_markov":
        obs_dim = 14
        cfg: Any = ReacherConfig(mode="markov")
        env: Any = MuJoCoReacherEnv(cfg)
        tr_eps = generate_reacher_dataset(seed * 100 + 1, 140, cfg)
        ev_eps = generate_reacher_dataset(seed * 100 + 2, n_eval, cfg)
    elif d_name == "pushcube_markov":
        obs_dim = 16
        cfg = PushCubeConfig(mode="markov")
        env = MuJoCoPushCubeEnv(cfg)
        tr_eps = generate_pushcube_dataset(seed * 100 + 3, 160, cfg)
        ev_eps = generate_pushcube_dataset(seed * 100 + 4, n_eval, cfg)
    else:
        obs_dim = 10
        cfg = TwoRoomConfig(delay=4, distractor_mode="silent", full_observable=True)
        env = MuJoCoTwoRoomEnv(cfg)
        tr_eps = generate_tworoom_robotics_dataset(seed * 100 + 5, 64, cfg, task_id=0)
        ev_eps = generate_tworoom_robotics_dataset(seed * 100 + 6, n_eval, cfg, task_id=0)

    dom_res: Dict[str, Dict[str, float]] = {}
    mqr = train_mqr_intact_world_model(
        tr_eps, obs_dim=obs_dim, env=env, seed=seed, steps=steps_markov, use_rsi_write_bottleneck=False
    )
    ref_p = count_parameters(mqr)
    dom_res["mqr_intact_jepa"] = evaluate_mqr_world_model(mqr, env, ev_eps)

    cached_sadl: Optional[SOTABaselineWorldModel] = None
    for kind in (
        "intact_direct",
        "intact_sadl_direct",
        "intact_sadl_guarded",
        "lewm_cem",
        "memjepa_gru",
        "window_intact",
    ):
        h = match_hidden_dim(kind, ref_p, obs_dim=obs_dim, action_dim=2)
        bcfg = SOTABaselineConfig(kind=kind, obs_dim=obs_dim, action_dim=2, hidden_dim=h)
        if kind == "intact_sadl_guarded" and cached_sadl is not None:
            dom_res[kind] = evaluate_sota_baseline(cached_sadl, env, ev_eps, inference_mode="guarded", seed=seed)
        else:
            bm = train_sota_baseline(tr_eps, bcfg, env=env, seed=seed, steps=steps_markov)
            if kind == "intact_sadl_direct":
                cached_sadl = bm
            dom_res[kind] = evaluate_sota_baseline(bm, env, ev_eps, seed=seed)
    return seed, d_name, dom_res


def _run_bench2_job(args: Tuple[int, str, int, int]) -> Tuple[int, str, Dict[str, Dict[str, float]]]:
    seed, t_name, steps_po, n_eval = args
    torch.set_num_threads(1)

    if t_name.startswith("delay_extrap_"):
        domain = t_name.split("_")[2]
        transfer_adapter = MQRJEPATransferAdapter()
        if domain == "tworoom":
            obs_dim = 10
            cfg16: Any = TwoRoomConfig(delay=16, distractor_mode="continuous")
            cfg64: Any = TwoRoomConfig(delay=64, distractor_mode="continuous")
            env16: Any = MuJoCoTwoRoomEnv(cfg16)
            env64: Any = MuJoCoTwoRoomEnv(cfg64)
            tr16 = generate_tworoom_robotics_dataset(seed * 100 + 71, 128, cfg16, task_id=0)
            ev64 = generate_tworoom_robotics_dataset(seed * 100 + 72, n_eval, cfg64, task_id=0)
        elif domain == "reacher":
            obs_dim = 14
            cfg16 = ReacherConfig(mode="po", delay=16, distractor_mode="continuous")
            cfg64 = ReacherConfig(mode="po", delay=64, distractor_mode="continuous")
            env16 = MuJoCoReacherEnv(cfg16)
            env64 = MuJoCoReacherEnv(cfg64)
            tr16 = generate_reacher_dataset(seed * 100 + 73, 128, cfg16, task_id=0)
            ev64 = generate_reacher_dataset(seed * 100 + 74, n_eval, cfg64, task_id=0)
        else:
            obs_dim = 16
            cfg16 = PushCubeConfig(mode="po", delay=16, distractor_mode="continuous")
            cfg64 = PushCubeConfig(mode="po", delay=64, distractor_mode="continuous")
            env16 = MuJoCoPushCubeEnv(cfg16)
            env64 = MuJoCoPushCubeEnv(cfg64)
            tr16 = generate_pushcube_dataset(seed * 100 + 75, 128, cfg16, task_id=0)
            ev64 = generate_pushcube_dataset(seed * 100 + 76, n_eval, cfg64, task_id=0)

        mqr16 = train_mqr_intact_world_model(tr16, obs_dim=obs_dim, env=env16, seed=seed, steps=steps_po)
        h_g = match_hidden_dim("memjepa_gru", count_parameters(mqr16), obs_dim=obs_dim, action_dim=2)
        gru16 = train_sota_baseline(
            tr16, SOTABaselineConfig(kind="memjepa_gru", obs_dim=obs_dim, hidden_dim=h_g),
            env=env16, seed=seed, steps=steps_po,
        )
        ev64_t = episodes_to_robotics_tensors(ev64, device="cpu")
        _, r_aligned, _ = transfer_adapter.align_delay_memory_state(
            mqr16, ev64_t["obs_seq"], ev64_t["write_mask"], train_delay=16, test_delay=64
        )
        mqr16_spec = copy.deepcopy(mqr16)
        transfer_adapter.fit_spectral_notime_head(mqr16_spec, tr16)
        act_notime = transfer_adapter.predict_delay_transfer(
            mqr16_spec, ev64, train_delay=16, test_delay=64, use_timestamp=False
        )
        res = {
            "mqr_intact_jepa": evaluate_mqr_world_model(mqr16, env64, ev64, override_r_last=r_aligned),
            "mqr_notime_spectral_zs": evaluate_mqr_world_model(mqr16, env64, ev64, override_first_actions=act_notime),
            "mqr_raw_unaligned_zs": evaluate_mqr_world_model(mqr16, env64, ev64),
            "memjepa_gru": evaluate_sota_baseline(gru16, env64, ev64, seed=seed),
        }
        return seed, t_name, res

    # Standard in-distribution PO task: po_<domain>_L<delay>
    _, domain, l_str = t_name.split("_")
    delay = int(l_str[1:])
    if domain == "tworoom":
        obs_dim = 10
        cfg = TwoRoomConfig(delay=delay, distractor_mode="continuous")
        env = MuJoCoTwoRoomEnv(cfg)
        tr_eps = generate_tworoom_robotics_dataset(seed * 100 + delay + 1, 128, cfg, task_id=0)
        ev_eps = generate_tworoom_robotics_dataset(seed * 100 + delay + 2, n_eval, cfg, task_id=0)
    elif domain == "reacher":
        obs_dim = 14
        cfg = ReacherConfig(mode="po", delay=delay, distractor_mode="continuous")
        env = MuJoCoReacherEnv(cfg)
        tr_eps = generate_reacher_dataset(seed * 100 + delay + 3, 128, cfg, task_id=0)
        ev_eps = generate_reacher_dataset(seed * 100 + delay + 4, n_eval, cfg, task_id=0)
    else:
        obs_dim = 16
        cfg = PushCubeConfig(mode="po", delay=delay, distractor_mode="continuous")
        env = MuJoCoPushCubeEnv(cfg)
        tr_eps = generate_pushcube_dataset(seed * 100 + delay + 5, 128, cfg, task_id=0)
        ev_eps = generate_pushcube_dataset(seed * 100 + delay + 6, n_eval, cfg, task_id=0)

    t_res: Dict[str, Dict[str, float]] = {}
    mqr = train_mqr_intact_world_model(tr_eps, obs_dim=obs_dim, env=env, seed=seed, steps=steps_po)
    ref_p = count_parameters(mqr)
    t_res["mqr_intact_jepa"] = evaluate_mqr_world_model(mqr, env, ev_eps)

    cached_sadl: Optional[SOTABaselineWorldModel] = None
    for kind in (
        "intact_direct",
        "intact_sadl_direct",
        "intact_sadl_guarded",
        "lewm_cem",
        "memjepa_gru",
        "window_intact",
    ):
        h = match_hidden_dim(kind, ref_p, obs_dim=obs_dim, action_dim=2)
        bcfg = SOTABaselineConfig(kind=kind, obs_dim=obs_dim, action_dim=2, hidden_dim=h)
        if kind == "intact_sadl_guarded" and cached_sadl is not None:
            t_res[kind] = evaluate_sota_baseline(cached_sadl, env, ev_eps, inference_mode="guarded", seed=seed)
        else:
            bm = train_sota_baseline(tr_eps, bcfg, env=env, seed=seed, steps=steps_po)
            if kind == "intact_sadl_direct":
                cached_sadl = bm
            t_res[kind] = evaluate_sota_baseline(bm, env, ev_eps, seed=seed)
    return seed, t_name, t_res


def _run_bench3_job(args: Tuple[int, str, int, int, Tuple[int, ...]]) -> Tuple[int, str, Dict[str, Dict[str, Dict[str, float]]]]:
    seed, sc_name, steps_src, n_eval, k_list = args
    torch.set_num_threads(1)
    transfer_adapter = MQRJEPATransferAdapter()

    is_unseen_rule = sc_name.startswith("unseen_")
    if not is_unseen_rule:
        # Shifted-Physics scenarios across Reacher, PushCube, and TwoRoom
        shift_map = {
            "shift_reacher_coupled": ("reacher", 14, "coupled_drift"),
            "shift_reacher_heavy": ("reacher", 14, "heavy_damped"),
            "shift_pushcube_ice": ("pushcube", 16, "slippery_ice"),
            "shift_pushcube_rubber": ("pushcube", 16, "heavy_rubber"),
            "shift_tworoom_gear_bias": ("tworoom", 10, "phys_gear_bias"),
            "shift_tworoom_geom_asym": ("tworoom", 10, "geom_asymmetric"),
        }
        domain, obs_dim, shift_key = shift_map[sc_name]
        if domain == "reacher":
            src_cfg: Any = ReacherConfig(mode="markov")
            tgt_cfg: Any = ReacherConfig(mode="markov", **REACHER_PHYSICS_SHIFTS[shift_key])
            src_env: Any = MuJoCoReacherEnv(src_cfg)
            tgt_env: Any = MuJoCoReacherEnv(tgt_cfg)
            src_tr = generate_reacher_dataset(seed * 100 + 11, 140, src_cfg)
            src_ev = generate_reacher_dataset(seed * 100 + 12, n_eval, src_cfg)
            tgt_pool = generate_reacher_dataset(seed * 100 + 13, max(k_list), tgt_cfg)
            tgt_ev = generate_reacher_dataset(seed * 100 + 14, n_eval, tgt_cfg)
            use_ws = False
        elif domain == "pushcube":
            src_cfg = PushCubeConfig(mode="markov")
            tgt_cfg = PushCubeConfig(mode="markov", **PUSHCUBE_PHYSICS_SHIFTS[shift_key])
            src_env = MuJoCoPushCubeEnv(src_cfg)
            tgt_env = MuJoCoPushCubeEnv(tgt_cfg)
            src_tr = generate_pushcube_dataset(seed * 100 + 21, 160, src_cfg)
            src_ev = generate_pushcube_dataset(seed * 100 + 22, n_eval, src_cfg)
            tgt_pool = generate_pushcube_dataset(seed * 100 + 23, max(k_list), tgt_cfg)
            tgt_ev = generate_pushcube_dataset(seed * 100 + 24, n_eval, tgt_cfg)
            use_ws = False
        else:
            src_cfg = PRESET_SHIFTS["source_base"].with_overrides(delay=16, distractor_mode="silent")
            tgt_cfg = PRESET_SHIFTS[shift_key].with_overrides(delay=16, distractor_mode="silent")
            src_env = ShiftedMuJoCoTwoRoomEnv(src_cfg)
            tgt_env = ShiftedMuJoCoTwoRoomEnv(tgt_cfg)
            src_tr = [tworoom_episode_to_robotics(e, mode="po") for e in generate_shifted_quartet_dataset(seed * 100 + 31, 16, src_cfg, task_id=0)]
            src_ev = [tworoom_episode_to_robotics(e, mode="po") for e in generate_shifted_quartet_dataset(seed * 100 + 32, max(1, n_eval // 4), src_cfg, task_id=0)]
            tgt_pool = [tworoom_episode_to_robotics(e, mode="po") for e in generate_shifted_quartet_dataset(seed * 100 + 33, max(1, (max(k_list) + 3) // 4), tgt_cfg, task_id=0)]
            tgt_ev = [tworoom_episode_to_robotics(e, mode="po") for e in generate_shifted_quartet_dataset(seed * 100 + 34, max(1, n_eval // 4), tgt_cfg, task_id=0)]
            use_ws = True

        mqr_src = train_mqr_intact_world_model(
            src_tr, obs_dim=obs_dim, env=src_env, seed=seed, steps=steps_src, use_rsi_write_bottleneck=use_ws
        )
        ref_p = count_parameters(mqr_src)
        intact_src = train_sota_baseline(
            src_tr,
            SOTABaselineConfig(kind="intact_sadl_direct", obs_dim=obs_dim, hidden_dim=match_hidden_dim("intact_sadl_direct", ref_p, obs_dim=obs_dim)),
            env=src_env, seed=seed, steps=steps_src,
        )
        gru_src = train_sota_baseline(
            src_tr,
            SOTABaselineConfig(kind="memjepa_gru", obs_dim=obs_dim, hidden_dim=match_hidden_dim("memjepa_gru", ref_p, obs_dim=obs_dim)),
            env=src_env, seed=seed, steps=steps_src,
        )
        mqr_src_base = evaluate_mqr_world_model(mqr_src, src_env, src_ev)["success_rate"]
        int_src_base = evaluate_sota_baseline(intact_src, src_env, src_ev, seed=seed)["success_rate"]
        gru_src_base = evaluate_sota_baseline(gru_src, src_env, src_ev, seed=seed)["success_rate"]

        sc_res: Dict[str, Dict[str, Dict[str, float]]] = {}
        for k in k_list:
            sup_eps = tgt_pool[:k]
            k_res: Dict[str, Dict[str, float]] = {}

            t0 = time.perf_counter()
            if k == 0:
                mqr_tgt = evaluate_mqr_world_model(mqr_src, tgt_env, tgt_ev)
                adapt_ms = 0.0
            else:
                phys_ad = transfer_adapter.adapt_physics_shift(mqr_src, sup_eps)
                adapt_ms = (time.perf_counter() - t0) * 1000.0
                mqr_tgt = evaluate_mqr_world_model(
                    mqr_src, tgt_env, tgt_ev,
                    policy_factory=lambda ri, zgi, ad=phys_ad: ad.make_closed_loop_policy(ri, zgi),
                )
            mqr_after = evaluate_mqr_world_model(mqr_src, src_env, src_ev)["success_rate"]
            k_res["mqr_intact_jepa"] = {
                **mqr_tgt,
                "src_retention": mqr_after,
                "forgetting_f_old": max(0.0, mqr_src_base - mqr_after),
                "adapt_ms": adapt_ms,
            }

            if k == 0:
                int_ft, int_ms = intact_src, 0.0
                ttt_m, ttt_ms = intact_src, 0.0
                gru_ft, gru_ms = gru_src, 0.0
            else:
                int_ft, int_ms = finetune_baseline_kshot(intact_src, sup_eps, steps=60, lr=3e-3)
                ttt_m, ttt_ms = adapt_jepa_ttt(intact_src, sup_eps, steps=70, lr=5e-3, anchor_reg=1e-3)
                gru_ft, gru_ms = finetune_baseline_kshot(gru_src, sup_eps, steps=60, lr=3e-3)

            for label, mod, ms_t, base_s in (
                ("intact_sadl_ft", int_ft, int_ms, int_src_base),
                ("jepa_ttt", ttt_m, ttt_ms, int_src_base),
                ("memjepa_gru_ft", gru_ft, gru_ms, gru_src_base),
            ):
                r_tgt = evaluate_sota_baseline(mod, tgt_env, tgt_ev, seed=seed)
                r_src = evaluate_sota_baseline(mod, src_env, src_ev, seed=seed)["success_rate"]
                k_res[label] = {
                    **r_tgt,
                    "src_retention": r_src,
                    "forgetting_f_old": max(0.0, base_s - r_src),
                    "adapt_ms": ms_t,
                }
            sc_res[f"K={k}"] = k_res
        return seed, sc_name, sc_res

    # Unseen PO Rules (TwoRoom C reverse, TwoRoom D XOR, PO-Reacher C reverse)
    rule_map = {
        "unseen_tworoom_C_reverse": ("tworoom", 10, 2),
        "unseen_tworoom_D_xor": ("tworoom", 10, 3),
        "unseen_reacher_C_reverse": ("reacher", 14, 2),
    }
    domain, obs_dim, t_id = rule_map[sc_name]
    if domain == "tworoom":
        tr_cfg: Any = TwoRoomConfig(delay=16, distractor_mode="continuous")
        env = MuJoCoTwoRoomEnv(tr_cfg)
        src_tr = generate_tworoom_robotics_dataset(seed * 100 + 81, 128, tr_cfg, task_id=0)
        src_ev = generate_tworoom_robotics_dataset(seed * 100 + 82, n_eval, tr_cfg, task_id=0)
        tgt_pool = generate_tworoom_robotics_dataset(seed * 100 + 85 + t_id, max(k_list), tr_cfg, task_id=t_id)
        tgt_ev = generate_tworoom_robotics_dataset(seed * 100 + 95 + t_id, n_eval, tr_cfg, task_id=t_id)
    else:
        tr_cfg = ReacherConfig(mode="po", delay=16, distractor_mode="continuous")
        env = MuJoCoReacherEnv(tr_cfg)
        src_tr = generate_reacher_dataset(seed * 100 + 83, 128, tr_cfg, task_id=0)
        src_ev = generate_reacher_dataset(seed * 100 + 84, n_eval, tr_cfg, task_id=0)
        tgt_pool = generate_reacher_dataset(seed * 100 + 88 + t_id, max(k_list), tr_cfg, task_id=t_id)
        tgt_ev = generate_reacher_dataset(seed * 100 + 98 + t_id, n_eval, tr_cfg, task_id=t_id)

    mqr_a = train_mqr_intact_world_model(src_tr, obs_dim=obs_dim, env=env, seed=seed, steps=steps_src)
    ref_pa = count_parameters(mqr_a)
    intact_a = train_sota_baseline(
        src_tr,
        SOTABaselineConfig(kind="intact_sadl_direct", obs_dim=obs_dim, hidden_dim=match_hidden_dim("intact_sadl_direct", ref_pa, obs_dim=obs_dim)),
        env=env, seed=seed, steps=steps_src,
    )
    gru_a = train_sota_baseline(
        src_tr,
        SOTABaselineConfig(kind="memjepa_gru", obs_dim=obs_dim, hidden_dim=match_hidden_dim("memjepa_gru", ref_pa, obs_dim=obs_dim)),
        env=env, seed=seed, steps=steps_src,
    )
    fs_mqr = FewShotMQRJEPAWorldModel(mqr_a, source_episodes=src_tr)

    mqr_a_base = evaluate_mqr_world_model(mqr_a, env, src_ev)["success_rate"]
    int_a_base = evaluate_sota_baseline(intact_a, env, src_ev, seed=seed)["success_rate"]
    gru_a_base = evaluate_sota_baseline(gru_a, env, src_ev, seed=seed)["success_rate"]

    sc_res = {}
    for k in k_list:
        sup_eps = tgt_pool[:k]
        k_res = {}

        t0 = time.perf_counter()
        if k == 0:
            mqr_r = evaluate_mqr_world_model(mqr_a, env, tgt_ev)
            adapt_ms = 0.0
        else:
            ctx = fs_mqr.adapt_from_support(sup_eps)
            adapt_ms = (time.perf_counter() - t0) * 1000.0
            mqr_r = evaluate_mqr_world_model(
                mqr_a, env, tgt_ev,
                policy_factory=lambda ri, zgi, c=ctx: fs_mqr.make_closed_loop_policy(ri, zgi, context=c),
            )
        mqr_a_after = evaluate_mqr_world_model(mqr_a, env, src_ev)["success_rate"]
        k_res["mqr_intact_jepa"] = {
            **mqr_r,
            "src_retention": mqr_a_after,
            "forgetting_f_old": max(0.0, mqr_a_base - mqr_a_after),
            "adapt_ms": adapt_ms,
        }

        if k == 0:
            int_ft, int_ms = intact_a, 0.0
            ttt_m, ttt_ms = intact_a, 0.0
            gru_ft, gru_ms = gru_a, 0.0
        else:
            int_ft, int_ms = finetune_baseline_kshot(intact_a, sup_eps, steps=60, lr=3e-3)
            ttt_m, ttt_ms = adapt_jepa_ttt(intact_a, sup_eps, steps=70, lr=5e-3, anchor_reg=1e-3)
            gru_ft, gru_ms = finetune_baseline_kshot(gru_a, sup_eps, steps=60, lr=3e-3)

        for label, mod, ms_t, base_s in (
            ("intact_sadl_ft", int_ft, int_ms, int_a_base),
            ("jepa_ttt", ttt_m, ttt_ms, int_a_base),
            ("memjepa_gru_ft", gru_ft, gru_ms, gru_a_base),
        ):
            r_tgt = evaluate_sota_baseline(mod, env, tgt_ev, seed=seed)
            r_src = evaluate_sota_baseline(mod, env, src_ev, seed=seed)["success_rate"]
            k_res[label] = {
                **r_tgt,
                "src_retention": r_src,
                "forgetting_f_old": max(0.0, base_s - r_src),
                "adapt_ms": ms_t,
            }
        sc_res[f"K={k}"] = k_res
    return seed, sc_name, sc_res


# ---------------------------------------------------------------------------
# Aggregation & Main Driver
# ---------------------------------------------------------------------------


def _aggregate_two_level(
    jobs_out: Sequence[Tuple[int, str, Dict[str, Dict[str, float]]]],
    seeds: Sequence[int],
    task_order: Sequence[str],
    ref_key: str = "mqr_intact_jepa",
) -> Dict[str, Any]:
    by_task: Dict[str, Dict[int, Dict[str, Dict[str, float]]]] = {t: {} for t in task_order}
    for s, t, d in jobs_out:
        by_task[t][s] = d

    agg: Dict[str, Any] = {}
    for task in task_order:
        models = list(by_task[task][seeds[0]].keys())
        per_model_rows = {m: [by_task[task][s][m] for s in seeds] for m in models}
        summary = {m: summarize_metric_list(rows) for m, rows in per_model_rows.items()}
        paired_vs_ref: Dict[str, Dict[str, Any]] = {}
        eff_ref = ref_key if ref_key in per_model_rows else models[0]
        for m in models:
            if m == eff_ref:
                continue
            paired_vs_ref[m] = {
                "success_rate": paired_bootstrap_and_permutation(
                    [r["success_rate"] for r in per_model_rows[eff_ref]],
                    [r["success_rate"] for r in per_model_rows[m]],
                ),
                "paired_relevant": paired_bootstrap_and_permutation(
                    [r["paired_relevant"] for r in per_model_rows[eff_ref]],
                    [r["paired_relevant"] for r in per_model_rows[m]],
                ),
            }
        agg[task] = {
            "summary": summary,
            "paired_vs_mqr": paired_vs_ref,
            "per_seed": per_model_rows,
        }
    return agg


def _aggregate_bench3(
    jobs_out: Sequence[Tuple[int, str, Dict[str, Dict[str, Dict[str, float]]]]],
    seeds: Sequence[int],
    sc_order: Sequence[str],
) -> Dict[str, Any]:
    by_sc: Dict[str, Dict[int, Dict[str, Dict[str, Dict[str, float]]]]] = {sc: {} for sc in sc_order}
    for s, sc, d in jobs_out:
        by_sc[sc][s] = d

    agg: Dict[str, Any] = {}
    for sc in sc_order:
        k_keys = list(by_sc[sc][seeds[0]].keys())
        sc_out: Dict[str, Any] = {}
        for kk in k_keys:
            models = list(by_sc[sc][seeds[0]][kk].keys())
            per_model_rows = {m: [by_sc[sc][s][kk][m] for s in seeds] for m in models}
            summary = {m: summarize_metric_list(rows) for m, rows in per_model_rows.items()}
            paired_vs_mqr: Dict[str, Dict[str, Any]] = {}
            for m in models:
                if m == "mqr_intact_jepa":
                    continue
                paired_vs_mqr[m] = {
                    "success_rate": paired_bootstrap_and_permutation(
                        [r["success_rate"] for r in per_model_rows["mqr_intact_jepa"]],
                        [r["success_rate"] for r in per_model_rows[m]],
                    ),
                    "forgetting_f_old": paired_bootstrap_and_permutation(
                        [r["forgetting_f_old"] for r in per_model_rows["mqr_intact_jepa"]],
                        [r["forgetting_f_old"] for r in per_model_rows[m]],
                    ),
                }
            sc_out[kk] = {
                "summary": summary,
                "paired_vs_mqr": paired_vs_mqr,
                "per_seed": per_model_rows,
            }
        agg[sc] = sc_out
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=6, help="Number of independent random seeds")
    parser.add_argument("--steps-markov", type=int, default=550, help="Training steps for Benchmark 1")
    parser.add_argument("--steps-po", type=int, default=500, help="Training steps for Benchmark 2")
    parser.add_argument("--steps-transfer", type=int, default=480, help="Source training steps for Benchmark 3")
    parser.add_argument("--n-eval", type=int, default=24, help="Closed-loop evaluation episodes per seed")
    parser.add_argument("--k-shots", type=str, default="0,1,4,8,16", help="Comma-separated K values for Benchmark 3")
    parser.add_argument("--workers", type=int, default=24, help="Parallel CPU workers")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (2 seeds, fewer steps)")
    parser.add_argument(
        "--output",
        type=str,
        default="analysis/results/mqr_jepa/sota_robotics_benchmark.json",
    )
    args = parser.parse_args()

    if args.quick:
        args.seeds = 2
        args.steps_markov = 250
        args.steps_po = 250
        args.steps_transfer = 250
        args.n_eval = 12
        args.k_shots = "0,1,4,8"

    k_list = tuple(int(x.strip()) for x in args.k_shots.split(",") if x.strip())
    seeds = [7101 + 2 * i for i in range(args.seeds)]
    t0 = time.perf_counter()

    # 0. Self-verify real MuJoCo 3.3.7 physics & fair parameter budgets upfront
    phys_check = verify_all_robotics_physics()
    assert phys_check["all_verified"], "MuJoCo robotics physics self-verification failed!"

    param_audit: Dict[str, Any] = {}
    for dom_name, obs_dim in (("reacher", 14), ("pushcube", 16), ("tworoom", 10)):
        mqr_ref = MQRJEPAWorldModel(
            WorldModelConfig(obs_dim=obs_dim, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64, projector_norm="layer")
        )
        ref_p = count_parameters(mqr_ref)
        b_models = {
            kind: SOTABaselineWorldModel(
                SOTABaselineConfig(
                    kind=kind,
                    obs_dim=obs_dim,
                    action_dim=2,
                    hidden_dim=match_hidden_dim(kind, ref_p, obs_dim=obs_dim, action_dim=2),
                )
            )
            for kind in SOTABaselineWorldModel.VALID_KINDS
        }
        audit = verify_fair_parameter_budgets(mqr_ref, b_models)
        assert audit["fair"], f"Parameter fairness check failed on {dom_name}: {audit}"
        param_audit[dom_name] = audit

    b1_domains = ("reacher_markov", "pushcube_markov", "tworoom_fullobs")
    b2_tasks = (
        "po_tworoom_L16",
        "po_tworoom_L64",
        "po_tworoom_L128",
        "po_reacher_L32",
        "po_reacher_L64",
        "po_pushcube_L32",
        "delay_extrap_tworoom_16to64",
        "delay_extrap_reacher_16to64",
        "delay_extrap_pushcube_16to64",
    )
    b3_scenarios = (
        "shift_reacher_coupled",
        "shift_reacher_heavy",
        "shift_pushcube_ice",
        "shift_pushcube_rubber",
        "shift_tworoom_gear_bias",
        "shift_tworoom_geom_asym",
        "unseen_tworoom_C_reverse",
        "unseen_tworoom_D_xor",
        "unseen_reacher_C_reverse",
    )

    print(
        f"Running SOTA Embodied Robotics Benchmark ({len(seeds)} seeds, workers={args.workers}, K={k_list})...",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        t1 = time.perf_counter()
        print(f"\n[1/3] Benchmark 1: Standard Markovian Robotics ({len(seeds) * len(b1_domains)} jobs)...", flush=True)
        b1_jobs = [(s, d, args.steps_markov, args.n_eval) for s in seeds for d in b1_domains]
        b1_raw = list(pool.map(_run_bench1_job, b1_jobs))
        print(f"      Done in {time.perf_counter() - t1:.1f}s", flush=True)

        t2 = time.perf_counter()
        print(f"[2/3] Benchmark 2: Non-Markovian Occluded Robotics & Delay Extrap ({len(seeds) * len(b2_tasks)} jobs)...", flush=True)
        b2_jobs = [(s, t, args.steps_po, args.n_eval) for s in seeds for t in b2_tasks]
        b2_raw = list(pool.map(_run_bench2_job, b2_jobs))
        print(f"      Done in {time.perf_counter() - t2:.1f}s", flush=True)

        t3 = time.perf_counter()
        print(f"[3/3] Benchmark 3: Few-Shot Shifted-Physics & Unseen-Rule Transfer ({len(seeds) * len(b3_scenarios)} jobs)...", flush=True)
        b3_jobs = [(s, sc, args.steps_transfer, args.n_eval, k_list) for s in seeds for sc in b3_scenarios]
        b3_raw = list(pool.map(_run_bench3_job, b3_jobs))
        print(f"      Done in {time.perf_counter() - t3:.1f}s", flush=True)

    b1 = _aggregate_two_level(b1_raw, seeds, b1_domains, ref_key="mqr_intact_jepa")
    b2 = _aggregate_two_level(b2_raw, seeds, b2_tasks, ref_key="mqr_intact_jepa")
    b3 = _aggregate_bench3(b3_raw, seeds, b3_scenarios)

    print("\n================ BENCHMARK 1: STANDARD MARKOVIAN ROBOTICS ================", flush=True)
    for dom, ddata in b1.items():
        print(f"\n  -- {dom} --", flush=True)
        for m, st in ddata["summary"].items():
            print(
                f"    {m:22s}: succ={st['success_rate']['mean']:.3f}±{st['success_rate']['std']:.3f} "
                f"dist={st['final_dist']['mean']:.3f}m lat={st['latency_ms']['mean']:.2f}ms "
                f"({st['control_hz']['mean']:.0f}Hz) params={int(st['param_count']['mean'])}",
                flush=True,
            )

    print("\n================ BENCHMARK 2: NON-MARKOVIAN OCCLUDED ROBOTICS ================", flush=True)
    for task, tdata in b2.items():
        print(f"\n  -- {task} --", flush=True)
        for m, st in tdata["summary"].items():
            print(
                f"    {m:24s}: succ={st['success_rate']['mean']:.3f}±{st['success_rate']['std']:.3f} "
                f"first={st['first_action_acc']['mean']:.3f} pair={st['paired_relevant']['mean']:.3f} "
                f"coll={st['collision_rate']['mean']:.3f} lat={st['latency_ms']['mean']:.2f}ms",
                flush=True,
            )

    print("\n================ BENCHMARK 3: FEW-SHOT SHIFTED-PHYSICS & UNSEEN-RULE TRANSFER ================", flush=True)
    for sc, scdata in b3.items():
        print(f"\n  -- {sc} --", flush=True)
        for kk, kdata in scdata.items():
            parts = [
                f"{m}={st['success_rate']['mean']:.3f}(F={st['forgetting_f_old']['mean']:.3f},{st['adapt_ms']['mean']:.0f}ms)"
                for m, st in kdata["summary"].items()
            ]
            print(f"    {kk:4s} | " + " | ".join(parts), flush=True)

    payload = {
        "benchmark": "mqr_jepa_sota_embodied_robotics",
        "seeds": seeds,
        "config": {
            "steps_markov": args.steps_markov,
            "steps_po": args.steps_po,
            "steps_transfer": args.steps_transfer,
            "n_eval": args.n_eval,
            "k_shots": list(k_list),
            "quick": bool(args.quick),
        },
        "physics_verification": phys_check,
        "parameter_fairness_audit": param_audit,
        "elapsed_seconds": time.perf_counter() - t0,
        "benchmark1_markovian": b1,
        "benchmark2_non_markovian": b2,
        "benchmark3_fewshot_transfer": b3,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved complete SOTA robotics benchmark -> {out_path} ({payload['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
