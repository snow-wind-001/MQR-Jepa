"""P1 Surgical Causal Ablation (A0..A6) & Single-Factor heavy_rubber Diagnosis.

Isolates the exact causal contribution of each component of ``sym_jepa_gat`` and
compares against zero-expert self-supervised JEPA adaptation and paper-faithful
``JEPA-TTT`` (``adapt_actor=False`` vs supervised ``adapt_actor=True``) on clean,
deduplicated, randomized MuJoCo 3.3.7 ``Reacher`` and ``PushCube`` physics shifts:

Multi-factor shifts:
  - ``reacher_coupled_drift``, ``reacher_heavy_damped``
  - ``pushcube_slippery_ice``, ``pushcube_heavy_rubber``

Decomposed single-factor ``PushCube`` shifts (isolating ``heavy_rubber``):
  - ``pushcube_mass_4x_only`` (``cube_mass=2.40`` only)
  - ``pushcube_friction_2.3x_only`` (``floor_friction=1.05`` only)
  - ``pushcube_gear_0.6x_only`` (``pusher_gear=10.8`` only)
  - ``pushcube_damping_3x_only`` (``pusher_damping=13.5`` only)

Strict protocol guarantees:
  - Exact ``_record_key`` content deduplication (``exact_overlap == 0`` between
    source train, support K=4, and eval N=24) and ``unique_nav_paths == len(eps)``.
  - Single shared frozen nominal ``MQRJEPAWorldModel`` backbone per ``(seed, env)``
    trained with real-MuJoCo exploratory transitions so EVERY arm starts from the
    exact same weights (zero training-recipe confound).
  - Exact seed-clustered two-sided sign-flip permutation p-values (64 exact flips
    across 6 independent seeds ``7101..7111``) and 95% bootstrap CIs.
"""

from __future__ import annotations

import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mqr.jepa.mujoco_robotics import (
    MuJoCoPushCubeEnv,
    MuJoCoReacherEnv,
    PUSHCUBE_PHYSICS_SHIFTS,
    PushCubeConfig,
    REACHER_PHYSICS_SHIFTS,
    ReacherConfig,
    RoboticsEpisode,
    generate_pushcube_dataset,
    generate_reacher_dataset,
    rollout_robotics_episode,
)
from mqr.jepa.sota_baselines import collect_exploratory_physics_transitions
from mqr.jepa.transfer import (
    MQRJEPATransferAdapter,
    PhysicsShiftAdapter,
    TransferConfig,
    _extract_nav_transitions,
    _solve_group_ridge,
    collate_robotics_episodes,
)
from mqr.jepa.world_model import MQRJEPAWorldModel, WorldModelConfig

SEEDS: Tuple[int, ...] = (7101, 7103, 7105, 7107, 7109, 7111)
N_TRAIN_SOURCE: int = 48
K_SUPPORT: int = 4
N_EVAL: int = 24

SINGLE_FACTOR_PUSHCUBE_SHIFTS: Dict[str, Dict[str, Any]] = {
    "mass_4x_only": {"cube_mass": 2.40},
    "friction_2.3x_only": {"floor_friction": 1.05},
    "gear_0.6x_only": {"pusher_gear": 10.8},
    "damping_3x_only": {"pusher_damping": 13.5},
}

SCENARIOS: Tuple[Tuple[str, str, Dict[str, Any]], ...] = (
    ("reacher_coupled_drift", "reacher", REACHER_PHYSICS_SHIFTS["coupled_drift"]),
    ("reacher_heavy_damped", "reacher", REACHER_PHYSICS_SHIFTS["heavy_damped"]),
    ("pushcube_slippery_ice", "pushcube", PUSHCUBE_PHYSICS_SHIFTS["slippery_ice"]),
    ("pushcube_heavy_rubber", "pushcube", PUSHCUBE_PHYSICS_SHIFTS["heavy_rubber"]),
    ("pushcube_mass_4x_only", "pushcube", SINGLE_FACTOR_PUSHCUBE_SHIFTS["mass_4x_only"]),
    ("pushcube_friction_2.3x_only", "pushcube", SINGLE_FACTOR_PUSHCUBE_SHIFTS["friction_2.3x_only"]),
    ("pushcube_gear_0.6x_only", "pushcube", SINGLE_FACTOR_PUSHCUBE_SHIFTS["gear_0.6x_only"]),
    ("pushcube_damping_3x_only", "pushcube", SINGLE_FACTOR_PUSHCUBE_SHIFTS["damping_3x_only"]),
)

ARMS: Tuple[str, ...] = (
    "B0_zeroshot",
    "A0_full",
    "A1_no_jepa_dyn",
    "A2_zero_expert_pure_jepa",
    "A2b_zero_expert_deadzone",
    "A3_no_stall_escape",
    "A4_no_stage2_ridge",
    "A5_pure_ridge_bc",
    "A6a_true_selfsup_jepa_ttt_cem",
    "A6b_true_selfsup_jepa_ttt_guarded",
    "A6c_sup_jepa_ttt",
)


# ---------------------------------------------------------------------------
# Strict Deduplication Contract (Ported from protocol_check.py)
# ---------------------------------------------------------------------------


def _record_key(ep: RoboticsEpisode) -> tuple:
    """Exact content key over all episode fields, including nested metadata."""
    def encode(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.dtype.str, value.shape, value.tobytes()
        if isinstance(value, dict):
            return tuple((k, encode(v)) for k, v in sorted(value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(map(encode, value))
        return value

    return tuple(encode(getattr(ep, f.name)) for f in fields(ep))


def verify_dedup_splits(
    train_eps: Sequence[RoboticsEpisode],
    support_eps: Sequence[RoboticsEpisode],
    eval_eps: Sequence[RoboticsEpisode],
) -> Dict[str, Any]:
    """Assert zero exact episode overlap and 100% unique navigation paths."""
    k_tr = set(map(_record_key, train_eps))
    k_su = set(map(_record_key, support_eps))
    k_ev = set(map(_record_key, eval_eps))

    ov_tr_su = len(k_tr & k_su)
    ov_tr_ev = len(k_tr & k_ev)
    ov_su_ev = len(k_su & k_ev)
    u_su = len({(e.nav_obs.tobytes(), e.nav_actions.tobytes()) for e in support_eps})
    u_ev = len({(e.nav_obs.tobytes(), e.nav_actions.tobytes()) for e in eval_eps})

    assert ov_tr_su == 0, f"Overlap train vs support: {ov_tr_su}"
    assert ov_tr_ev == 0, f"Overlap train vs eval: {ov_tr_ev}"
    assert ov_su_ev == 0, f"Overlap support vs eval: {ov_su_ev}"
    assert u_su == len(support_eps), f"Duplicate support paths: {u_su}/{len(support_eps)}"
    assert u_ev == len(eval_eps), f"Duplicate eval paths: {u_ev}/{len(eval_eps)}"

    return {
        "exact_overlap": int(ov_tr_su + ov_tr_ev + ov_su_ev),
        "unique_support_paths": int(u_su),
        "unique_eval_paths": int(u_ev),
        "expert_reached_support": float(np.mean([bool(e.meta.get("expert_reached", True)) for e in support_eps])),
        "expert_reached_eval": float(np.mean([bool(e.meta.get("expert_reached", True)) for e in eval_eps])),
    }


# ---------------------------------------------------------------------------
# Shared Nominal Source World Model Trainer (With Causal Off-Policy P_phi!)
# ---------------------------------------------------------------------------


def train_shared_nominal_world_model(
    train_eps: Sequence[RoboticsEpisode],
    env: Any,
    cfg: WorldModelConfig,
    *,
    seed: int,
    steps: int = 340,
    lr: float = 3e-3,
) -> Tuple[MQRJEPAWorldModel, Dict[str, float]]:
    """Train ONE shared nominal MQRJEPAWorldModel per (seed, env) with real-MuJoCo exploratory transitions.

    Including real-MuJoCo random exploratory transitions alongside expert trajectories ensures
    ``P_phi`` learns genuine off-policy action causality, giving BOTH ``sym_jepa_gat`` (A0/A2)
    and paper-faithful self-supervised ``JEPA-TTT`` (A6a/A6b) an unhandicapped forward model.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = MQRJEPAWorldModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=lr * 0.08)

    batch = collate_robotics_episodes(train_eps)
    nav_obs, nav_prev, nav_act, nav_next, nav_ep = _extract_nav_transitions(train_eps)
    n_nav = len(nav_obs)

    # Off-policy exploratory real-MuJoCo transitions for causal P_phi
    expl_np = collect_exploratory_physics_transitions(
        env, train_eps, n_random_per_ep=10, hold_steps=1, seed=int(seed) + 31
    )
    expl_o = torch.from_numpy(expl_np["obs"])
    expl_a = torch.from_numpy(expl_np["action"])
    expl_n = torch.from_numpy(expl_np["next_obs"])
    expl_ep = torch.from_numpy(expl_np["ep_idx"])
    n_expl = len(expl_o)

    rng = torch.Generator().manual_seed(int(seed) + 77)
    model.train()
    for _ in range(int(steps)):
        opt.zero_grad()
        roll = model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
        sub_n = min(256, n_nav)
        idx = torch.randint(0, n_nav, (sub_n,), generator=rng)
        o_sub, p_sub, a_sub, on_sub, ep_sub = nav_obs[idx], nav_prev[idx], nav_act[idx], nav_next[idx], nav_ep[idx]
        r_sub = roll["r_last"][ep_sub]

        loss, _ = model.training_loss(
            batch["obs_seq"],
            batch["goal_obs"],
            batch["prev_action"],
            batch["first_action"],
            batch["next_obs"],
            write_mask=batch["write_mask"],
            extra_trans=(o_sub, a_sub, on_sub, r_sub),
            precomputed_roll=roll,
        )

        # Dense along-trajectory INTACT goal + local intent + anti-copycat prev_action dropout
        _, z_sub = model.encode(o_sub)
        _, z_next_sub = model.encode(on_sub)
        _, z_g_sub = model.encode(batch["goal_obs"][ep_sub])
        keep = (torch.rand(len(idx), 1, generator=rng) > 0.35).to(dtype=p_sub.dtype)
        pa_in = keep * p_sub
        a_pred = model.act_direct(z_sub, r_sub, z_g_sub, pa_in)
        loss_nav = F.mse_loss(a_pred, a_sub)
        if cfg.use_local_intent and cfg.action_space == "continuous":
            a_local = model._apply_action_head(z_sub, r_sub, z_next_sub - z_sub, pa_in)
            loss_nav = loss_nav + 0.40 * F.mse_loss(a_local, a_sub)

        # Exploratory off-policy JEPA predictor supervision (crucial for causal A2 & A6!)
        e_idx = torch.randint(0, n_expl, (min(192, n_expl),), generator=rng)
        _, z_eo = model.encode(expl_o[e_idx])
        _, z_en = model.encode(expl_n[e_idx])
        r_e = roll["r_last"][expl_ep[e_idx]]
        loss_pred_expl = F.mse_loss(model.predict_next(z_eo, r_e, expl_a[e_idx]), z_en.detach())

        total = loss + 2.0 * loss_nav + 1.0 * loss_pred_expl
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        roll = model.rollout_memory(batch["obs_seq"], write_mask=batch["write_mask"])
        _, z_on = model.encode(nav_obs)
        _, z_nn = model.encode(nav_next)
        zp_on = model.predict_next(z_on, roll["r_last"][nav_ep], nav_act)
        on_r2 = 1.0 - float(F.mse_loss(zp_on, z_nn)) / max(float((z_nn - z_on).pow(2).mean()), 1e-6)
        _, z_eo = model.encode(expl_o)
        _, z_en = model.encode(expl_n)
        zp_ex = model.predict_next(z_eo, roll["r_last"][expl_ep], expl_a)
        ex_r2 = 1.0 - float(F.mse_loss(zp_ex, z_en)) / max(float((z_en - z_eo).pow(2).mean()), 1e-6)

    return model, {"on_policy_pred_r2": on_r2, "off_policy_pred_r2": ex_r2}


# ---------------------------------------------------------------------------
# Autonomous Unlabeled Target-Env Rollout Collector (K_expert = 0!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_unlabeled_target_rollouts(
    source_model: MQRJEPAWorldModel,
    target_env: Any,
    init_specs: Sequence[RoboticsEpisode],
    *,
    seed: int,
) -> Dict[str, Any]:
    """Collect K unlabeled autonomous trajectories in ``target_env`` with ZERO expert labels.

    Uses ONLY the frozen unadapted ``source_model`` plus exploratory action perturbations
    starting from the support episodes' initial physical states (strictly disjoint from eval).
    Returns 1-step and 2-step consecutive transitions ``(obs_t, act_t, obs_{t+1}, act_{t+1}, obs_{t+2})``
    plus episode-level obs_seq/write_mask/goal_obs.
    """
    source_model.eval()
    rng = np.random.default_rng(int(seed))
    ep_b = collate_robotics_episodes(init_specs)
    roll_m = source_model.rollout_memory(ep_b["obs_seq"], write_mask=ep_b["write_mask"])
    r_ep = roll_m["r_last"]
    _, zg_ep = source_model.encode(ep_b["goal_obs"])

    obs_l, act_l, nxt_l, ep_idx_l = [], [], [], []
    o0_2, a0_2, o1_2, a1_2, o2_2, ep_2 = [], [], [], [], [], []
    reached_base = []

    for i, ep in enumerate(init_specs):
        r_i = r_ep[i : i + 1]
        zg_i = zg_ep[i : i + 1]
        # Diverse autonomous exploration: 2 base-policy + Gaussian jitter, 2 mixed uniform exploration
        mix_uniform = (i % 2 == 1)

        if isinstance(target_env, MuJoCoReacherEnv):
            obs = target_env.reset(qpos=ep.init_qpos, qvel=ep.init_qvel, goal_xy=ep.goal_xy, regime=ep.regime)
        elif isinstance(target_env, MuJoCoPushCubeEnv):
            obs_goal = ep.meta.get("obs_goal_xy", ep.goal_xy)
            obs = target_env.reset(
                goal_xy=ep.goal_xy, obs_goal_xy=obs_goal, regime=ep.regime, qpos=ep.init_qpos, qvel=ep.init_qvel
            )
        else:
            raise TypeError(f"Unsupported env for P1 ablation: {type(target_env)}")

        traj_o = [obs.copy()]
        traj_a = []
        prev_a = np.zeros(source_model.cfg.action_dim, dtype=np.float32)
        ep_reached = False
        max_steps = int(target_env.cfg.max_steps)

        for t in range(max_steps):
            o_t = torch.from_numpy(obs).float().unsqueeze(0)
            pa_t = torch.from_numpy(prev_a).float().unsqueeze(0)
            _, z_t = source_model.encode(o_t)
            a_base = source_model.act_direct(z_t, r_i, zg_i, pa_t)[0].numpy()
            if mix_uniform:
                # Piecewise-held random exploration mixed with base policy for rich torque excitation
                if t % 3 == 0:
                    u_rand = rng.uniform(-1.0, 1.0, size=source_model.cfg.action_dim).astype(np.float32)
                a_exec = np.clip(0.35 * a_base + 0.65 * u_rand, -1.0, 1.0).astype(np.float32)
            else:
                noise = rng.normal(0.0, 0.30, size=source_model.cfg.action_dim).astype(np.float32)
                a_exec = np.clip(a_base + noise, -1.0, 1.0).astype(np.float32)

            obs_nxt, info = target_env.step_physics(a_exec)
            traj_a.append(a_exec.copy())
            traj_o.append(obs_nxt.copy())
            obs = obs_nxt
            prev_a = a_exec
            if info.get("reached", False):
                ep_reached = True

        reached_base.append(float(ep_reached))
        for t in range(len(traj_a)):
            obs_l.append(traj_o[t])
            act_l.append(traj_a[t])
            nxt_l.append(traj_o[t + 1])
            ep_idx_l.append(i)
            if t + 1 < len(traj_a):
                o0_2.append(traj_o[t])
                a0_2.append(traj_a[t])
                o1_2.append(traj_o[t + 1])
                a1_2.append(traj_a[t + 1])
                o2_2.append(traj_o[t + 2])
                ep_2.append(i)

    return {
        "r_ep": r_ep,
        "zg_ep": zg_ep,
        "obs": torch.from_numpy(np.stack(obs_l, axis=0)),
        "action": torch.from_numpy(np.stack(act_l, axis=0)),
        "next_obs": torch.from_numpy(np.stack(nxt_l, axis=0)),
        "ep_idx": torch.tensor(ep_idx_l, dtype=torch.long),
        "o0_2": torch.from_numpy(np.stack(o0_2, axis=0)),
        "a0_2": torch.from_numpy(np.stack(a0_2, axis=0)),
        "o1_2": torch.from_numpy(np.stack(o1_2, axis=0)),
        "a1_2": torch.from_numpy(np.stack(a1_2, axis=0)),
        "o2_2": torch.from_numpy(np.stack(o2_2, axis=0)),
        "ep_2": torch.tensor(ep_2, dtype=torch.long),
        "n_eps": len(init_specs),
        "unlabeled_explore_reach": float(np.mean(reached_base)),
    }


# ---------------------------------------------------------------------------
# Surgical Single-Variable Ablation Adapters (A0..A6)
# ---------------------------------------------------------------------------


def _eval_policy_builder(
    model: MQRJEPAWorldModel,
    env: Any,
    eval_eps: Sequence[RoboticsEpisode],
    make_pol_fn: Callable[[torch.Tensor, torch.Tensor, int], Callable[[np.ndarray, int, np.ndarray], np.ndarray]],
) -> Dict[str, float]:
    """Run real MuJoCo 3.3.7 closed-loop rollouts on all 24 eval episodes."""
    model.eval()
    b = collate_robotics_episodes(eval_eps)
    with torch.no_grad():
        r_ev = model.rollout_memory(b["obs_seq"], write_mask=b["write_mask"])["r_last"]
        _, zg_ev = model.encode(b["goal_obs"])

    succs, dists, colls = [], [], []
    for i, ep in enumerate(eval_eps):
        pol = make_pol_fn(r_ev[i : i + 1], zg_ev[i : i + 1], i)
        res = rollout_robotics_episode(env, ep, pol)
        coll = bool(res.get("hit_barrier", False) or res.get("hit_closed_gate", False))
        succs.append(float(bool(res["reached"]) and not coll))
        dists.append(float(res["final_dist"]))
        colls.append(float(coll))
    return {
        "success_rate": float(np.mean(succs)),
        "final_dist": float(np.mean(dists)),
        "collision_rate": float(np.mean(colls)),
    }


def _fit_sym_jepa_gat_ablated(
    model: MQRJEPAWorldModel,
    support_eps: Sequence[RoboticsEpisode],
    *,
    disable_jepa_dyn: bool = False,
    disable_stall_escape: bool = False,
    disable_stage2_ridge: bool = False,
) -> Tuple[PhysicsShiftAdapter, float]:
    """Exact single-variable ablation of ``sym_jepa_gat`` (A1 / A3 / A4)."""
    t0 = time.perf_counter()
    cfg = TransferConfig(physics_mode="sym_jepa_gat")
    if not disable_jepa_dyn and not disable_stage2_ridge:
        # Exact A0 or A3 (toggle stall escape only!)
        adapter = MQRJEPATransferAdapter(cfg).adapt_physics_shift(model, support_eps)
        if disable_stall_escape:
            adapter.use_stall_escape = False
        return adapter, (time.perf_counter() - t0) * 1000.0

    # Mirror MQRJEPATransferAdapter._fit_sym_jepa_gat identically with ONE ablation switch!
    dev = next(model.parameters()).device
    a_dim = model.cfg.action_dim
    n_ep = len(support_eps)
    eye32 = torch.eye(a_dim, device=dev, dtype=torch.float32)
    eye64 = torch.eye(a_dim, device=dev, dtype=torch.float64)
    model.eval()

    with torch.no_grad():
        ep_batch = collate_robotics_episodes(support_eps, device=dev)
        roll = model.rollout_memory(ep_batch["obs_seq"], write_mask=ep_batch["write_mask"])
        r_ep = roll["r_last"]
        _, z_goal_ep = model.encode(ep_batch["goal_obs"])

        obs_f, prev_f, act_f, next_f, ep_idx = _extract_nav_transitions(support_eps, device=dev)
        r_f, zg_f = r_ep[ep_idx], z_goal_ep[ep_idx]
        _, z_f = model.encode(obs_f)
        _, z_nf = model.encode(next_f)
        branch_diversity = float(r_ep.std(dim=0, unbiased=False).mean().item()) if n_ep >= 2 else 0.0
        has_multi_branch = (n_ep >= 2) and (branch_diversity > 1e-3)
        zero_pa = torch.zeros_like(prev_f)
        is_step0 = prev_f.abs().sum(dim=-1, keepdim=True) < 1e-8
        a_z, _, h_z = PhysicsShiftAdapter._base_raw_and_penultimate(
            model, z_f, r_f, zg_f, zero_pa, zero_r_in_h=(not has_multi_branch)
        )
        ones32 = torch.ones(len(obs_f), 1, device=dev, dtype=obs_f.dtype)
        y64 = act_f.to(dtype=torch.float64)
        z_var = (z_nf - z_f).pow(2).mean().clamp_min(1e-4)
        a_var = act_f.pow(2).mean().clamp_min(1e-3)

        if disable_jepa_dyn:
            cos_az = float(F.cosine_similarity(a_z, act_f, dim=-1).mean().item())
            signs_to_try = (1.0, -1.0) if cos_az < 0.35 else (1.0,)
        else:
            l_pos = float(F.mse_loss(model.predict_next(z_f, r_f, act_f), z_nf).item())
            l_neg = float(F.mse_loss(model.predict_next(z_f, r_f, -act_f), z_nf).item())
            cos_az = float(F.cosine_similarity(a_z, act_f, dim=-1).mean().item())
            signs_to_try = (1.0, -1.0) if (l_neg < l_pos * 1.35 or cos_az < 0.35) else (1.0,)

    n_steps = max(25, int(cfg.gat_steps))
    gat_lr = float(cfg.gat_lr)

    def _fit_group(tr_mask: torch.Tensor, gname: str) -> Tuple[torch.Tensor, torch.Tensor]:
        z_t, zn_t, r_t, zg_t = z_f[tr_mask], z_nf[tr_mask], r_f[tr_mask], zg_f[tr_mask]
        pa_t, y_t, s0_t = prev_f[tr_mask], act_f[tr_mask], is_step0[tr_mask]
        tgt_s = y_t.std(0, unbiased=False)
        tgt_n = y_t.norm(dim=-1).mean()

        if gname == "s0_id":
            return eye64.clone(), torch.zeros(a_dim, device=dev, dtype=torch.float64)

        if gname == "s1_iso":
            best_l, best_m = float("inf"), 1.0
            for sgn in signs_to_try:
                m_s = nn.Parameter(torch.tensor(sgn, device=dev, dtype=torch.float32))
                opt = torch.optim.Adam([m_s], lr=gat_lr)
                for _ in range(n_steps):
                    opt.zero_grad()
                    ms = m_s.clamp_min(0.20) if sgn > 0 else m_s.clamp_max(-0.20)
                    l_d = 0.0 if disable_jepa_dyn else (F.mse_loss(model.predict_next(z_t, r_t, (y_t * ms).clamp(-1.8, 1.8)), zn_t) / z_var)
                    pa_s = torch.where(s0_t, torch.zeros_like(pa_t), (pa_t * ms).clamp(-1.0, 1.0))
                    raw = model.act_direct(z_t, r_t, zg_t, pa_s) / ms
                    pred = raw.clamp(-1.0, 1.0) + 0.02 * (raw - raw.clamp(-1.0, 1.0))
                    l_i = F.mse_loss(pred, y_t) / a_var + 0.35 * F.mse_loss(pred.norm(dim=-1).mean(), tgt_n) / a_var
                    loss = 0.40 * l_d + l_i
                    loss.backward()
                    opt.step()
                lv = float(loss.detach().item())
                if lv < best_l:
                    ms_det = float((m_s.clamp_min(0.20) if sgn > 0 else m_s.clamp_max(-0.20)).detach().item())
                    best_l, best_m = lv, ms_det
            return float(best_m) * eye64, torch.zeros(a_dim, device=dev, dtype=torch.float64)

        if gname == "s2_diag":
            best_l = float("inf")
            best_md = (eye64.clone(), torch.zeros(a_dim, device=dev, dtype=torch.float64))
            for sgn in signs_to_try:
                mv = nn.Parameter(torch.full((a_dim,), sgn, device=dev, dtype=torch.float32))
                dv = nn.Parameter(torch.zeros(a_dim, device=dev, dtype=torch.float32))
                opt = torch.optim.Adam([mv, dv], lr=gat_lr * 0.9)
                for _ in range(n_steps):
                    opt.zero_grad()
                    ms = torch.where(mv >= 0, mv.clamp_min(0.25), mv.clamp_max(-0.25))
                    l_d = 0.0 if disable_jepa_dyn else (F.mse_loss(model.predict_next(z_t, r_t, (y_t * ms.unsqueeze(0) + dv.unsqueeze(0)).clamp(-1.8, 1.8)), zn_t) / z_var)
                    pa_s = torch.where(s0_t, torch.zeros_like(pa_t), (pa_t * ms.unsqueeze(0) + dv.unsqueeze(0)).clamp(-1.0, 1.0))
                    raw = (model.act_direct(z_t, r_t, zg_t, pa_s) - dv.unsqueeze(0)) / ms.unsqueeze(0)
                    pred = raw.clamp(-1.0, 1.0) + 0.02 * (raw - raw.clamp(-1.0, 1.0))
                    l_i = F.mse_loss(pred, y_t) / a_var + 0.25 * F.mse_loss(pred.std(0, unbiased=False), tgt_s) / a_var
                    loss = 0.45 * l_d + l_i + 2e-4 * (mv.pow(2).mean() + dv.pow(2).mean())
                    loss.backward()
                    opt.step()
                lv = float(loss.detach().item())
                if lv < best_l:
                    ms_det = torch.where(mv >= 0, mv.clamp_min(0.25), mv.clamp_max(-0.25)).detach().double()
                    best_l, best_md = lv, (torch.diag(ms_det), dv.detach().double().clone())
            return best_md

        w_im = 1.0 if disable_jepa_dyn else (0.05 if gname == "s3_gat_dyn" else 0.55)
        best_l = float("inf")
        best_md = (eye64.clone(), torch.zeros(a_dim, device=dev, dtype=torch.float64))
        for sgn in signs_to_try:
            mc = nn.Parameter(sgn * eye32.clone())
            dc = nn.Parameter(torch.zeros(a_dim, device=dev, dtype=torch.float32))
            opt = torch.optim.Adam([mc, dc], lr=gat_lr * 0.9)
            for _ in range(n_steps + 15):
                opt.zero_grad()
                l_d = 0.0 if disable_jepa_dyn else (F.mse_loss(model.predict_next(z_t, r_t, (y_t @ mc + dc).clamp(-1.8, 1.8)), zn_t) / z_var)
                pa_s = torch.where(s0_t, torch.zeros_like(pa_t), (pa_t @ mc + dc).clamp(-1.0, 1.0))
                m_inv = mc.T @ torch.linalg.inv(mc @ mc.T + 0.03 * eye32)
                raw = (model.act_direct(z_t, r_t, zg_t, pa_s) - dc.unsqueeze(0)) @ m_inv
                pred = raw.clamp(-1.0, 1.0) + 0.02 * (raw - raw.clamp(-1.0, 1.0))
                l_i = F.mse_loss(pred, y_t) / a_var + 0.20 * F.mse_loss(pred.std(0, unbiased=False), tgt_s) / a_var
                loss = l_d + w_im * l_i + 2e-4 * (mc.pow(2).mean() + dc.pow(2).mean())
                loss.backward()
                opt.step()
            lv = float(loss.detach().item())
            if lv < best_l:
                best_l, best_md = lv, (mc.detach().double().clone(), dc.detach().double().clone())
        return best_md

    def _inv_m(m64: torch.Tensor) -> torch.Tensor:
        return m64.T @ torch.linalg.inv(m64 @ m64.T + 0.03 * eye64)

    w_dyn_cv = 0.0 if disable_jepa_dyn else float(cfg.gat_dyn_cv_weight)
    w_im_cv = 1.0 if disable_jepa_dyn else float(cfg.gat_im_cv_weight)

    def _score_va(m64: torch.Tensor, d64: torch.Tensor, va_mask: torch.Tensor, pred_override: Optional[torch.Tensor] = None) -> float:
        with torch.no_grad():
            if w_dyn_cv > 0.0:
                ae = (y64[va_mask] @ m64 + d64.unsqueeze(0)).clamp(-1.8, 1.8).to(dtype=act_f.dtype)
                l_dyn = float(F.mse_loss(model.predict_next(z_f[va_mask], r_f[va_mask], ae), z_nf[va_mask]).item()) / float(z_var)
            else:
                l_dyn = 0.0
            if pred_override is None:
                m_inv = _inv_m(m64)
                pred = ((a_z[va_mask].double() - d64.unsqueeze(0)) @ m_inv).clamp(-1.0, 1.0)
            else:
                pred = pred_override
            l_im = float(((pred - y64[va_mask]) ** 2).mean().item()) / float(a_var)
            l_nm = float((pred.norm(dim=-1).mean() - y64[va_mask].norm(dim=-1).mean()).pow(2).item()) / float(a_var)
            return w_dyn_cv * l_dyn + w_im_cv * (l_im + 0.25 * l_nm)

    s1_groups = (
        ("s0_id", 1.00),
        ("s1_iso", 1.005),
        ("s2_diag", 1.022),
        ("s3_joint", 1.028),
    ) if disable_jepa_dyn else (
        ("s0_id", 1.00),
        ("s1_iso", 1.005),
        ("s2_diag", 1.022),
        ("s3_gat_dyn", 1.020),
        ("s3_joint", 1.028),
    )

    folds = []
    for h in range(n_ep):
        tr, va = ep_idx != h, ep_idx == h
        gmap = {gname: _fit_group(tr, gname) for gname, _ in s1_groups}
        folds.append((tr, va, gmap))

    best_cand = ("s1_iso", "none", 1e9, True)
    best_sc = float("inf")
    best_s1_name, best_s1_sc = "s1_iso", float("inf")
    for gname, occam in s1_groups:
        sc = float(np.mean([_score_va(gmap[gname][0], gmap[gname][1], va) for _, va, gmap in folds])) * occam
        if sc < best_s1_sc:
            best_s1_sc, best_s1_name = sc, gname
        if sc < best_sc:
            best_sc, best_cand = sc, (gname, "none", 1e9, True)

    if not disable_stage2_ridge:
        res_bases = list(dict.fromkeys([best_s1_name, "s0_id"]))
        res_specs = (("obs", 1.6, 1.055), ("penultimate", 0.8, 1.06), ("penultimate", 6.0, 1.055))
        with torch.no_grad():
            for bname in res_bases:
                for rkind, rval, occam in res_specs:
                    errs = []
                    for tr, va, gmap in folds:
                        mf, df = gmap[bname]
                        m_inv = _inv_m(mf)
                        a1_tr = ((a_z[tr].double() - df.unsqueeze(0)) @ m_inv).clamp(-1.0, 1.0)
                        a1_va = ((a_z[va].double() - df.unsqueeze(0)) @ m_inv).clamp(-1.0, 1.0)
                        if rkind == "obs":
                            p_tr = torch.cat([a_z[tr], obs_f[tr], ones32[tr]], dim=-1).double()
                            p_va = torch.cat([a_z[va], obs_f[va], ones32[va]], dim=-1).double()
                        else:
                            p_tr = torch.cat([a_z[tr], obs_f[tr], z_f[tr], zg_f[tr] - z_f[tr], h_z[tr], ones32[tr]], dim=-1).double()
                            p_va = torch.cat([a_z[va], obs_f[va], z_f[va], zg_f[va] - z_f[va], h_z[va], ones32[va]], dim=-1).double()
                        lam = torch.full((p_tr.shape[-1],), float(rval), device=dev, dtype=torch.float64)
                        lam[:a_dim] = min(float(rval), 0.4)
                        lam[-1] = min(float(rval) * 0.1, 0.08)
                        w_r = _solve_group_ridge(p_tr, y64[tr] - a1_tr, lam)
                        pred_va = (a1_va + p_va @ w_r).clamp(-1.0, 1.0)
                        errs.append(_score_va(mf, df, va, pred_override=pred_va))
                    sc = float(np.mean(errs)) * occam
                    if sc < best_sc:
                        best_sc, best_cand = sc, (bname, rkind, rval, False)

    gname_fin, rkind_fin, rval_fin, use_pb_fin = best_cand
    all_mask = torch.ones(len(obs_f), dtype=torch.bool, device=dev)
    m_fin, d_fin = _fit_group(all_mask, gname_fin)
    m_inv_fin = _inv_m(m_fin)

    with torch.no_grad():
        if use_pb_fin:
            pa_all = torch.where(
                is_step0,
                torch.zeros_like(prev_f),
                (prev_f.to(dtype=torch.float64) @ m_fin + d_fin.unsqueeze(0)).clamp(-1.0, 1.0).to(dtype=prev_f.dtype),
            )
            ab_all, _, h_all = PhysicsShiftAdapter._base_raw_and_penultimate(
                model, z_f, r_f, zg_f, pa_all, zero_r_in_h=(not has_multi_branch)
            )
        else:
            ab_all, h_all = a_z, h_z
        a1_all = ((ab_all.double() - d_fin.unsqueeze(0)) @ m_inv_fin).clamp(-1.0, 1.0)
        if rkind_fin == "none":
            w_res_fin = None
        else:
            if rkind_fin == "obs":
                p_all = torch.cat([ab_all, obs_f, ones32], dim=-1).double()
            else:
                p_all = torch.cat([ab_all, obs_f, z_f, zg_f - z_f, h_all, ones32], dim=-1).double()
            lam = torch.full((p_all.shape[-1],), float(rval_fin), device=dev, dtype=torch.float64)
            lam[:a_dim] = min(float(rval_fin), 0.4)
            lam[-1] = min(float(rval_fin) * 0.1, 0.08)
            w_res_fin = _solve_group_ridge(p_all, y64 - a1_all, lam)

    dummy_dim = model.cfg.action_dim + model.cfg.obs_dim + model.cfg.action_dim
    tier_map = {"s0_id": 0.0, "s1_iso": 1.0, "s2_diag": 2.0, "s3_gat_dyn": 3.0, "s3_joint": 3.5}
    adapter = PhysicsShiftAdapter(
        model=model,
        cfg=cfg,
        mode="sym_jepa_gat",
        w_act=w_res_fin,
        w_pred=None,
        feat_mean=torch.zeros(1, dummy_dim, device=dev),
        feat_std=torch.ones(1, dummy_dim, device=dev),
        rbf_centers=None,
        rbf_scale=cfg.rbf_gamma,
        use_pretanh=False,
        use_penultimate=(rkind_fin == "penultimate"),
        use_r_in_penultimate=has_multi_branch,
        lora_head=None,
        conj_use_pb=use_pb_fin,
        conj_res_kind=rkind_fin,
        gat_m=m_fin,
        gat_d=d_fin,
        gat_m_inv=m_inv_fin,
        use_stall_escape=(rkind_fin == "none") and (not disable_stall_escape),
        diag={"selected_tier_code": float(tier_map.get(gname_fin, 3.0) + (0.0 if rkind_fin == "none" else 10.0))},
    )
    return adapter, (time.perf_counter() - t0) * 1000.0


def _fit_a5_pure_ridge_bc(
    model: MQRJEPAWorldModel,
    support_eps: Sequence[RoboticsEpisode],
) -> Tuple[PhysicsShiftAdapter, float]:
    """A5: Pure state/base-action ridge BC residual (NO gauge M/d, NO P_phi, NO stall escape)."""
    t0 = time.perf_counter()
    cfg = TransferConfig(physics_mode="sym_jepa_gat")
    dev = next(model.parameters()).device
    a_dim = model.cfg.action_dim
    n_ep = len(support_eps)
    eye64 = torch.eye(a_dim, device=dev, dtype=torch.float64)
    zero_d = torch.zeros(a_dim, device=dev, dtype=torch.float64)
    model.eval()

    with torch.no_grad():
        ep_batch = collate_robotics_episodes(support_eps, device=dev)
        r_ep = model.rollout_memory(ep_batch["obs_seq"], write_mask=ep_batch["write_mask"])["r_last"]
        _, z_goal_ep = model.encode(ep_batch["goal_obs"])
        obs_f, prev_f, act_f, _, ep_idx = _extract_nav_transitions(support_eps, device=dev)
        r_f, zg_f = r_ep[ep_idx], z_goal_ep[ep_idx]
        _, z_f = model.encode(obs_f)
        branch_div = float(r_ep.std(dim=0, unbiased=False).mean().item()) if n_ep >= 2 else 0.0
        has_multi_branch = (n_ep >= 2) and (branch_div > 1e-3)
        a_z, _, h_z = PhysicsShiftAdapter._base_raw_and_penultimate(
            model, z_f, r_f, zg_f, torch.zeros_like(prev_f), zero_r_in_h=(not has_multi_branch)
        )
        ones32 = torch.ones(len(obs_f), 1, device=dev, dtype=obs_f.dtype)
        y64 = act_f.to(dtype=torch.float64)

        best_spec = ("obs", 1.6)
        best_err = float("inf")
        for rkind, rval in (("obs", 0.5), ("obs", 1.6), ("obs", 5.0), ("penultimate", 0.8), ("penultimate", 6.0)):
            errs = []
            for h in range(n_ep):
                tr, va = ep_idx != h, ep_idx == h
                if rkind == "obs":
                    p_tr = torch.cat([a_z[tr], obs_f[tr], ones32[tr]], dim=-1).double()
                    p_va = torch.cat([a_z[va], obs_f[va], ones32[va]], dim=-1).double()
                else:
                    p_tr = torch.cat([a_z[tr], obs_f[tr], z_f[tr], zg_f[tr] - z_f[tr], h_z[tr], ones32[tr]], dim=-1).double()
                    p_va = torch.cat([a_z[va], obs_f[va], z_f[va], zg_f[va] - z_f[va], h_z[va], ones32[va]], dim=-1).double()
                lam = torch.full((p_tr.shape[-1],), float(rval), device=dev, dtype=torch.float64)
                lam[:a_dim] = min(float(rval), 0.4)
                lam[-1] = min(float(rval) * 0.1, 0.08)
                w_r = _solve_group_ridge(p_tr, y64[tr] - a_z[tr].double(), lam)
                pred_va = (a_z[va].double() + p_va @ w_r).clamp(-1.0, 1.0)
                errs.append(float(((pred_va - y64[va]) ** 2).mean().item()))
            m_err = float(np.mean(errs))
            if m_err < best_err:
                best_err, best_spec = m_err, (rkind, rval)

        rkind_fin, rval_fin = best_spec
        if rkind_fin == "obs":
            p_all = torch.cat([a_z, obs_f, ones32], dim=-1).double()
        else:
            p_all = torch.cat([a_z, obs_f, z_f, zg_f - z_f, h_z, ones32], dim=-1).double()
        lam = torch.full((p_all.shape[-1],), float(rval_fin), device=dev, dtype=torch.float64)
        lam[:a_dim] = min(float(rval_fin), 0.4)
        lam[-1] = min(float(rval_fin) * 0.1, 0.08)
        w_res_fin = _solve_group_ridge(p_all, y64 - a_z.double(), lam)

    dummy_dim = model.cfg.action_dim + model.cfg.obs_dim + model.cfg.action_dim
    adapter = PhysicsShiftAdapter(
        model=model,
        cfg=cfg,
        mode="sym_jepa_gat",
        w_act=w_res_fin,
        w_pred=None,
        feat_mean=torch.zeros(1, dummy_dim, device=dev),
        feat_std=torch.ones(1, dummy_dim, device=dev),
        rbf_centers=None,
        rbf_scale=cfg.rbf_gamma,
        use_pretanh=False,
        use_penultimate=(rkind_fin == "penultimate"),
        use_r_in_penultimate=has_multi_branch,
        lora_head=None,
        conj_use_pb=False,
        conj_res_kind=rkind_fin,
        gat_m=eye64,
        gat_d=zero_d,
        gat_m_inv=eye64,
        use_stall_escape=False,
        diag={"selected_tier_code": 20.0 if rkind_fin == "obs" else 30.0},
    )
    return adapter, (time.perf_counter() - t0) * 1000.0


def _apply_deadzone(u: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Smooth differentiable Coulomb deadzone: zero below ||u|| <= tau, linear above."""
    u_norm = u.norm(dim=-1, keepdim=True).clamp_min(1e-5)
    eff_norm = F.softplus(10.0 * (u_norm - tau)) / 10.0
    return (u / u_norm) * eff_norm


def _fit_a2_zero_expert_jepa(
    model: MQRJEPAWorldModel,
    unlabeled: Dict[str, Any],
    *,
    allow_deadzone: bool = False,
) -> Tuple[Callable[[torch.Tensor, torch.Tensor, int], Callable[[np.ndarray, int, np.ndarray], np.ndarray]], float, Dict[str, Any]]:
    """A2 / A2b: ZERO-EXPERT (K_expert = 0) pure JEPA forward-dynamics gauge identification.

    Uses ONLY unlabeled autonomous exploration transitions ``(obs_t, act_t, obs_{t+1}, act_{t+1}, obs_{t+2})``
    collected in the shifted target env (zero expert actions, zero supervision). Fits ``(M, d)``
    (and optional Coulomb deadzone ``tau >= 0`` for A2b) purely via 1-step + 2-step frozen JEPA
    predictor loss ``P_phi``, selecting the symmetry subgroup via pure dynamics LOEO-CV!
    """
    t0 = time.perf_counter()
    model.eval()
    dev = next(model.parameters()).device
    a_dim = model.cfg.action_dim
    eye32 = torch.eye(a_dim, device=dev, dtype=torch.float32)
    n_ep = int(unlabeled["n_eps"])

    with torch.no_grad():
        r_ep = unlabeled["r_ep"]
        _, z_f = model.encode(unlabeled["obs"])
        _, z_nf = model.encode(unlabeled["next_obs"])
        act_f = unlabeled["action"]
        ep_idx = unlabeled["ep_idx"]
        r_f = r_ep[ep_idx]
        z_var = (z_nf - z_f).pow(2).mean().clamp_min(1e-4)

        # 2-step consecutive transitions for multi-step latent consistency
        _, z0_2 = model.encode(unlabeled["o0_2"])
        _, z2_2 = model.encode(unlabeled["o2_2"])
        a0_2, a1_2 = unlabeled["a0_2"], unlabeled["a1_2"]
        ep_2 = unlabeled["ep_2"]
        r_2 = r_ep[ep_2]
        z2_var = (z2_2 - z0_2).pow(2).mean().clamp_min(1e-4)

        l_pos = float(F.mse_loss(model.predict_next(z_f, r_f, act_f), z_nf).item())
        l_neg = float(F.mse_loss(model.predict_next(z_f, r_f, -act_f), z_nf).item())
        signs_to_try = (1.0, -1.0) if l_neg < l_pos * 1.4 else (1.0,)

    def _fit_sub(tr1: torch.Tensor, tr2: torch.Tensor, gname: str) -> Tuple[torch.Tensor, torch.Tensor, float]:
        z1, zn1, r1, a1 = z_f[tr1], z_nf[tr1], r_f[tr1], act_f[tr1]
        z20, z22, r20, a20, a21 = z0_2[tr2], z2_2[tr2], r_2[tr2], a0_2[tr2], a1_2[tr2]

        if gname == "s0_id":
            return eye32.clone(), torch.zeros(a_dim, device=dev), 0.0

        use_dz = gname.endswith("_dz")
        base_g = gname[:-3] if use_dz else gname
        best_l = float("inf")
        best_res = (eye32.clone(), torch.zeros(a_dim, device=dev), 0.0)

        for sgn in signs_to_try:
            params: List[nn.Parameter] = []
            if base_g == "s1_iso":
                m_s = nn.Parameter(torch.tensor(sgn, device=dev))
                params.append(m_s)
            elif base_g == "s2_diag":
                mv = nn.Parameter(torch.full((a_dim,), sgn, device=dev))
                dv = nn.Parameter(torch.zeros(a_dim, device=dev))
                params.extend([mv, dv])
            else:
                mc = nn.Parameter(sgn * eye32.clone())
                dc = nn.Parameter(torch.zeros(a_dim, device=dev))
                params.extend([mc, dc])
            if use_dz:
                raw_tau = nn.Parameter(torch.tensor(-1.5, device=dev))
                params.append(raw_tau)

            opt = torch.optim.Adam(params, lr=0.06)
            for _ in range(95):
                opt.zero_grad()
                if base_g == "s1_iso":
                    ms = m_s.clamp_min(0.20) if sgn > 0 else m_s.clamp_max(-0.20)
                    M_cur = ms * eye32
                    d_cur = torch.zeros(a_dim, device=dev)
                elif base_g == "s2_diag":
                    ms = torch.where(mv >= 0, mv.clamp_min(0.25), mv.clamp_max(-0.25))
                    M_cur = torch.diag(ms)
                    d_cur = dv
                else:
                    M_cur = mc
                    d_cur = dc

                tau_cur = 0.75 * torch.sigmoid(raw_tau) if use_dz else torch.tensor(0.0, device=dev)

                def _map_a(a_in: torch.Tensor) -> torch.Tensor:
                    u = a_in @ M_cur + d_cur
                    if use_dz:
                        u = _apply_deadzone(u, tau_cur)
                    return u.clamp(-1.8, 1.8)

                l1 = F.mse_loss(model.predict_next(z1, r1, _map_a(a1)), zn1) / z_var
                z_mid = model.predict_next(z20, r20, _map_a(a20))
                z_end = model.predict_next(z_mid, r20, _map_a(a21))
                l2 = F.mse_loss(z_end, z22) / z2_var
                reg = 3e-4 * (M_cur.pow(2).mean() + d_cur.pow(2).mean())
                loss = l1 + 0.55 * l2 + reg
                loss.backward()
                opt.step()

            lv = float(loss.detach().item())
            if lv < best_l:
                with torch.no_grad():
                    if base_g == "s1_iso":
                        ms = m_s.clamp_min(0.20) if sgn > 0 else m_s.clamp_max(-0.20)
                        M_det, d_det = (ms * eye32).detach().clone(), torch.zeros(a_dim, device=dev)
                    elif base_g == "s2_diag":
                        ms = torch.where(mv >= 0, mv.clamp_min(0.25), mv.clamp_max(-0.25))
                        M_det, d_det = torch.diag(ms.detach()), dv.detach().clone()
                    else:
                        M_det, d_det = mc.detach().clone(), dc.detach().clone()
                    tau_det = float((0.75 * torch.sigmoid(raw_tau)).detach().item()) if use_dz else 0.0
                    best_l, best_res = lv, (M_det, d_det, tau_det)
        return best_res

    def _eval_sub(M_f: torch.Tensor, d_f: torch.Tensor, tau_f: float, va1: torch.Tensor, va2: torch.Tensor) -> float:
        with torch.no_grad():
            tau_t = torch.tensor(tau_f, device=dev)
            def _map_a(a_in: torch.Tensor) -> torch.Tensor:
                u = a_in @ M_f + d_f
                if tau_f > 1e-6:
                    u = _apply_deadzone(u, tau_t)
                return u.clamp(-1.8, 1.8)
            l1 = float(F.mse_loss(model.predict_next(z_f[va1], r_f[va1], _map_a(act_f[va1])), z_nf[va1]).item()) / float(z_var)
            z_mid = model.predict_next(z0_2[va2], r_2[va2], _map_a(a0_2[va2]))
            z_end = model.predict_next(z_mid, r_2[va2], _map_a(a1_2[va2]))
            l2 = float(F.mse_loss(z_end, z2_2[va2]).item()) / float(z2_var)
            return l1 + 0.55 * l2

    cands: List[Tuple[str, float]] = [
        ("s0_id", 1.00),
        ("s1_iso", 1.005),
        ("s2_diag", 1.020),
        ("s3_full", 1.030),
    ]
    if allow_deadzone:
        cands.extend([
            ("s1_iso_dz", 1.015),
            ("s2_diag_dz", 1.030),
            ("s3_full_dz", 1.040),
        ])

    best_g, best_sc = "s0_id", float("inf")
    for gname, occam in cands:
        errs = []
        for h in range(n_ep):
            tr1, va1 = ep_idx != h, ep_idx == h
            tr2, va2 = ep_2 != h, ep_2 == h
            mf, df, tf = _fit_sub(tr1, tr2, gname)
            errs.append(_eval_sub(mf, df, tf, va1, va2))
        sc = float(np.mean(errs)) * occam
        if sc < best_sc:
            best_sc, best_g = sc, gname

    all1 = torch.ones(len(act_f), dtype=torch.bool, device=dev)
    all2 = torch.ones(len(a0_2), dtype=torch.bool, device=dev)
    M_fin, d_fin, tau_fin = _fit_sub(all1, all2, best_g)
    M_inv = M_fin.T @ torch.linalg.inv(M_fin @ M_fin.T + 0.04 * eye32)

    def make_pol(r_i: torch.Tensor, zg_i: torch.Tensor, _ep_i: int) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        tau_t = torch.tensor(tau_fin, device=dev)
        def pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                o_t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).to(dev).unsqueeze(0)
                _, z_t = model.encode(o_t)
                if step_idx == 0:
                    pa_s = torch.zeros(1, a_dim, device=dev)
                else:
                    pa_t = torch.from_numpy(np.asarray(prev_a_np, dtype=np.float32)).to(dev).unsqueeze(0)
                    u_pa = pa_t @ M_fin + d_fin
                    if tau_fin > 1e-6:
                        u_pa = _apply_deadzone(u_pa, tau_t)
                    pa_s = u_pa.clamp(-1.0, 1.0)
                a_nom = model.act_direct(z_t, r_i, zg_i, pa_s)
                if tau_fin > 1e-6:
                    a_n = a_nom.norm(dim=-1, keepdim=True)
                    a_eff_target = torch.where(
                        a_n > 0.05,
                        a_nom + tau_t * (a_nom / a_n.clamp_min(1e-5)),
                        a_nom,
                    )
                else:
                    a_eff_target = a_nom
                a_cmd = ((a_eff_target - d_fin) @ M_inv).clamp(-1.0, 1.0)
                return a_cmd[0].cpu().numpy().astype(np.float32)
        return pol

    adapt_ms = (time.perf_counter() - t0) * 1000.0
    return make_pol, adapt_ms, {
        "selected_group": best_g,
        "tau": float(tau_fin),
        "M_diag": [float(M_fin[i, i]) for i in range(a_dim)],
        "d": [float(d_fin[i]) for i in range(a_dim)],
    }


def _fit_a6_true_selfsup_jepa_ttt(
    source_model: MQRJEPAWorldModel,
    unlabeled: Dict[str, Any],
    *,
    steps: int = 80,
    lr: float = 5e-3,
    anchor_reg: float = 1e-3,
) -> Tuple[MQRJEPAWorldModel, float]:
    """A6a/A6b: Paper-faithful Self-Supervised JEPA-TTT (K_expert=0, adapt_actor=False!).

    Freezes encoder, projector, memory, AND action_operator; updates ONLY ``predictor``
    via self-supervised 1-step + 2-step latent prediction loss on unlabeled autonomous rollouts.
    """
    t0 = time.perf_counter()
    adapted = copy.deepcopy(source_model)
    for p in adapted.parameters():
        p.requires_grad_(False)
    trainable = []
    for p in adapted.predictor.parameters():
        p.requires_grad_(True)
        trainable.append(p)
    init_snap = [p.detach().clone() for p in trainable]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

    adapted.eval()
    adapted.predictor.train()
    with torch.no_grad():
        r_ep = unlabeled["r_ep"]
        _, z1 = adapted.encode(unlabeled["obs"])
        _, zn1 = adapted.encode(unlabeled["next_obs"])
        a1 = unlabeled["action"]
        r1 = r_ep[unlabeled["ep_idx"]]

        _, z20 = adapted.encode(unlabeled["o0_2"])
        _, z22 = adapted.encode(unlabeled["o2_2"])
        a20, a21 = unlabeled["a0_2"], unlabeled["a1_2"]
        r20 = r_ep[unlabeled["ep_2"]]

    for _ in range(steps):
        opt.zero_grad()
        l1 = F.mse_loss(adapted.predict_next(z1, r1, a1), zn1)
        z_mid = adapted.predict_next(z20, r20, a20)
        l2 = F.mse_loss(adapted.predict_next(z_mid, r20, a21), z22)
        reg = sum(((p - p0) ** 2).mean() for p, p0 in zip(trainable, init_snap))
        loss = l1 + 0.5 * l2 + anchor_reg * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()

    adapted.eval()
    return adapted, (time.perf_counter() - t0) * 1000.0


def _fit_a6c_sup_jepa_ttt(
    source_model: MQRJEPAWorldModel,
    support_eps: Sequence[RoboticsEpisode],
    *,
    steps: int = 60,
    lr: float = 5e-3,
    anchor_reg: float = 1e-3,
) -> Tuple[MQRJEPAWorldModel, float]:
    """A6c: Supervised JEPA-TTT (K=4 expert demos, adapt_actor=True, adapt_predictor=True)."""
    t0 = time.perf_counter()
    adapted = copy.deepcopy(source_model)
    for p in adapted.parameters():
        p.requires_grad_(False)
    trainable = []
    for mod in (adapted.predictor, adapted.action_operator):
        for p in mod.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    init_snap = [p.detach().clone() for p in trainable]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

    adapted.eval()
    adapted.predictor.train()
    adapted.action_operator.train()
    with torch.no_grad():
        ep_b = collate_robotics_episodes(support_eps)
        r_ep = adapted.rollout_memory(ep_b["obs_seq"], write_mask=ep_b["write_mask"])["r_last"]
        _, zg_ep = adapted.encode(ep_b["goal_obs"])
        obs_f, prev_f, act_f, next_f, ep_idx = _extract_nav_transitions(support_eps)
        _, z_f = adapted.encode(obs_f)
        _, z_nf = adapted.encode(next_f)
        r_f, zg_f = r_ep[ep_idx], zg_ep[ep_idx]

    for _ in range(steps):
        opt.zero_grad()
        l_p = F.mse_loss(adapted.predict_next(z_f, r_f, act_f), z_nf)
        a_g = adapted.act_direct(z_f, r_f, zg_f, prev_f)
        a_l = adapted._apply_action_head(z_f, r_f, z_nf - z_f, prev_f)
        l_a = 1.5 * F.mse_loss(a_g, act_f) + 0.25 * F.mse_loss(a_l, act_f)
        reg = sum(((p - p0) ** 2).mean() for p, p0 in zip(trainable, init_snap))
        loss = l_p + l_a + anchor_reg * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()

    adapted.eval()
    return adapted, (time.perf_counter() - t0) * 1000.0


def _make_cem_policy_builder(
    adapted: MQRJEPAWorldModel,
    *,
    seed: int,
    n_samples: int = 64,
    n_elites: int = 10,
    n_iters: int = 3,
    horizon: int = 3,
) -> Callable[[torch.Tensor, torch.Tensor, int], Callable[[np.ndarray, int, np.ndarray], np.ndarray]]:
    """Receding-horizon CEM planner using adapted self-supervised predictor ``P_phi``."""
    a_dim = adapted.cfg.action_dim

    def make_pol(r_i: torch.Tensor, zg_i: torch.Tensor, ep_i: int) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        state: Dict[str, Optional[torch.Tensor]] = {"mean": None}

        def pol(obs_np: np.ndarray, step_idx: int, _prev_a_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                o_t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).unsqueeze(0)
                _, z_t = adapted.encode(o_t)
                gen = torch.Generator().manual_seed(int(seed) + ep_i * 131 + step_idx)
                if state["mean"] is not None:
                    mean = torch.cat([state["mean"][:, 1:, :], state["mean"][:, -1:, :]], dim=1)
                else:
                    mean = torch.zeros(1, horizon, a_dim)
                std = torch.ones_like(mean) * 0.75
                z_rep = z_t.expand(n_samples, -1)
                r_rep = r_i.expand(n_samples, -1)
                zg_rep = zg_i.expand(n_samples, -1)
                best_act = mean[0, 0]
                for _ in range(n_iters):
                    noise = torch.randn(n_samples, horizon, a_dim, generator=gen)
                    cands = (mean + std * noise).clamp(-1.0, 1.0)
                    z_cur = z_rep
                    total_cost = torch.zeros(n_samples)
                    for h_s in range(horizon):
                        z_cur = adapted.predict_next(z_cur, r_rep, cands[:, h_s, :])
                        w = 1.0 if h_s == horizon - 1 else 0.25
                        total_cost = total_cost + w * ((z_cur - zg_rep) ** 2).sum(dim=-1)
                    elites = cands[torch.topk(total_cost, k=n_elites, largest=False).indices]
                    mean = elites.mean(dim=0, keepdim=True)
                    std = elites.std(dim=0, keepdim=True).clamp_min(0.05)
                    best_act = cands[total_cost.argmin(), 0]
                state["mean"] = mean
                return best_act.cpu().numpy().astype(np.float32)

        return pol

    return make_pol


def _make_guarded_ttt_policy_builder(
    adapted: MQRJEPAWorldModel,
    *,
    seed: int,
    n_candidates: int = 48,
    horizon: int = 2,
) -> Callable[[torch.Tensor, torch.Tensor, int], Callable[[np.ndarray, int, np.ndarray], np.ndarray]]:
    """Guarded planner using frozen actor + broad polarity/scale/random candidates scored by adapted P_phi."""
    a_dim = adapted.cfg.action_dim

    def make_pol(r_i: torch.Tensor, zg_i: torch.Tensor, ep_i: int) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        def pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                o_t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).unsqueeze(0)
                pa_t = torch.from_numpy(np.asarray(prev_a_np, dtype=np.float32)).unsqueeze(0)
                _, z_t = adapted.encode(o_t)
                gen = torch.Generator().manual_seed(int(seed) + ep_i * 197 + step_idx)
                a0 = adapted.act_direct(z_t, r_i, zg_i, pa_t)  # [1, A]
                # Structured + broad random candidates so adapted P_phi can rescue inverted/coupled/damped shifts
                c_list = [a0, -a0, (a0 * 1.5).clamp(-1, 1), (a0 * 0.5).clamp(-1, 1)]
                n_loc = (n_candidates - 4) // 2
                n_uni = n_candidates - 4 - n_loc
                c_list.append((a0 + torch.randn(n_loc, a_dim, generator=gen) * 0.45).clamp(-1.0, 1.0))
                c_list.append(torch.rand(n_uni, a_dim, generator=gen) * 2.0 - 1.0)
                cands = torch.cat(c_list, dim=0)  # [K, A]
                k = cands.shape[0]
                z_cur = adapted.predict_next(z_t.expand(k, -1), r_i.expand(k, -1), cands)
                cost = 0.25 * ((z_cur - zg_i.expand(k, -1)) ** 2).sum(dim=-1)
                if horizon >= 2:
                    # 2nd step: hold same candidate (consistent with adapted dynamics!)
                    z_cur2 = adapted.predict_next(z_cur, r_i.expand(k, -1), cands)
                    cost = cost + ((z_cur2 - zg_i.expand(k, -1)) ** 2).sum(dim=-1)
                return cands[cost.argmin()].cpu().numpy().astype(np.float32)

        return pol

    return make_pol


# ---------------------------------------------------------------------------
# Per-(Seed, Env) Worker
# ---------------------------------------------------------------------------


def _run_seed_env_worker(args: Tuple[int, str]) -> Dict[str, Any]:
    seed, env_kind = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    base = int(seed) * 10000

    if env_kind == "reacher":
        nom_cfg = ReacherConfig(mode="markov")
        nom_env = MuJoCoReacherEnv(nom_cfg)
        train_eps = generate_reacher_dataset(base + 11, N_TRAIN_SOURCE, nom_cfg)
        nom_eval_eps = generate_reacher_dataset(base + 12, N_EVAL, nom_cfg)
        wm_cfg = WorldModelConfig(
            obs_dim=14, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64,
            memory_kind="orthogonal_ring", projector_norm="layer", use_sadl=True,
        )
    else:
        nom_cfg = PushCubeConfig(mode="markov")
        nom_env = MuJoCoPushCubeEnv(nom_cfg)
        train_eps = generate_pushcube_dataset(base + 21, N_TRAIN_SOURCE, nom_cfg)
        nom_eval_eps = generate_pushcube_dataset(base + 22, N_EVAL, nom_cfg)
        wm_cfg = WorldModelConfig(
            obs_dim=16, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64,
            memory_kind="orthogonal_ring", projector_norm="layer", use_sadl=True,
        )

    source_model, src_diag = train_shared_nominal_world_model(
        train_eps, nom_env, wm_cfg, seed=base + (101 if env_kind == "reacher" else 201), steps=340, lr=3e-3
    )

    def _base_make_pol(r_i: torch.Tensor, zg_i: torch.Tensor, _ep_i: int):
        def pol(obs_np: np.ndarray, _step: int, prev_a_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                _, z_t = source_model.encode(torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).unsqueeze(0))
                pa_t = torch.from_numpy(np.asarray(prev_a_np, dtype=np.float32)).unsqueeze(0)
                return source_model.act_direct(z_t, r_i, zg_i, pa_t)[0].numpy().astype(np.float32)
        return pol

    nom_eval = _eval_policy_builder(source_model, nom_env, nom_eval_eps, _base_make_pol)
    before_sig = sum(float(p.detach().double().sum().item()) for p in source_model.parameters())

    env_scenarios = [sc for sc in SCENARIOS if sc[1] == env_kind]
    scenario_results: Dict[str, Any] = {}

    for s_idx, (sc_name, _, shift_kw) in enumerate(env_scenarios):
        if env_kind == "reacher":
            t_cfg = ReacherConfig(mode="markov", **shift_kw)
            t_env = MuJoCoReacherEnv(t_cfg)
            sup_eps = generate_reacher_dataset(base + 1000 + s_idx * 10 + 1, K_SUPPORT, t_cfg)
            ev_eps = generate_reacher_dataset(base + 1000 + s_idx * 10 + 2, N_EVAL, t_cfg)
        else:
            t_cfg = PushCubeConfig(mode="markov", **shift_kw)
            t_env = MuJoCoPushCubeEnv(t_cfg)
            sup_eps = generate_pushcube_dataset(base + 2000 + s_idx * 10 + 1, K_SUPPORT, t_cfg)
            ev_eps = generate_pushcube_dataset(base + 2000 + s_idx * 10 + 2, N_EVAL, t_cfg)

        dedup_info = verify_dedup_splits(train_eps, sup_eps, ev_eps)
        unlabeled = collect_unlabeled_target_rollouts(
            source_model, t_env, sup_eps, seed=base + 5000 + s_idx * 17
        )

        arm_out: Dict[str, Dict[str, Any]] = {}

        # B0: Zero-shot unadapted source
        arm_out["B0_zeroshot"] = {**_eval_policy_builder(source_model, t_env, ev_eps, _base_make_pol), "adapt_ms": 0.0}

        # A0: Full sym_jepa_gat
        ad0, ms0 = _fit_sym_jepa_gat_ablated(source_model, sup_eps)
        arm_out["A0_full"] = {
            **_eval_policy_builder(source_model, t_env, ev_eps, lambda r, zg, _: ad0.make_closed_loop_policy(r, zg)),
            "adapt_ms": ms0,
            "tier": float(ad0.diagnostics().get("selected_tier_code", -1.0)),
        }

        # A1: No JEPA forward dynamics (l_d=0 in fitting and CV)
        ad1, ms1 = _fit_sym_jepa_gat_ablated(source_model, sup_eps, disable_jepa_dyn=True)
        arm_out["A1_no_jepa_dyn"] = {
            **_eval_policy_builder(source_model, t_env, ev_eps, lambda r, zg, _: ad1.make_closed_loop_policy(r, zg)),
            "adapt_ms": ms1,
            "tier": float(ad1.diagnostics().get("selected_tier_code", -1.0)),
        }

        # A2: Zero-expert pure JEPA forward dynamics gauge (K_expert = 0)
        mp2, ms2, diag2 = _fit_a2_zero_expert_jepa(source_model, unlabeled, allow_deadzone=False)
        arm_out["A2_zero_expert_pure_jepa"] = {
            **_eval_policy_builder(source_model, t_env, ev_eps, mp2),
            "adapt_ms": ms2,
            "diag": diag2,
        }

        # A2b: Zero-expert pure JEPA + Coulomb deadzone gauge (K_expert = 0)
        mp2b, ms2b, diag2b = _fit_a2_zero_expert_jepa(source_model, unlabeled, allow_deadzone=True)
        arm_out["A2b_zero_expert_deadzone"] = {
            **_eval_policy_builder(source_model, t_env, ev_eps, mp2b),
            "adapt_ms": ms2b,
            "diag": diag2b,
        }

        # A3: No stall escape
        ad3, ms3 = _fit_sym_jepa_gat_ablated(source_model, sup_eps, disable_stall_escape=True)
        arm_out["A3_no_stall_escape"] = {
            **_eval_policy_builder(source_model, t_env, ev_eps, lambda r, zg, _: ad3.make_closed_loop_policy(r, zg)),
            "adapt_ms": ms3,
            "tier": float(ad3.diagnostics().get("selected_tier_code", -1.0)),
        }

        # A4: No Stage-2/3 ridge (Stage-1 gauge only)
        ad4, ms4 = _fit_sym_jepa_gat_ablated(source_model, sup_eps, disable_stage2_ridge=True)
        arm_out["A4_no_stage2_ridge"] = {
            **_eval_policy_builder(source_model, t_env, ev_eps, lambda r, zg, _: ad4.make_closed_loop_policy(r, zg)),
            "adapt_ms": ms4,
            "tier": float(ad4.diagnostics().get("selected_tier_code", -1.0)),
        }

        # A5: Pure ridge BC residual (no gauge, no P_phi)
        ad5, ms5 = _fit_a5_pure_ridge_bc(source_model, sup_eps)
        arm_out["A5_pure_ridge_bc"] = {
            **_eval_policy_builder(source_model, t_env, ev_eps, lambda r, zg, _: ad5.make_closed_loop_policy(r, zg)),
            "adapt_ms": ms5,
            "tier": float(ad5.diagnostics().get("selected_tier_code", -1.0)),
        }

        # A6a & A6b: Paper-faithful Self-Supervised JEPA-TTT (K_expert=0, adapt_actor=False) + CEM / Guarded
        ttt_ss, ms_ss = _fit_a6_true_selfsup_jepa_ttt(source_model, unlabeled)
        arm_out["A6a_true_selfsup_jepa_ttt_cem"] = {
            **_eval_policy_builder(ttt_ss, t_env, ev_eps, _make_cem_policy_builder(ttt_ss, seed=base + 7000 + s_idx)),
            "adapt_ms": ms_ss,
        }
        arm_out["A6b_true_selfsup_jepa_ttt_guarded"] = {
            **_eval_policy_builder(ttt_ss, t_env, ev_eps, _make_guarded_ttt_policy_builder(ttt_ss, seed=base + 7500 + s_idx)),
            "adapt_ms": ms_ss,
        }

        # A6c: Supervised JEPA-TTT (K=4, adapt_actor=True)
        ttt_sup, ms_sup = _fit_a6c_sup_jepa_ttt(source_model, sup_eps)
        def _sup_make_pol(r_i: torch.Tensor, zg_i: torch.Tensor, _ep_i: int):
            def pol(obs_np: np.ndarray, _step: int, prev_a_np: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    _, z_t = ttt_sup.encode(torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).unsqueeze(0))
                    pa_t = torch.from_numpy(np.asarray(prev_a_np, dtype=np.float32)).unsqueeze(0)
                    return ttt_sup.act_direct(z_t, r_i, zg_i, pa_t)[0].numpy().astype(np.float32)
            return pol

        arm_out["A6c_sup_jepa_ttt"] = {
            **_eval_policy_builder(ttt_sup, t_env, ev_eps, _sup_make_pol),
            "adapt_ms": ms_sup,
        }

        scenario_results[sc_name] = {
            "dedup": dedup_info,
            "unlabeled_explore_reach": unlabeled["unlabeled_explore_reach"],
            "arms": arm_out,
        }

    after_sig = sum(float(p.detach().double().sum().item()) for p in source_model.parameters())
    assert abs(before_sig - after_sig) < 1e-9, "Source model was mutated during P1 ablation!"

    return {
        "seed": int(seed),
        "env_kind": env_kind,
        "elapsed_s": time.perf_counter() - t0,
        "source_diag": {**src_diag, "nominal_eval_success": nom_eval["success_rate"]},
        "backbone_preserved": True,
        "scenarios": scenario_results,
    }


# ---------------------------------------------------------------------------
# Exact Seed-Clustered Statistics & Summary Builder
# ---------------------------------------------------------------------------


def _paired_seed_stats(a: Sequence[float], b: Sequence[float], seed: int = 0) -> Dict[str, float]:
    """Exact two-sided sign-flip permutation p-value (2^N flips) + 95% bootstrap CI on a - b."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    signs = np.array(list(product((-1.0, 1.0), repeat=n)), dtype=np.float64)
    obs = abs(float(diff.sum()))
    p_exact = float(np.mean(np.abs(signs @ diff) >= obs - 1e-12))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "mean_diff": float(diff.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "perm_p_two_sided": p_exact,
        "seed_wins": int(np.sum(diff > 1e-9)),
        "seed_ties": int(np.sum(np.abs(diff) <= 1e-9)),
        "seed_losses": int(np.sum(diff < -1e-9)),
    }


def main() -> int:
    t0 = time.perf_counter()
    jobs = [(s, env_kind) for s in SEEDS for env_kind in ("reacher", "pushcube")]
    with ProcessPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_run_seed_env_worker, jobs))

    by_seed_env = {(r["seed"], r["env_kind"]): r for r in results}

    summary: Dict[str, Any] = {}
    for sc_name, env_kind, shift_kw in SCENARIOS:
        per_arm_vals: Dict[str, List[float]] = {arm: [] for arm in ARMS}
        per_arm_ms: Dict[str, List[float]] = {arm: [] for arm in ARMS}
        per_arm_dist: Dict[str, List[float]] = {arm: [] for arm in ARMS}
        dedups = []
        a2_groups, a2b_groups, a2b_taus = [], [], []
        for s in SEEDS:
            rec = by_seed_env[(s, env_kind)]["scenarios"][sc_name]
            dedups.append(rec["dedup"])
            for arm in ARMS:
                per_arm_vals[arm].append(float(rec["arms"][arm]["success_rate"]))
                per_arm_ms[arm].append(float(rec["arms"][arm]["adapt_ms"]))
                per_arm_dist[arm].append(float(rec["arms"][arm]["final_dist"]))
            a2_groups.append(rec["arms"]["A2_zero_expert_pure_jepa"]["diag"]["selected_group"])
            a2b_groups.append(rec["arms"]["A2b_zero_expert_deadzone"]["diag"]["selected_group"])
            a2b_taus.append(rec["arms"]["A2b_zero_expert_deadzone"]["diag"]["tau"])

        arm_stats = {}
        for arm in ARMS:
            vals = np.asarray(per_arm_vals[arm], dtype=np.float64)
            arm_stats[arm] = {
                "success_mean": round(float(vals.mean()), 4),
                "success_std": round(float(vals.std(ddof=0)), 4),
                "per_seed": [round(float(v), 4) for v in vals],
                "final_dist_mean": round(float(np.mean(per_arm_dist[arm])), 4),
                "adapt_ms_mean": round(float(np.mean(per_arm_ms[arm])), 1),
            }

        paired_vs_a0 = {
            arm: _paired_seed_stats(per_arm_vals[arm], per_arm_vals["A0_full"], seed=100 + idx)
            for idx, arm in enumerate(ARMS)
            if arm != "A0_full"
        }
        paired_vs_b0 = {
            arm: _paired_seed_stats(per_arm_vals[arm], per_arm_vals["B0_zeroshot"], seed=200 + idx)
            for idx, arm in enumerate(ARMS)
            if arm != "B0_zeroshot"
        }
        summary[sc_name] = {
            "env": env_kind,
            "shift": shift_kw,
            "dedup_all_zero_overlap": all(d["exact_overlap"] == 0 for d in dedups),
            "expert_reached_eval_mean": round(float(np.mean([d["expert_reached_eval"] for d in dedups])), 4),
            "arms": arm_stats,
            "paired_vs_A0_full": paired_vs_a0,
            "paired_vs_B0_zeroshot": paired_vs_b0,
            "A2_selected_groups": a2_groups,
            "A2b_selected_groups": a2b_groups,
            "A2b_mean_tau": round(float(np.mean(a2b_taus)), 4),
        }

    # Aggregate macro summary across all 8 scenarios (6 independent seeds averaged over scenarios first!)
    macro_per_arm: Dict[str, List[float]] = {arm: [] for arm in ARMS}
    for s in SEEDS:
        for arm in ARMS:
            vals = [by_seed_env[(s, ek)]["scenarios"][sc]["arms"][arm]["success_rate"] for sc, ek, _ in SCENARIOS]
            macro_per_arm[arm].append(float(np.mean(vals)))

    macro_summary = {
        arm: {
            "mean_8shifts": round(float(np.mean(macro_per_arm[arm])), 4),
            "per_seed_8shifts": [round(v, 4) for v in macro_per_arm[arm]],
            "vs_A0_full": None if arm == "A0_full" else _paired_seed_stats(macro_per_arm[arm], macro_per_arm["A0_full"], seed=300),
            "vs_B0_zeroshot": None if arm == "B0_zeroshot" else _paired_seed_stats(macro_per_arm[arm], macro_per_arm["B0_zeroshot"], seed=400),
        }
        for arm in ARMS
    }

    source_summary = {}
    for env_kind in ("reacher", "pushcube"):
        diags = [by_seed_env[(s, env_kind)]["source_diag"] for s in SEEDS]
        source_summary[env_kind] = {
            k: round(float(np.mean([d[k] for d in diags])), 4) for k in diags[0]
        }

    report = {
        "mujoco_version": mujoco.__version__,
        "seeds": list(SEEDS),
        "n_train_source": N_TRAIN_SOURCE,
        "k_support": K_SUPPORT,
        "n_eval_per_seed": N_EVAL,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_backbones_preserved": all(r["backbone_preserved"] for r in results),
        "source_model_quality": source_summary,
        "macro_8shift_summary": macro_summary,
        "scenarios": summary,
    }

    out_path = Path("analysis/results/mqr_jepa_v2/p1_dynamics_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Concise stdout table
    print(f"\n=== P1 SURGICAL CAUSAL ABLATION (6 seeds x 24 eval, elapsed={report['elapsed_s']}s) ===")
    print("Source model quality:", source_summary)
    hdr = f"{'Scenario':28s} | " + " | ".join(f"{a[:9]:>9s}" for a in ARMS)
    print(hdr)
    print("-" * len(hdr))
    for sc_name, _, _ in SCENARIOS:
        row = f"{sc_name:28s} | " + " | ".join(
            f"{summary[sc_name]['arms'][a]['success_mean']:9.3f}" for a in ARMS
        )
        print(row)
    print("-" * len(hdr))
    print(f"{'MACRO_MEAN_8SHIFTS':28s} | " + " | ".join(f"{macro_summary[a]['mean_8shifts']:9.3f}" for a in ARMS))
    print(f"\nSaved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
