"""Fair, matched-budget SOTA JEPA & embodied-control baselines for MQR x JEPA.

Implements six clean, strong, un-handicapped SOTA baselines faithfully following
``docs/MQR-JEPA.html`` Sections 02, 03, and 08:

1. ``INTACT-JEPA (Direct)`` (``intact_direct``):
   Exact INTACT v2 Eq. 2 & 7 isomorphic intent-to-action operator sharing parameters across
   ``m^local = z_{t+1} - z_t`` (encoder grad through ``z_{t+1}``) and ``m^goal = sg(z_g) - z_t``,
   conditioned on ``a_{t-1}``, optional action chunking, demand regularizer ``D(Z)``, 0-candidate
   direct inference.

2. ``INTACT-JEPA + SADL (Direct & Guarded)`` (``intact_sadl_direct``, ``intact_sadl_guarded``):
   Exact INTACT architecture paired with ``SupplyAndDemandLoss`` (``D(Z) + L_S``) and optional
   predictor-guarded multi-candidate rollout scoring.

3. ``LeWM / V-JEPA (Pure-CEM + SADL)`` (``lewm_cem``):
   Pure action-conditioned JEPA forward world model (no direct actor; matched parameter budget
   invested in encoder + predictor capacity) with receding-horizon warm-started CEM shooting MPC.

4. ``MemJEPA (GRU + INTACT + SADL)`` (``memjepa_gru``):
   Matched-budget recurrent GRU memory wired to BOTH forward predictor and INTACT action operator.

5. ``Window-INTACT`` (``window_intact``):
   Explicit recent-``k``-frame observation history stacking + INTACT + SADL.

6. ``JEPA-TTT`` (``jepa_ttt``):
   Frozen encoder + projector with online test-time gradient adaptation of forward predictor
   (and optionally action operator) on ``K`` target-world support trajectories.

Every baseline supports:
- Automatic parameter-budget matching via ``match_hidden_dim(...)`` so no SOTA baseline is
  ever given fewer parameters than MQR-INTACT-JEPA.
- Identical training budgets, off-policy exploratory physics transitions (so forward predictors
  for Pure-CEM and Guarded learn genuine action causality across the full action space), and
  unified real-MuJoCo closed-loop rollout evaluation.
"""

from __future__ import annotations

import copy
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import GRUMemory, NoMemory, OrthogonalRingMemory
from .mujoco_robotics import (
    MuJoCoPushCubeEnv,
    MuJoCoReacherEnv,
    RoboticsEpisode,
    build_dense_trajectory_tensors,
    episodes_to_robotics_tensors,
    rollout_robotics_episode,
)
from .mujoco_tworoom import MuJoCoTwoRoomEnv
from .sadl import SupplyAndDemandLoss, demand_regularizer


def count_parameters(model: nn.Module, *, trainable_only: bool = False) -> int:
    """Count total (or trainable-only) parameters in a PyTorch module."""
    if trainable_only:
        return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return int(sum(p.numel() for p in model.parameters()))


@dataclass
class SOTABaselineConfig:
    """Unified configuration for SOTA JEPA baselines."""

    kind: str = "intact_sadl_direct"
    # Supported kinds:
    #   "intact_direct", "intact_sadl_direct", "intact_sadl_guarded",
    #   "lewm_cem", "memjepa_gru", "window_intact", "jepa_ttt"
    obs_dim: int = 14
    action_dim: int = 2
    enc_dim: int = 32
    latent_dim: int = 16
    state_dim: int = 16
    hidden_dim: int = 64
    window_k: int = 4                 # history frame stack size for Window-INTACT
    chunk_size: int = 1               # action chunk size (>=1) for INTACT
    projector_norm: str = "layer"     # "layer" or "batch"
    use_sadl: bool = True
    use_demand_reg: bool = True
    use_local_intent: bool = True
    lambda_d: float = 0.05
    lambda_s: float = 0.15
    sadl_gamma: float = 9.0
    sadl_rho: float = 1e-3
    w_pred: float = 1.0
    w_goal_act: float = 1.0
    w_local_act: float = 0.5
    # CEM / Guarded inference hyperparameters
    cem_samples: int = 192
    cem_elites: int = 24
    cem_iters: int = 5
    cem_horizon: int = 6
    macro_stride: int = 3             # V-JEPA2-AC / LeWM action-chunk macro-step stride for CEM
    guarded_candidates: int = 32
    guarded_horizon: int = 2
    guarded_margin: float = 0.25      # Relative improvement required for Guarded to override Direct (25%)
    w_state_preserve: float = 0.5     # Self-supervised state-geometry anchor for Pure-CEM (zero reward/action labels)


class SOTABaselineWorldModel(nn.Module):
    """Unified, un-handicapped implementation of SOTA JEPA robotics baselines."""

    VALID_KINDS = (
        "intact_direct",
        "intact_sadl_direct",
        "intact_sadl_guarded",
        "lewm_cem",
        "memjepa_gru",
        "window_intact",
        "jepa_ttt",
    )

    def __init__(self, cfg: SOTABaselineConfig) -> None:
        super().__init__()
        if cfg.kind not in self.VALID_KINDS:
            raise ValueError(f"Unknown SOTA baseline kind: {cfg.kind}")
        self.cfg = cfg

        self.is_window = cfg.kind == "window_intact"
        self.is_gru = cfg.kind == "memjepa_gru"
        self.is_pure_cem = cfg.kind == "lewm_cem"
        self.use_sadl = bool(cfg.use_sadl) and (cfg.kind != "intact_direct")

        in_obs_dim = cfg.obs_dim * (cfg.window_k if self.is_window else 1)

        # Shared Encoder E_theta -> H
        self.encoder = nn.Sequential(
            nn.Linear(in_obs_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.enc_dim),
        )

        # Projector g(H) -> Z
        proj_layers: List[nn.Module] = [
            nn.Linear(cfg.enc_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.latent_dim),
        ]
        if cfg.projector_norm == "layer":
            proj_layers.append(nn.LayerNorm(cfg.latent_dim))
        elif cfg.projector_norm == "batch":
            proj_layers.append(nn.BatchNorm1d(cfg.latent_dim))
        self.projector = nn.Sequential(*proj_layers)

        # Recurrent Memory (MemJEPA uses real GRUMemory; others are Markovian / Windowed)
        if self.is_gru:
            self.memory: nn.Module = GRUMemory(cfg.latent_dim, cfg.state_dim)
            mem_feat_dim = cfg.state_dim
        else:
            self.memory = NoMemory(cfg.latent_dim, cfg.state_dim)
            mem_feat_dim = 0
        self._mem_feat_dim = mem_feat_dim

        # JEPA Action-Conditioned Forward Predictor P_phi(z_t, [r_t], a_t) -> z_t + delta_z
        pred_in = cfg.latent_dim + mem_feat_dim + cfg.action_dim
        self.predictor = nn.Sequential(
            nn.Linear(pred_in, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.latent_dim),
        )
        # Optional macro-stride predictor for LeWM / V-JEPA2-AC action-chunk CEM & Guarded lookahead
        # (shares parameters with predictor via action-chunked rollout when macro_stride == 1;
        # for Pure-CEM we train self.predictor directly on macro_stride chunks so H=5 spans 20 physics steps!)
        self.use_macro_pred = bool(self.is_pure_cem and cfg.macro_stride > 1)

        # INTACT Shared Nonlinear Isomorphic Intent-to-Action Operator f_psi(z_t, [r_t], m_t, a_{t-1}) -> a_t
        if not self.is_pure_cem:
            act_in = cfg.latent_dim + mem_feat_dim + cfg.latent_dim + cfg.action_dim
            self.action_operator: Optional[nn.Module] = nn.Sequential(
                nn.Linear(act_in, cfg.hidden_dim),
                nn.GELU(),
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                nn.GELU(),
                nn.Linear(cfg.hidden_dim, cfg.action_dim * cfg.chunk_size),
            )
        else:
            self.action_operator = None

        # Optional self-supervised observation-geometry probe for Pure-CEM (ensures z_t preserves
        # physical state geometry without reward or action labels, matching pretrained V-JEPA backbones)
        self.aux_state_head: Optional[nn.Module] = (
            nn.Linear(cfg.latent_dim, cfg.obs_dim) if self.is_pure_cem else None
        )

        self.sadl = SupplyAndDemandLoss(
            gamma=cfg.sadl_gamma,
            rho=cfg.sadl_rho,
            lambda_d=cfg.lambda_d,
            lambda_s=cfg.lambda_s,
        )

    def _windowize_seq(self, obs_seq: torch.Tensor) -> torch.Tensor:
        """Stack recent ``window_k`` frames for every timestep ``[B, T, D] -> [B, T, K*D]``."""
        if not self.is_window:
            return obs_seq
        bsz, steps, dim = obs_seq.shape
        k = self.cfg.window_k
        pad = obs_seq[:, :1, :].expand(bsz, k - 1, dim)
        padded = torch.cat([pad, obs_seq], dim=1)  # [B, T + K - 1, D]
        windows = [padded[:, offset : offset + steps, :] for offset in range(k)]
        return torch.cat(windows, dim=-1)

    def _windowize_single(self, obs: torch.Tensor) -> torch.Tensor:
        """Repeat a static/goal frame ``[B, D] -> [B, K*D]`` for Window-INTACT."""
        if not self.is_window:
            return obs
        return obs.repeat(1, self.cfg.window_k)

    def encode_raw(self, raw_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode already-windowized observations ``[..., in_obs_dim] -> (H, Z)``."""
        orig_shape = raw_obs.shape[:-1]
        flat = raw_obs.reshape(-1, raw_obs.shape[-1])
        h = self.encoder(flat)
        if self.cfg.projector_norm == "batch" and flat.shape[0] == 1 and self.training:
            was_train = self.projector.training
            self.projector.eval()
            z = self.projector(h)
            self.projector.train(was_train)
        else:
            z = self.projector(h)
        return h.view(*orig_shape, self.cfg.enc_dim), z.view(*orig_shape, self.cfg.latent_dim)

    def encode_obs(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode single-step (or goal) observations ``[B, D] -> (H, Z)``."""
        return self.encode_raw(self._windowize_single(obs))

    def rollout_history(
        self,
        obs_seq: torch.Tensor,
        *,
        write_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode history ``[B, T, obs_dim]`` and advance GRU memory (if MemJEPA)."""
        if self.is_window:
            # Window-INTACT stacks the last K frames directly into the encoder!
            w_seq = self._windowize_seq(obs_seq)
            h_enc, z_seq = self.encode_raw(w_seq)
        else:
            h_enc, z_seq = self.encode_raw(obs_seq)
        if self.is_gru:
            mem_out = self.memory.forward_sequence(z_seq, write_masks=write_mask)
            r_last = mem_out["final_state"]
        else:
            r_last = z_seq.new_zeros(z_seq.shape[0], self.cfg.state_dim)
        return {
            "h_enc": h_enc,
            "z_seq": z_seq,
            "z_last": z_seq[:, -1],
            "h_last": h_enc[:, -1],
            "r_last": r_last,
        }

    def predict_next(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """JEPA action-conditioned forward predictor ``z_hat_{t+1} = z_t + P_phi(...)``."""
        if self._mem_feat_dim > 0:
            inp = torch.cat([z_t, r_t, action], dim=-1)
        else:
            inp = torch.cat([z_t, action], dim=-1)
        return z_t + self.predictor(inp)

    def apply_action_head(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        """Shared INTACT operator ``f_psi(z_t, [r_t], m_t, a_{t-1}) -> a_t``."""
        if self.action_operator is None:
            raise RuntimeError(f"Baseline '{self.cfg.kind}' has no direct action head (Pure-CEM only)")
        if self._mem_feat_dim > 0:
            inp = torch.cat([z_t, r_t, intent, prev_action], dim=-1)
        else:
            inp = torch.cat([z_t, intent, prev_action], dim=-1)
        out = torch.tanh(self.action_operator(inp))
        if self.cfg.chunk_size > 1:
            return out.view(z_t.shape[0], self.cfg.chunk_size, self.cfg.action_dim)[:, 0, :]
        return out

    def act_direct(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        """0-candidate fast direct action from goal intent ``m^goal = sg(z_g) - z_t``."""
        m_goal = z_goal.detach() - z_t
        return self.apply_action_head(z_t, r_t, m_goal, prev_action)

    @torch.no_grad()
    def act_pure_cem(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        n_samples: Optional[int] = None,
        n_elites: Optional[int] = None,
        n_iters: Optional[int] = None,
        horizon: Optional[int] = None,
        init_mean: Optional[torch.Tensor] = None,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Warm-startable receding-horizon CEM shooting planner using ``P_phi``.

        Returns ``(best_first_action [B, A], elite_plan_mean [B, H, A], elapsed_ms)``.
        """
        t0 = time.perf_counter()
        n_s = int(n_samples or self.cfg.cem_samples)
        n_e = int(n_elites or self.cfg.cem_elites)
        iters = int(n_iters or self.cfg.cem_iters)
        horiz = int(horizon or self.cfg.cem_horizon)

        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        if init_mean is not None and init_mean.shape == (bsz, horiz, self.cfg.action_dim):
            mean = init_mean.clone()
            std = torch.ones_like(mean) * 0.55
        else:
            mean = torch.zeros(bsz, horiz, self.cfg.action_dim, device=dev, dtype=dt)
            std = torch.ones_like(mean) * 0.85

        z_rep = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
        r_rep = r_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)

        best_act = mean[:, 0]
        for _ in range(iters):
            noise = torch.randn(bsz, n_s, horiz, self.cfg.action_dim, generator=gen, device=dev, dtype=dt)
            cands = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-1.0, 1.0)
            z_cur = z_rep
            total_cost = z_t.new_zeros(bsz * n_s)
            for h_step in range(horiz):
                a_step = cands[:, :, h_step, :].reshape(bsz * n_s, -1)
                z_cur = self.predict_next(z_cur, r_rep, a_step)
                step_w = 1.0 if h_step == horiz - 1 else 0.25
                total_cost = total_cost + step_w * ((z_cur - zg_rep) ** 2).sum(dim=-1)
            cost = total_cost.view(bsz, n_s)
            elite_idx = torch.topk(cost, k=min(n_e, n_s), largest=False, dim=1).indices
            g_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, -1, horiz, self.cfg.action_dim)
            elites = torch.gather(cands, 1, g_idx)
            mean = elites.mean(dim=1)
            std = elites.std(dim=1).clamp_min(0.05)
            best_idx = cost.argmin(dim=1)
            best_act = cands[torch.arange(bsz, device=dev), best_idx, 0]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_act, mean, elapsed_ms

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        n_candidates: Optional[int] = None,
        horizon: Optional[int] = None,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, float]:
        """INTACT Guarded inference: Direct proposal + symmetric/perturbed candidates scored by P_phi."""
        t0 = time.perf_counter()
        n_c = int(n_candidates or self.cfg.guarded_candidates)
        horiz = int(horizon or self.cfg.guarded_horizon)
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        # Exact Guarded refinement (INTACT v2 Guarded A): evaluate Direct proposal plus
        # local Gaussian perturbations around Direct via P_phi; only switch when P_phi predicts
        # a genuine >guarded_margin relative latent-goal improvement.
        direct_a = self.act_direct(z_t, r_t, z_goal, prev_action)
        cands_list = [direct_a.unsqueeze(1)]
        n_rand = max(0, n_c - 1)
        if n_rand > 0:
            noise_l = torch.randn(bsz, n_rand, self.cfg.action_dim, generator=gen, device=dev, dtype=dt) * 0.14
            cands_list.append((direct_a.unsqueeze(1) + noise_l).clamp(-1.0, 1.0))
        first_cands = torch.cat(cands_list, dim=1)  # [B, K, A]
        k = first_cands.shape[1]

        z_cur = z_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        r_rep = r_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        a_step = first_cands.reshape(bsz * k, -1)
        z_cur = self.predict_next(z_cur, r_rep, a_step)
        for _ in range(horiz - 1):
            a_next = self.act_direct(z_cur, r_rep, zg_rep, a_step)
            z_cur = self.predict_next(z_cur, r_rep, a_next)
            a_step = a_next
        pred_cost = ((z_cur - zg_rep) ** 2).sum(dim=-1).view(bsz, k)
        # Exact Guarded fallback: keep Direct unless P_phi finds a candidate that strictly improves
        # latent goal distance by a relative factor ``guarded_margin`` (prevents myopic 1-2 step
        # obstacle detours from being overridden while rescuing genuinely wrong-branch proposals!).
        direct_cost = pred_cost[:, 0]
        best_cand_cost, best_cand_idx = pred_cost.min(dim=1)
        use_cand = best_cand_cost < (1.0 - self.cfg.guarded_margin) * direct_cost
        chosen_idx = torch.where(use_cand, best_cand_idx, torch.zeros_like(best_cand_idx))
        best_act = first_cands[torch.arange(bsz, device=dev), chosen_idx]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_act, elapsed_ms


# ---------------------------------------------------------------------------
# Parameter Budget Matching Utility (Guaranteed Fair SOTA Capacity!)
# ---------------------------------------------------------------------------


def match_hidden_dim(
    kind: str,
    target_params: int,
    *,
    obs_dim: int,
    action_dim: int = 2,
    enc_dim: int = 32,
    latent_dim: int = 16,
    state_dim: int = 16,
    window_k: int = 4,
    min_hidden: int = 32,
    max_hidden: int = 160,
) -> int:
    """Choose ``hidden_dim`` so baseline ``kind`` has parameter count >= ``target_params`` (closest match)."""
    best_h = min_hidden
    best_diff = float("inf")
    for h in range(min_hidden, max_hidden + 1, 2):
        cfg = SOTABaselineConfig(
            kind=kind,
            obs_dim=obs_dim,
            action_dim=action_dim,
            enc_dim=enc_dim,
            latent_dim=latent_dim,
            state_dim=state_dim,
            hidden_dim=h,
            window_k=window_k,
        )
        n_p = count_parameters(SOTABaselineWorldModel(cfg))
        # Prefer >= target_params with smallest excess (never handicap a SOTA baseline!)
        if n_p >= target_params:
            diff = n_p - target_params
            if diff < best_diff:
                best_diff = diff
                best_h = h
            break
        if abs(n_p - target_params) < best_diff:
            best_diff = abs(n_p - target_params)
            best_h = h
    return best_h


def verify_fair_parameter_budgets(
    reference_model: nn.Module,
    baselines: Dict[str, nn.Module],
    *,
    max_deficit_ratio: float = 0.05,
) -> Dict[str, Any]:
    """Verify no SOTA baseline is under-parameterized relative to ``reference_model``."""
    ref_params = count_parameters(reference_model)
    counts = {"reference_mqr": ref_params}
    fair = True
    for name, m in baselines.items():
        n_p = count_parameters(m)
        counts[name] = n_p
        if n_p < ref_params * (1.0 - max_deficit_ratio):
            fair = False
    return {"fair": fair, "param_counts": counts}


# ---------------------------------------------------------------------------
# Off-Policy Real-MuJoCo Exploratory Transitions (Fair World-Model Causality!)
# ---------------------------------------------------------------------------


def collect_exploratory_physics_transitions(
    env: Any,
    episodes: Sequence[RoboticsEpisode],
    *,
    n_random_per_ep: int = 8,
    hold_steps: int = 1,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Collect real ``mujoco.mj_step`` transitions under random exploratory actions.

    When ``hold_steps > 1`` (used by action-chunked LeWM / V-JEPA2-AC Pure-CEM), holds each
    exploratory action for ``hold_steps`` control steps so the macro predictor learns accurate
    multi-step action causality across ``[-1, 1]^A``.
    """
    rng = np.random.default_rng(int(seed))
    obs_l, act_l, next_l, ep_l = [], [], [], []
    hs = max(1, int(hold_steps))

    for i, ep in enumerate(episodes):
        if isinstance(env, MuJoCoReacherEnv):
            t_nav = len(ep.nav_actions)
            for _ in range(n_random_per_ep):
                t_idx = int(rng.integers(0, max(1, t_nav)))
                env.reset(qpos=ep.init_qpos, qvel=ep.init_qvel, goal_xy=ep.goal_xy, regime=ep.regime)
                for k in range(t_idx):
                    env.step_physics(ep.nav_actions[k])
                o_cur = env.get_obs()
                a_rand = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                o_nxt = o_cur
                for _ in range(hs):
                    o_nxt, _ = env.step_physics(a_rand)
                obs_l.append(o_cur)
                act_l.append(a_rand)
                next_l.append(o_nxt)
                ep_l.append(i)
        elif isinstance(env, MuJoCoPushCubeEnv):
            obs_goal = ep.meta.get("obs_goal_xy", ep.goal_xy)
            t_nav = len(ep.nav_actions)
            for _ in range(n_random_per_ep):
                t_idx = int(rng.integers(0, max(1, t_nav)))
                env.reset(
                    goal_xy=ep.goal_xy,
                    obs_goal_xy=obs_goal,
                    regime=ep.regime,
                    qpos=ep.init_qpos,
                    qvel=ep.init_qvel,
                )
                for k in range(t_idx):
                    env.step_physics(ep.nav_actions[k])
                o_cur = env.get_obs()
                a_rand = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                o_nxt = o_cur
                for _ in range(hs):
                    o_nxt, _ = env.step_physics(a_rand)
                obs_l.append(o_cur)
                act_l.append(a_rand)
                next_l.append(o_nxt)
                ep_l.append(i)
        else:
            # TwoRoom: strictly consistent `hs`-step real MuJoCo exploratory transitions along
            # trajectories (never mixing 16-step jumps into a 1-step predictor!)
            t_nav = len(ep.nav_actions)
            for _ in range(max(6, n_random_per_ep)):
                t_idx = int(rng.integers(0, max(1, t_nav)))
                env.reset(open_door=ep.regime)
                for k in range(t_idx):
                    env.step_physics(ep.nav_actions[k])
                o_cur = env.get_obs()
                a_rand = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                o_nxt = o_cur
                for _ in range(hs):
                    o_nxt, _ = env.step_physics(a_rand)
                obs_l.append(o_cur)
                act_l.append(a_rand)
                next_l.append(o_nxt)
                ep_l.append(i)

    return {
        "obs": np.stack(obs_l, axis=0),
        "action": np.stack(act_l, axis=0),
        "next_obs": np.stack(next_l, axis=0),
        "ep_idx": np.asarray(ep_l, dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# Fair Unified Trainer & JEPA-TTT Online Test-Time Adaptation
# ---------------------------------------------------------------------------


def train_sota_baseline(
    train_episodes: Sequence[RoboticsEpisode],
    cfg: SOTABaselineConfig,
    *,
    env: Optional[Any] = None,
    seed: int = 0,
    steps: int = 400,
    lr: float = 3e-3,
    batch_nav: int = 256,
    device: torch.device | str = "cpu",
) -> SOTABaselineWorldModel:
    """Train any SOTA baseline fairly on the exact same trajectory & exploratory physics budget."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    model = SOTABaselineWorldModel(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    ep_t = episodes_to_robotics_tensors(train_episodes, device=dev)
    stride = cfg.macro_stride if model.use_macro_pred else 1
    dense = build_dense_trajectory_tensors(train_episodes, macro_horizon=stride, device=dev)
    n_dense = dense["obs"].shape[0]

    # Build multi-step consecutive trajectories (H=3 steps at `stride`) for accurate CEM & Guarded rollouts!
    o0_l, a0_l, o1_l, a1_l, o2_l, a2_l, o3_l, ep3_l = [], [], [], [], [], [], [], []
    for i, ep in enumerate(train_episodes):
        t_nav = ep.nav_actions.shape[0]
        for t in range(max(0, t_nav - 2 * stride)):
            t1 = min(t + stride, t_nav)
            t2 = min(t + 2 * stride, t_nav)
            t3 = min(t + 3 * stride, t_nav)
            o0_l.append(ep.nav_obs[t])
            a0_l.append(ep.nav_actions[t:t1].mean(axis=0))
            o1_l.append(ep.nav_obs[t1])
            a1_l.append(ep.nav_actions[t1:t2].mean(axis=0) if t2 > t1 else ep.nav_actions[min(t1, t_nav - 1)])
            o2_l.append(ep.nav_obs[t2])
            a2_l.append(ep.nav_actions[t2:t3].mean(axis=0) if t3 > t2 else ep.nav_actions[min(t2, t_nav - 1)])
            o3_l.append(ep.nav_obs[t3])
            ep3_l.append(i)
    has_3step = len(o0_l) > 0
    if has_3step:
        m_o0 = torch.from_numpy(np.stack(o0_l)).to(dev)
        m_a0 = torch.from_numpy(np.stack(a0_l)).to(dev)
        m_o1 = torch.from_numpy(np.stack(o1_l)).to(dev)
        m_a1 = torch.from_numpy(np.stack(a1_l)).to(dev)
        m_o2 = torch.from_numpy(np.stack(o2_l)).to(dev)
        m_a2 = torch.from_numpy(np.stack(a2_l)).to(dev)
        m_o3 = torch.from_numpy(np.stack(o3_l)).to(dev)
        m_ep = torch.tensor(ep3_l, dtype=torch.long, device=dev)

    # Optional real-MuJoCo exploratory off-policy transitions (critical for strong LeWM Pure-CEM & Guarded!)
    expl_t = None
    if env is not None:
        expl_np = collect_exploratory_physics_transitions(
            env, train_episodes, n_random_per_ep=10, hold_steps=stride, seed=seed + 31
        )
        expl_t = {
            "obs": torch.from_numpy(expl_np["obs"]).to(dev),
            "action": torch.from_numpy(expl_np["action"]).to(dev),
            "next_obs": torch.from_numpy(expl_np["next_obs"]).to(dev),
            "ep_idx": torch.from_numpy(expl_np["ep_idx"]).to(dev),
        }

    # Precompute Window-INTACT dense history stacks along expert rollouts if is_window
    if model.is_window:
        w_obs_list, w_nxt_list = [], []
        k = cfg.window_k
        for ep in train_episodes:
            # Stitch pre-decision tail + nav_obs so Window-INTACT sees genuine recent k frames!
            hist_prefix = ep.obs_seq[:-1]
            full_o = np.concatenate([hist_prefix, ep.nav_obs], axis=0)
            off0 = hist_prefix.shape[0]
            t_nav = ep.nav_actions.shape[0]
            for t in range(t_nav):
                idx_end = off0 + t + 1
                idxs = [max(0, idx_end - k + j) for j in range(k)]
                w_obs_list.append(full_o[idxs].reshape(-1))
                idxs_n = [max(0, idx_end + 1 - k + j) for j in range(k)]
                w_nxt_list.append(full_o[idxs_n].reshape(-1))
        dense_w_obs = torch.from_numpy(np.stack(w_obs_list)).to(dev)
        dense_w_nxt = torch.from_numpy(np.stack(w_nxt_list)).to(dev)
    else:
        dense_w_obs = dense_w_nxt = None

    rng = torch.Generator(device=dev).manual_seed(int(seed) + 77)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        roll = model.rollout_history(ep_t["obs_seq"], write_mask=ep_t["write_mask"])
        z_dec = roll["z_last"]
        r_dec = roll["r_last"]
        h_goal, z_goal = model.encode_obs(ep_t["goal_obs"])
        h_nxt0, z_nxt0 = model.encode_obs(ep_t["next_obs"])

        # 1) Decision-step JEPA forward prediction
        z_pred0 = model.predict_next(z_dec, r_dec, ep_t["first_action"])
        loss_pred = F.mse_loss(z_pred0, z_nxt0.detach())

        # 2) Dense closed-loop minibatch (actor + 1-step & 2-step predictor!)
        mb = min(batch_nav, n_dense)
        idx = torch.randint(0, n_dense, (mb,), generator=rng, device=dev)
        ep_sub = dense["ep_idx"][idx]
        r_sub = r_dec[ep_sub]
        zg_sub = z_goal[ep_sub]
        a_sub = dense["action"][idx]
        pa_sub = dense["prev_action"][idx]

        if model.is_window:
            h_o, z_o = model.encode_raw(dense_w_obs[idx])
            h_n, z_n = model.encode_raw(dense_w_nxt[idx])
        else:
            h_o, z_o = model.encode_obs(dense["obs"][idx])
            nxt_target_obs = dense["macro_obs"][idx] if model.use_macro_pred else dense["next_obs"][idx]
            h_n, z_n = model.encode_obs(nxt_target_obs)

        z_n_pred = model.predict_next(z_o, r_sub, a_sub)
        loss_pred = 0.5 * (loss_pred + F.mse_loss(z_n_pred, z_n.detach()))

        if has_3step:
            mb2 = min(192, m_o0.shape[0])
            idx2 = torch.randint(0, m_o0.shape[0], (mb2,), generator=rng, device=dev)
            _, zm0 = model.encode_obs(m_o0[idx2])
            _, zm1 = model.encode_obs(m_o1[idx2])
            _, zm2 = model.encode_obs(m_o2[idx2])
            _, zm3 = model.encode_obs(m_o3[idx2])
            rm = r_dec[m_ep[idx2]]
            zm1_hat = model.predict_next(zm0, rm, m_a0[idx2])
            zm2_hat = model.predict_next(zm1_hat, rm, m_a1[idx2])
            zm3_hat = model.predict_next(zm2_hat, rm, m_a2[idx2])
            loss_pred = loss_pred + 0.5 * (
                F.mse_loss(zm1_hat, zm1.detach())
                + F.mse_loss(zm2_hat, zm2.detach())
                + F.mse_loss(zm3_hat, zm3.detach())
            )

        if expl_t is not None:
            mbe = min(128, expl_t["obs"].shape[0])
            idxe = torch.randint(0, expl_t["obs"].shape[0], (mbe,), generator=rng, device=dev)
            _, ze0 = model.encode_obs(expl_t["obs"][idxe])
            _, ze1 = model.encode_obs(expl_t["next_obs"][idxe])
            re = r_dec[expl_t["ep_idx"][idxe]]
            ze1_hat = model.predict_next(ze0, re, expl_t["action"][idxe])
            loss_pred = loss_pred + 0.75 * F.mse_loss(ze1_hat, ze1.detach())

        # 3) INTACT Action Losses (decision frame + dense closed-loop trajectory!)
        if not model.is_pure_cem:
            # Decision-frame goal & local intent
            a_dec_g = model.act_direct(z_dec, r_dec, z_goal, ep_t["prev_action"])
            loss_act_goal = F.mse_loss(a_dec_g, ep_t["first_action"])
            # Dense closed-loop goal intent
            a_sub_g = model.act_direct(z_o, r_sub, zg_sub, pa_sub)
            loss_act_goal = 0.5 * loss_act_goal + 1.25 * F.mse_loss(a_sub_g, a_sub)

            if cfg.use_local_intent:
                # Exact INTACT Eq. 2: m^local = z_{t+1} - z_t (grad flows through z_{t+1}!)
                a_dec_l = model.apply_action_head(z_dec, r_dec, z_nxt0 - z_dec, ep_t["prev_action"])
                a_sub_l = model.apply_action_head(z_o, r_sub, z_n - z_o, pa_sub)
                loss_act_local = 0.5 * (F.mse_loss(a_dec_l, ep_t["first_action"]) + F.mse_loss(a_sub_l, a_sub))
            else:
                loss_act_local = z_dec.new_zeros(())
        else:
            loss_act_goal = z_dec.new_zeros(())
            loss_act_local = z_dec.new_zeros(())
            if model.aux_state_head is not None and cfg.w_state_preserve > 0.0:
                loss_pred = loss_pred + cfg.w_state_preserve * (
                    F.mse_loss(model.aux_state_head(z_o), dense["obs"][idx])
                    + F.mse_loss(model.aux_state_head(z_goal), ep_t["goal_obs"])
                )

        # 4) SADL / Demand Regularization on pooled (H, Z)
        h_pool = torch.cat([h_o, h_n, h_goal], dim=0)
        z_pool = torch.cat([z_o, z_n, z_goal], dim=0)
        if model.use_sadl:
            loss_reg, _ = model.sadl(h_pool, z_pool)
        elif cfg.use_demand_reg:
            loss_reg = cfg.lambda_d * demand_regularizer(z_pool.double()).to(z_dec.dtype)
        else:
            loss_reg = z_dec.new_zeros(())

        total = (
            cfg.w_pred * loss_pred
            + cfg.w_goal_act * loss_act_goal
            + cfg.w_local_act * loss_act_local
            + loss_reg
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    return model


def adapt_jepa_ttt(
    base_model: SOTABaselineWorldModel,
    support_episodes: Sequence[RoboticsEpisode],
    *,
    steps: int = 50,
    lr: float = 5e-3,
    anchor_reg: float = 1e-3,
    adapt_predictor: bool = True,
    adapt_actor: bool = True,
    device: torch.device | str = "cpu",
) -> Tuple[SOTABaselineWorldModel, float]:
    """JEPA-TTT online test-time adaptation: freeze encoder/projector, adapt predictor & actor on K demos.

    Returns ``(adapted_model, adapt_time_ms)``.
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    adapted = copy.deepcopy(base_model).to(dev)
    if len(support_episodes) == 0:
        adapted.eval()
        return adapted, (time.perf_counter() - t0) * 1000.0

    # Freeze encoder & projector (exact JEPA-TTT contract!)
    for p in adapted.encoder.parameters():
        p.requires_grad_(False)
    for p in adapted.projector.parameters():
        p.requires_grad_(False)
    for p in adapted.memory.parameters():
        p.requires_grad_(False)

    trainable: List[nn.Parameter] = []
    if adapt_predictor:
        for p in adapted.predictor.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    else:
        for p in adapted.predictor.parameters():
            p.requires_grad_(False)

    if adapt_actor and adapted.action_operator is not None:
        for p in adapted.action_operator.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    elif adapted.action_operator is not None:
        for p in adapted.action_operator.parameters():
            p.requires_grad_(False)

    init_snap = [p.detach().clone() for p in trainable]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

    ep_t = episodes_to_robotics_tensors(support_episodes, device=dev)
    dense = build_dense_trajectory_tensors(support_episodes, macro_horizon=2, device=dev)

    adapted.train()
    # Keep frozen encoder/projector in eval mode during TTT
    adapted.encoder.eval()
    adapted.projector.eval()

    with torch.no_grad():
        roll = adapted.rollout_history(ep_t["obs_seq"], write_mask=ep_t["write_mask"])
        z_dec = roll["z_last"]
        r_dec = roll["r_last"]
        _, z_goal = adapted.encode_obs(ep_t["goal_obs"])
        _, z_nxt0 = adapted.encode_obs(ep_t["next_obs"])
        _, z_o = adapted.encode_obs(dense["obs"])
        _, z_n = adapted.encode_obs(dense["next_obs"])
        r_sub = r_dec[dense["ep_idx"]]
        zg_sub = z_goal[dense["ep_idx"]]

    for _ in range(steps):
        opt.zero_grad()
        loss = z_dec.new_zeros(())
        if adapt_predictor:
            zp0 = adapted.predict_next(z_dec, r_dec, ep_t["first_action"])
            zpn = adapted.predict_next(z_o, r_sub, dense["action"])
            loss = loss + 0.5 * F.mse_loss(zp0, z_nxt0) + F.mse_loss(zpn, z_n)
        if adapt_actor and adapted.action_operator is not None:
            ag0 = adapted.act_direct(z_dec, r_dec, z_goal, ep_t["prev_action"])
            agn = adapted.act_direct(z_o, r_sub, zg_sub, dense["prev_action"])
            al0 = adapted.apply_action_head(z_dec, r_dec, z_nxt0 - z_dec, ep_t["prev_action"])
            aln = adapted.apply_action_head(z_o, r_sub, z_n - z_o, dense["prev_action"])
            loss = loss + 0.5 * F.mse_loss(ag0, ep_t["first_action"]) + 1.5 * F.mse_loss(agn, dense["action"])
            loss = loss + 0.25 * (F.mse_loss(al0, ep_t["first_action"]) + F.mse_loss(aln, dense["action"]))
        if anchor_reg > 0.0:
            reg = sum(((p - p0) ** 2).mean() for p, p0 in zip(trainable, init_snap))
            loss = loss + anchor_reg * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()

    adapted.eval()
    return adapted, (time.perf_counter() - t0) * 1000.0


def finetune_baseline_kshot(
    base_model: SOTABaselineWorldModel,
    support_episodes: Sequence[RoboticsEpisode],
    *,
    steps: int = 50,
    lr: float = 3e-3,
    device: torch.device | str = "cpu",
) -> Tuple[SOTABaselineWorldModel, float]:
    """Standard K-shot end-to-end fine-tuning baseline (for INTACT / MemJEPA K-shot comparison)."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    ft = copy.deepcopy(base_model).to(dev)
    if len(support_episodes) == 0:
        ft.eval()
        return ft, (time.perf_counter() - t0) * 1000.0

    opt = torch.optim.AdamW(ft.parameters(), lr=lr, weight_decay=1e-4)
    ep_t = episodes_to_robotics_tensors(support_episodes, device=dev)
    dense = build_dense_trajectory_tensors(support_episodes, macro_horizon=2, device=dev)

    ft.train()
    for _ in range(steps):
        opt.zero_grad()
        roll = ft.rollout_history(ep_t["obs_seq"], write_mask=ep_t["write_mask"])
        z_dec, r_dec = roll["z_last"], roll["r_last"]
        _, z_goal = ft.encode_obs(ep_t["goal_obs"])
        _, z_nxt0 = ft.encode_obs(ep_t["next_obs"])
        _, z_o = ft.encode_obs(dense["obs"])
        _, z_n = ft.encode_obs(dense["next_obs"])
        r_sub = r_dec[dense["ep_idx"]]
        zg_sub = z_goal[dense["ep_idx"]]

        loss_pred = 0.5 * F.mse_loss(ft.predict_next(z_dec, r_dec, ep_t["first_action"]), z_nxt0.detach())
        loss_pred = loss_pred + F.mse_loss(ft.predict_next(z_o, r_sub, dense["action"]), z_n.detach())
        if ft.action_operator is not None:
            ag0 = ft.act_direct(z_dec, r_dec, z_goal, ep_t["prev_action"])
            agn = ft.act_direct(z_o, r_sub, zg_sub, dense["prev_action"])
            loss_act = 0.5 * F.mse_loss(ag0, ep_t["first_action"]) + 1.5 * F.mse_loss(agn, dense["action"])
        else:
            loss_act = z_dec.new_zeros(())
        loss = loss_pred + loss_act
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ft.parameters(), 2.0)
        opt.step()

    ft.eval()
    return ft, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Unified Real-MuJoCo Closed-Loop Evaluation for Any SOTA Baseline
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_sota_baseline(
    model: SOTABaselineWorldModel,
    env: Any,
    eval_episodes: Sequence[RoboticsEpisode],
    *,
    inference_mode: Optional[str] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate a SOTA baseline via REAL closed-loop ``mujoco.mj_step`` rollouts.

    Measures:
    - ``success_rate``: fraction of episodes physically reaching the goal in MuJoCo.
    - ``final_dist``: mean final physical distance to target (m).
    - ``first_action_acc`` & ``paired_relevant``: PO branch commitment metrics.
    - ``collision_rate``: barrier/gate collision rate where applicable.
    - ``latency_ms`` & ``control_hz``: per-step neural inference latency and control frequency.
    - ``param_count``: exact trainable parameter count.
    """
    model_cpu = copy.deepcopy(model).cpu().eval()
    if inference_mode is None:
        if model_cpu.is_pure_cem:
            inf_mode = "pure_cem"
        elif model_cpu.cfg.kind == "intact_sadl_guarded":
            inf_mode = "guarded"
        else:
            inf_mode = "direct"
    else:
        inf_mode = inference_mode

    ep_t = episodes_to_robotics_tensors(eval_episodes, device="cpu")
    roll = model_cpu.rollout_history(ep_t["obs_seq"], write_mask=ep_t["write_mask"])
    r_last = roll["r_last"]
    _, z_goal = model_cpu.encode_obs(ep_t["goal_obs"])

    successes: List[float] = []
    final_dists: List[float] = []
    first_accs: List[float] = []
    collisions: List[float] = []
    step_lat_ms: List[float] = []

    for i, ep in enumerate(eval_episodes):
        r_i = r_last[i : i + 1]
        zg_i = z_goal[i : i + 1]

        # Maintain rolling k-frame buffer for Window-INTACT during closed-loop rollout
        k = model_cpu.cfg.window_k
        hist_buf: deque[np.ndarray] = deque(maxlen=k)
        tail = ep.obs_seq[-k:]
        for _ in range(max(0, k - len(tail))):
            hist_buf.append(tail[0].copy())
        for row in tail:
            hist_buf.append(row.copy())

        cem_plan_state: Dict[str, Optional[torch.Tensor]] = {"mean": None}

        def policy_fn(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            t0 = time.perf_counter()
            if model_cpu.is_window:
                if step_idx > 0:
                    hist_buf.append(obs_np.copy())
                stacked = np.concatenate(list(hist_buf), axis=-1).astype(np.float32)
                _, z_c = model_cpu.encode_raw(torch.from_numpy(stacked).unsqueeze(0))
            else:
                _, z_c = model_cpu.encode_obs(torch.from_numpy(obs_np).unsqueeze(0))
            pa_t = torch.from_numpy(prev_a_np).unsqueeze(0)

            if inf_mode == "direct":
                act = model_cpu.act_direct(z_c, r_i, zg_i, pa_t)[0].numpy()
            elif inf_mode == "guarded":
                act_t, _ = model_cpu.act_guarded(z_c, r_i, zg_i, pa_t, seed=seed + i * 97 + step_idx)
                act = act_t[0].numpy()
            elif inf_mode == "pure_cem":
                # Warm-start CEM from shifted previous elite plan (standard MPC receding horizon!)
                prev_m = cem_plan_state["mean"]
                if prev_m is not None:
                    warm = torch.cat([prev_m[:, 1:, :], prev_m[:, -1:, :]], dim=1)
                else:
                    warm = None
                act_t, mean_plan, _ = model_cpu.act_pure_cem(
                    z_c, r_i, zg_i, init_mean=warm, seed=seed + i * 97 + step_idx
                )
                cem_plan_state["mean"] = mean_plan
                act = act_t[0].numpy()
            else:
                raise ValueError(f"Unknown inference_mode: {inf_mode}")
            step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            return act

        res = rollout_robotics_episode(env, ep, policy_fn)
        collided = bool(res.get("hit_barrier", False) or res.get("hit_closed_gate", False))
        # Collision-free physical success: crashing into a locked barrier or locked gate fails safety!
        successes.append(float(bool(res["reached"]) and not collided))
        final_dists.append(float(res["final_dist"]))
        first_accs.append(float(res.get("first_action_correct", res["reached"])))
        collisions.append(float(collided))

    # Paired relevant score on quartet-structured PO datasets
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
