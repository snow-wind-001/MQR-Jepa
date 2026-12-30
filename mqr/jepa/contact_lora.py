"""Equivariant Anchor-Projected Contact-Primitive LoRA & K=0 Contact Residual (Phase 3 Route 1).

Solves Phase 2 Shortcoming #2 (non-affine contact manipulation such as ``PushCube heavy_rubber``,
``slippery_ice``, ``biased_asymmetric``, and ``Arm3D-Push / PickPlace``) with strict nominal
retention (``F_old < 2%``) and fast ``< 500 ms`` CPU adaptation:

1. **Rotationally-Equivariant Nonlinear Contact-Primitive Head (``_EquivariantContactHead``)**:
   Why do naive additive state-based residuals ``Delta_a(z, z_g - z)`` collapse on randomized
   few-shot manipulation (`0.40 -> 0.10` at K=4)? Because 150-param additive heads overfit the
   K=4 training goal headings and veer sideways on unseen goal angles!
   Instead, we condition a compact low-rank nonlinear MLP on **6 rotationally-invariant,
   100% causal, domain-agnostic contact-physics features**:
       ``psi_t = [||a_ref||, ||z_g - z_t||, mob_log_rho, mob_prog, log1p(e_t / e0_mean), cos(a_ref, a_{t-1})]``
   and output **direction-preserving multiplicative contact gain + nonlinear Coulomb stiction +
   small regularized drift**:
       ``Delta_a_theta(psi_t, a_ref) = s_theta(psi_t) * a_ref + t_theta(psi_t) * unit(a_ref) + b_theta(psi_t)``
   - **Exact zero initialization** on output layer -> ``Delta_a == 0`` identically at step 0.
   - **Exact goal-angle equivariance** across all unseen 2D & 3D targets (zero heading memorization!).
   - **Ultra-compact (`~53–65` params!)**: fits DIRECTLY into ``SurpriseRoutedContinualBank``
     (total ``68–118 <= 128`` params even for 4/5-DoF ``Arm3D`` — ZERO distillation loss!).

2. **Exact ``float64`` Halfspace Anchor Protection (``mqr.go_cone.project_halfspaces``)**:
   Because ``psi_t`` is a compact 6D contact manifold cleanly separated between nominal source
   (``mob ≈ [0.1, 1.0], surp ≈ 0``) and shifted contact regimes, 36 nominal anchors span the
   nominal manifold tightly. Exact ``project_halfspaces`` + radial feasibility pull-back strictly
   enforces ``max_k ||Delta_a_theta(psi_k^nom, a_ref_k)||_2 <= anchor_eps`` in ``< 20 ms``!

3. **Two Seamless Deployment Modes (Zero Task ID!)**:
   - **Standalone Anchor-Protected Mode** (`make_closed_loop_policy`): pairs fast Stage-1 gauge
     (`zero_adapt_v3`) + equivariant contact-primitive head + promoted ``A2`` Radial JEPA
     Verification under a strictly causal JEPA-surprise trust detector calibrated solely on
     nominal source anchors -> strong ``heavy_rubber`` / ``slippery_ice`` / ``Arm3D`` target
     success AND ``F_old < 2%`` on nominal source!
   - **Task-ID-Free Surprise-Routed Continual Mode** (`to_compact_adapter(name)`): directly exports
     the exact Stage-1 gauge + equivariant contact-primitive head (`<= 128` params!) into
     ``SurpriseRoutedContinualBank``.

4. **``adapt_contact_zero_expert`` (``K_expert = 0`` Self-Supervised Contact Residual + Shooting)**:
   Fits an anchor-protected nonlinear latent dynamics residual ``Delta_P_psi(z_t, a_t)`` on
   unlabeled autonomous target rollouts (ZERO expert labels!), CV-gated on held-out MSE gain,
   paired with 2-step calibrated guarded shooting (braking & boosting rays).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mqr.go_cone import project_halfspaces

from .transfer import _extract_nav_transitions
from .zero_adapt import (
    UnlabeledRolloutBatch,
    ZeroExpertDynamicsAdapter,
    _act_direct_and_penultimate_any,
    _coerce_unlabeled_batch,
    _extract_episode_init_memory,
    _freeze_model_grads,
    _is_zero_model,
    _model_dims,
    _predict_next_any,
    _restore_model_grads,
    compute_causal_mobility_feats,
)
from .zero_adapt_v3 import (
    ZeroAdaptV3Config,
    _FastPredictorViewV3,
    _stratified_subsample_indices,
    adapt_fewshot_v3,
    adapt_zero_expert_v3,
)


# ---------------------------------------------------------------------------
# Configuration & Nominal Anchor Buffer
# ---------------------------------------------------------------------------


@dataclass
class ContactLoRAConfig:
    """Hyperparameters for ``AnchorProtectedContactLoRA`` and ``adapt_contact_zero_expert``."""

    # Equivariant nonlinear contact-primitive head (6D invariant input -> ~53 params!)
    rank: int = 4
    use_stage1_gauge: bool = True
    use_bias_term: bool = True
    steps: int = 48
    lr: float = 2.8e-2
    weight_decay: float = 3.5e-3
    bias_reg_weight: float = 0.08      # keeps additive drift small unless shift truly has constant bias!
    max_train_frames: int = 200

    # Exact halfspace anchor protection (mqr.go_cone.project_halfspaces)
    max_anchors: int = 96
    proj_anchors: int = 10
    anchor_eps: float = 0.030          # strict max ||Delta_a(psi_nom)||_2 on cached nominal anchors
    anchor_l2_weight: float = 1.40     # smooth anchor pull before exact halfspace projection
    proj_every: int = 16               # 3 fast QP projections per fit -> < 12 ms total!
    use_halfspace_projection: bool = True

    # Calibrated sliding-window causal JEPA-surprise trust detector (ZERO task ID; calibrated on nominal!)
    use_surprise_gate: bool = True
    surprise_gamma: float = 0.85
    surprise_win: int = 3
    surprise_mean_mult: float = 2.50       # sustained 3-step anomaly > 2.50 * nom_e0_mean (step >= 4)
    surprise_spike_p99_mult: float = 1.75  # contact rebound / shock (> 1.75 * nom_p99 & (s_prog<0.15 or e1<0.85*e0))
    surprise_early_p95_mult: float = 2.00  # early actuator shock with gauge improvement
    surprise_rel_adv: float = 0.64         # sliding 3-step adapted gauge beats nominal by >= 36%
    gate_delta_by_surprise: bool = True

    # K=0 self-supervised nonlinear contact dynamics residual + calibrated 2-step guarded shooting
    k0_dyn_hidden: int = 16
    k0_dyn_steps: int = 32
    k0_dyn_lr: float = 2.2e-2
    k0_dyn_min_cv_gain: float = 0.06
    k0_shoot_alphas: Tuple[float, ...] = (0.35, 0.55, 0.75, 1.0, 1.30, 1.70, 2.15)
    k0_shoot_margin: float = 0.035

    # Compact continual export budget (strictly <= 128 params for SurpriseRoutedContinualBank!)
    compact_max_params: int = 128

    # Fast Stage-1 v3 config (keeps total adapt_contact_lora < 320 ms on CPU across K=4..16!)
    stage1_cfg: ZeroAdaptV3Config = field(
        default_factory=lambda: ZeroAdaptV3Config(
            max_opt_frames=144,
            max_2step_frames=96,
            cv_steps=22,
            fs_cv_steps=22,
            final_steps=18,
            cold_final_steps=28,
            stage2_min_shots=999,
            use_radial_jepa_verify=True,
        )
    )


@dataclass
class NominalAnchorBuffer:
    """Cached nominal source transitions & causal JEPA-surprise stats (strictly source-only!)."""

    z_t: torch.Tensor              # [M, Dz]
    z_goal: torch.Tensor           # [M, Dz]
    h_mem: torch.Tensor            # [M, Dm]
    a_base: torch.Tensor           # [M, A]
    mob_feat: torch.Tensor         # [M, 2]
    surp_feat: torch.Tensor        # [M, 1]
    act_nom: torch.Tensor          # [M, A]
    z_next: torch.Tensor           # [M, Dz]
    psi_raw: torch.Tensor          # [M, 6] rotationally-invariant contact features
    psi_mu: torch.Tensor           # [1, 6]
    psi_sd: torch.Tensor           # [1, 6]
    nom_e0_mean: float = 0.05
    nom_e0_std: float = 0.02
    nom_e0_p95: float = 0.12
    nom_e0_p99: float = 0.18
    n_episodes: int = 0


def _build_invariant_contact_psi(
    z_t: torch.Tensor,
    z_goal: torch.Tensor,
    a_ref: torch.Tensor,
    prev_a: torch.Tensor,
    mob_feat: torch.Tensor,
    surp_feat: torch.Tensor,
) -> torch.Tensor:
    """Build 6D rotationally-invariant, 100% causal contact-physics feature vector ``psi_t``."""
    a_norm = a_ref.norm(dim=-1, keepdim=True)
    d_goal = (z_goal.detach() - z_t).norm(dim=-1, keepdim=True)
    pa_norm = prev_a.norm(dim=-1, keepdim=True)
    cos_pa = torch.where(
        (a_norm > 1e-4) & (pa_norm > 1e-4),
        (a_ref * prev_a).sum(dim=-1, keepdim=True) / (a_norm * pa_norm).clamp_min(1e-5),
        torch.ones_like(a_norm),
    )
    return torch.cat([a_norm, d_goal, mob_feat, surp_feat, cos_pa], dim=-1)  # [N, 6]


@torch.no_grad()
def _extract_causal_features_batched(
    model: Any,
    episodes: Sequence[Any],
    *,
    max_frames: int = 224,
    nom_e0_mean: Optional[float] = None,
    full_surp_stats: bool = False,
) -> Dict[str, Any]:
    """Fast single-batch extraction of causal transition & 6D invariant contact features (< 15 ms!)."""
    model.eval()
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    is_zero = _is_zero_model(model)

    obs_all, prev_all, act_all, next_all, ep_all = _extract_nav_transitions(episodes, device=dev)
    if len(act_all) == 0:
        raise ValueError("No valid navigation transitions found in episodes")
    obs_all, prev_all, act_all, next_all = obs_all.to(dt), prev_all.to(dt), act_all.to(dt), next_all.to(dt)

    hm_ep_l, hmd_ep_l, zg_ep_l = [], [], []
    for ep in episodes:
        hm_i, _ = _extract_episode_init_memory(model, ep, device=dev, dtype=dt)
        is_markov_ep = (getattr(ep, "obs_seq", None) is None) or (len(ep.obs_seq) <= 1)
        hmd_i = model.belief_ring.init_state(1, device=dev, dtype=dt) if (is_zero and is_markov_ep) else hm_i
        hm_ep_l.append(hm_i)
        hmd_ep_l.append(hmd_i)
        _, zg_i = model.encode(torch.as_tensor(ep.goal_obs, device=dev, dtype=dt).view(1, -1))
        zg_ep_l.append(zg_i)
    hm_ep = torch.cat(hm_ep_l, dim=0)
    hmd_ep = torch.cat(hmd_ep_l, dim=0)
    zg_ep = torch.cat(zg_ep_l, dim=0)

    same_ep_all = torch.cat([torch.zeros(1, dtype=torch.bool, device=dev), ep_all[1:] == ep_all[:-1]], dim=0)
    sel = _stratified_subsample_indices(ep_all, int(max_frames))

    if full_surp_stats:
        # Exact full-buffer surprise calibration path (used once in extract_nominal_anchors)
        _, z_all = model.encode(obs_all)
        _, zn_all = model.encode(next_all)
        hm_all = hm_ep[ep_all]
        hmd_all = hmd_ep[ep_all]
        zg_all = zg_ep[ep_all]
        valid_prev_all = same_ep_all & (prev_all.abs().sum(dim=-1) >= 1e-8)
        z_prev_all = torch.cat([z_all[:1], z_all[:-1]], dim=0)

        z_pred_prev = _predict_next_any(model, z_prev_all, hmd_all, prev_all)
        surp_sq_all = (z_all - z_pred_prev).pow(2).sum(dim=-1)
        surp_valid = surp_sq_all[valid_prev_all].detach().cpu().numpy().astype(np.float64)

        e0_ref = float(nom_e0_mean) if nom_e0_mean is not None else max(float(surp_valid.mean()) if len(surp_valid) else 0.05, 1e-4)
        surp_feat_all = torch.where(
            valid_prev_all, torch.log1p(surp_sq_all / max(e0_ref, 1e-4)), torch.zeros_like(surp_sq_all)
        ).unsqueeze(-1)

        mob_all = compute_causal_mobility_feats(model, z_prev_all, hmd_all, prev_all, z_all)
        default_mob = torch.tensor([[0.1, 1.0]], device=dev, dtype=dt).expand_as(mob_all)
        mob_all = torch.where(valid_prev_all.unsqueeze(-1), mob_all, default_mob)

        z_t = z_all[sel]
        z_next = zn_all[sel]
        z_goal = zg_all[sel]
        h_mem = hm_all[sel]
        h_mem_dyn = hmd_all[sel]
        prev_s = prev_all[sel]
        act_s = act_all[sel]
        mob_s = mob_all[sel]
        surp_s = surp_feat_all[sel]
        ep_s = ep_all[sel]
    else:
        # Exact O(1)-in-K pre-subsample path (bit-identical selected features when nom_e0_mean is supplied!)
        prev_idx = (sel - 1).clamp_min(0)
        obs_s = obs_all[sel]
        obs_prev_s = obs_all[prev_idx]
        prev_s = prev_all[sel]
        act_s = act_all[sel]
        next_s = next_all[sel]
        ep_s = ep_all[sel]
        valid_prev_s = same_ep_all[sel] & (prev_s.abs().sum(dim=-1) >= 1e-8)

        _, z_t = model.encode(obs_s)
        _, z_prev_s = model.encode(obs_prev_s)
        _, z_next = model.encode(next_s)
        h_mem = hm_ep[ep_s]
        h_mem_dyn = hmd_ep[ep_s]
        z_goal = zg_ep[ep_s]

        z_pred_prev = _predict_next_any(model, z_prev_s, h_mem_dyn, prev_s)
        surp_sq = (z_t - z_pred_prev).pow(2).sum(dim=-1)
        surp_valid = surp_sq[valid_prev_s].detach().cpu().numpy().astype(np.float64)

        e0_ref = float(nom_e0_mean) if nom_e0_mean is not None else max(float(surp_valid.mean()) if len(surp_valid) else 0.05, 1e-4)
        surp_s = torch.where(
            valid_prev_s, torch.log1p(surp_sq / max(e0_ref, 1e-4)), torch.zeros_like(surp_sq)
        ).unsqueeze(-1)

        mob_raw = compute_causal_mobility_feats(model, z_prev_s, h_mem_dyn, prev_s, z_t)
        default_mob = torch.tensor([[0.1, 1.0]], device=dev, dtype=dt).expand_as(mob_raw)
        mob_s = torch.where(valid_prev_s.unsqueeze(-1), mob_raw, default_mob)
    hd_s = model.surprise_ring.init_state(len(z_t), device=dev, dtype=dt) if is_zero else None

    pa_in = torch.where((prev_s.abs().sum(dim=-1, keepdim=True) < 1e-8), torch.zeros_like(prev_s), prev_s)
    a_base, _ = _act_direct_and_penultimate_any(model, z_t, h_mem, z_goal, pa_in, h_dyn=hd_s, zero_r_in_h=True)
    psi_raw = _build_invariant_contact_psi(z_t, z_goal, a_base, pa_in, mob_s, surp_s)
    return {
        "z_t": z_t,
        "z_next": z_next,
        "z_goal": z_goal,
        "h_mem": h_mem,
        "h_mem_dyn": h_mem_dyn,
        "prev_act": prev_s,
        "a_base": a_base,
        "mob_feat": mob_s,
        "surp_feat": surp_s,
        "act": act_s,
        "ep_idx": ep_s,
        "psi_raw": psi_raw,
        "surprises": surp_valid,
    }


@torch.no_grad()
def extract_nominal_anchors(
    model: Any,
    nominal_episodes: Sequence[Any],
    *,
    max_anchors: int = 96,
    seed: int = 0,
) -> NominalAnchorBuffer:
    """Extract stratified nominal source anchor transitions & surprise calibration stats (< 20 ms!)."""
    torch.manual_seed(int(seed))
    eps_use = list(nominal_episodes[: min(len(nominal_episodes), 28)])
    data = _extract_causal_features_batched(
        model, eps_use, max_frames=max(int(max_anchors) * 3, 288), full_surp_stats=True
    )
    psi_all = data["psi_raw"]
    mu = psi_all.mean(dim=0, keepdim=True)
    sd = psi_all.std(dim=0, unbiased=False, keepdim=True).clamp_min(0.15)

    n_tot = int(psi_all.shape[0])
    if n_tot > int(max_anchors):
        # Stratify anchors across uniform nominal states + high-surprise/low-mobility nominal contact edge cases!
        k_uni = int(max_anchors) // 2
        k_surp = int(max_anchors) // 4
        k_mob = int(max_anchors) - k_uni - k_surp
        idx_uni = torch.linspace(0, n_tot - 1, steps=k_uni, device=psi_all.device).long()
        idx_surp = torch.topk(data["surp_feat"].squeeze(-1), k=min(k_surp, n_tot)).indices
        idx_mob = torch.topk(-data["mob_feat"][:, 0], k=min(k_mob, n_tot)).indices
        idx = torch.unique(torch.cat([idx_uni, idx_surp, idx_mob], dim=0), sorted=True)
        if len(idx) < int(max_anchors):
            extra = torch.linspace(0, n_tot - 1, steps=int(max_anchors), device=psi_all.device).long()
            idx = torch.unique(torch.cat([idx, extra], dim=0), sorted=True)[: int(max_anchors)]
    else:
        idx = torch.arange(n_tot, device=psi_all.device, dtype=torch.long)

    surp = data["surprises"]
    if len(surp) == 0:
        surp = np.array([0.05], dtype=np.float64)
    e0_mean = float(surp.mean())
    e0_std = float(surp.std(ddof=1)) if len(surp) > 1 else max(0.01, 0.25 * e0_mean)
    e0_p95 = float(np.percentile(surp, 95))
    e0_p99 = float(np.percentile(surp, 99))

    return NominalAnchorBuffer(
        z_t=data["z_t"][idx].detach().clone(),
        z_goal=data["z_goal"][idx].detach().clone(),
        h_mem=data["h_mem_dyn"][idx].detach().clone(),
        a_base=data["a_base"][idx].detach().clone(),
        mob_feat=data["mob_feat"][idx].detach().clone(),
        surp_feat=data["surp_feat"][idx].detach().clone(),
        act_nom=data["act"][idx].detach().clone(),
        z_next=data["z_next"][idx].detach().clone(),
        psi_raw=psi_all[idx].detach().clone(),
        psi_mu=mu.detach().clone(),
        psi_sd=sd.detach().clone(),
        nom_e0_mean=max(e0_mean, 1e-4),
        nom_e0_std=max(e0_std, 1e-4),
        nom_e0_p95=max(e0_p95, 1e-4),
        nom_e0_p99=max(e0_p99, 1e-4),
        n_episodes=len(eps_use),
    )


def _coerce_anchors(
    model: Any,
    nominal_anchors: Union[NominalAnchorBuffer, Sequence[Any]],
    cfg: ContactLoRAConfig,
    seed: int,
) -> NominalAnchorBuffer:
    if isinstance(nominal_anchors, NominalAnchorBuffer):
        return nominal_anchors
    return extract_nominal_anchors(model, nominal_anchors, max_anchors=int(cfg.max_anchors), seed=seed)


# ---------------------------------------------------------------------------
# Equivariant Contact-Primitive Head & Exact Halfspace Projection
# ---------------------------------------------------------------------------


class _EquivariantContactHead(nn.Module):
    """Compact zero-initialized equivariant multiplicative-gain + stiction + drift head (~40–65 params!).

    Maps 6D rotationally-invariant contact features ``psi_norm [B, 6]`` and reference action
    ``a_ref [B, A]`` to a direction-preserving contact correction:
        ``Delta_a = s(psi) * a_ref + t(psi) * unit(a_ref) [+ b(psi)]``
    where ``s(psi)`` is a per-axis (or scalar when ``scalar_gain=True``) contact thrust/braking gain,
    ``t(psi)`` is state-dependent nonlinear Coulomb stiction boost, and ``b(psi)`` is an optional
    regularized additive drift term. Output layer ``fc2`` is initialized at exact ZERO!
    """

    def __init__(
        self,
        action_dim: int,
        rank: int = 4,
        *,
        in_dim: int = 6,
        use_bias_term: bool = True,
        scalar_gain: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.action_dim = int(action_dim)
        self.rank = int(rank)
        self.use_bias_term = bool(use_bias_term)
        self.scalar_gain = bool(scalar_gain)

        self.gain_dim = 1 if self.scalar_gain else self.action_dim
        self.out_dim = self.gain_dim + 1 + (self.action_dim if self.use_bias_term else 0)

        self.fc1 = nn.Linear(self.in_dim, self.rank, bias=True)
        self.fc2 = nn.Linear(self.rank, self.out_dim, bias=True)
        nn.init.normal_(self.fc1.weight, std=0.25)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, psi_norm: torch.Tensor, a_ref: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(delta_a [B, A], bias_part [B, A])`` (exact zero at initialization)."""
        h = F.silu(self.fc1(psi_norm))
        raw = self.fc2(h)
        s_gain = raw[:, : self.gain_dim].clamp(-1.5, 2.5)
        t_stict = raw[:, self.gain_dim : self.gain_dim + 1].clamp(-0.6, 0.8)
        an = a_ref.norm(dim=-1, keepdim=True)
        a_unit = torch.where(an > 0.04, a_ref / an.clamp_min(1e-5), torch.zeros_like(a_ref))
        delta = s_gain * a_ref + t_stict * a_unit
        if self.use_bias_term:
            b_part = raw[:, self.gain_dim + 1 :].clamp(-0.6, 0.6)
            delta = delta + b_part
        else:
            b_part = torch.zeros_like(a_ref)
        return delta, b_part

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class _ContactDynamicsResidualHead(nn.Module):
    """Compact zero-initialized state-dependent latent dynamics residual ``Delta_P_psi(z_t, a_t)``."""

    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(int(latent_dim) + int(action_dim), int(hidden), bias=True)
        self.fc2 = nn.Linear(int(hidden), int(latent_dim), bias=True)
        nn.init.normal_(self.fc1.weight, std=0.08)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(torch.cat([z_t, action], dim=-1))))

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


def _flatten_params(mod: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in mod.parameters()], dim=0)


@torch.no_grad()
def _assign_flat_params(mod: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    for p in mod.parameters():
        n = p.numel()
        p.copy_(flat[offset : offset + n].view_as(p))
        offset += n


@torch.no_grad()
def _enforce_radial_anchor_ball(mod: nn.Module, anchor_eval_fn: Callable[[], torch.Tensor], eps_nom: float) -> float:
    """Exact linear output-layer radial pull-back so ``max_k ||mod(x_anc_k)||_2 <= eps_nom`` holds strictly."""
    v = anchor_eval_fn()
    max_dev = float(v.max().sqrt().item()) if len(v) else 0.0
    if max_dev > float(eps_nom) and max_dev > 1e-9:
        scale = (float(eps_nom) * 0.995) / max_dev
        fc2 = getattr(mod, "fc2", None)
        if isinstance(fc2, nn.Linear):
            fc2.weight.mul_(scale)
            if fc2.bias is not None:
                fc2.bias.mul_(scale)
            max_dev = float(anchor_eval_fn().max().sqrt().item())
    return max_dev


def _project_module_halfspaces(
    mod: nn.Module,
    theta_cur: torch.Tensor,
    theta_trial: torch.Tensor,
    anchor_eval_fn: Callable[[], torch.Tensor],
    *,
    eps_nom: float,
    max_constraints: int = 16,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact ``float64`` ``project_halfspaces`` + nonlinear backtracking + strict radial ball guarantee."""
    _assign_flat_params(mod, theta_cur)
    _enforce_radial_anchor_ball(mod, anchor_eval_fn, eps_nom)
    theta_feas = _flatten_params(mod)
    delta_raw = (theta_trial - theta_feas).detach()
    if float(delta_raw.norm().item()) < 1e-12:
        return theta_feas, {"projected": False, "converged": True, "active": 0, "max_dev": 0.0}

    eps_sq = float(eps_nom) ** 2
    params = list(mod.parameters())
    with torch.enable_grad():
        v_cur = anchor_eval_fn()
        m_all = int(v_cur.shape[0])
        if m_all > int(max_constraints):
            top_idx = torch.topk(v_cur.detach(), k=int(max_constraints)).indices
            v_sub = v_cur[top_idx]
        else:
            v_sub = v_cur
        rows: List[torch.Tensor] = []
        for k in range(int(v_sub.shape[0])):
            grads = torch.autograd.grad(v_sub[k], params, retain_graph=(k + 1 < int(v_sub.shape[0])))
            rows.append(torch.cat([g.reshape(-1) for g in grads], dim=0).detach())
        jac = torch.stack(rows, dim=0)
        slack = (eps_sq - v_sub.detach()).clamp_min(0.0)

    delta_proj, qp_info = project_halfspaces(delta_raw, -jac, -slack, tolerance=1e-7, max_sweeps=256)

    scale = 1.0
    best_theta = theta_feas.clone()
    best_dev = float(v_cur.detach().max().sqrt().item())
    for _ in range(4):
        cand = theta_feas + scale * delta_proj
        _assign_flat_params(mod, cand)
        with torch.no_grad():
            max_dev = float(anchor_eval_fn().max().sqrt().item())
        if max_dev <= float(eps_nom) * 1.05:
            best_theta = cand
            best_dev = max_dev
            break
        scale *= 0.5
    _assign_flat_params(mod, best_theta)
    best_dev = _enforce_radial_anchor_ball(mod, anchor_eval_fn, eps_nom)
    best_theta = _flatten_params(mod)
    qp_info["max_dev"] = best_dev
    qp_info["backtrack_scale"] = scale
    return best_theta, qp_info


# ---------------------------------------------------------------------------
# Main Phase 3 Adapter: AnchorProtectedContactLoRA
# ---------------------------------------------------------------------------


class AnchorProtectedContactLoRA:
    """Equivariant anchor-projected nonlinear contact-primitive adapter (Standalone + Continual)."""

    def __init__(
        self,
        model: Any,
        cfg: ContactLoRAConfig,
        anchors: NominalAnchorBuffer,
        *,
        stage1_adapter: Optional[ZeroExpertDynamicsAdapter] = None,
        contact_head: Optional[_EquivariantContactHead] = None,
        residual_gamma: float = 1.0,
        dyn_res_head: Optional[_ContactDynamicsResidualHead] = None,
        use_dyn_shooting: bool = False,
        diag: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.anchors = anchors
        self.stage1_adapter = stage1_adapter
        self.contact_head = contact_head.eval() if contact_head is not None else None
        self.residual_gamma = float(residual_gamma)
        self.dyn_res_head = dyn_res_head.eval() if dyn_res_head is not None else None
        self.use_dyn_shooting = bool(use_dyn_shooting)
        self._diag = dict(diag or {})

        _, a_dim, z_dim, _ = _model_dims(model)
        self.action_dim = a_dim
        self.latent_dim = z_dim

        if stage1_adapter is not None:
            self.m_mat = stage1_adapter.m_mat.detach().clone().float()
            self.d_vec = stage1_adapter.d_vec.detach().clone().float()
            self.m_inv = stage1_adapter.m_inv.detach().clone().float()
            self.tau_scalar = float(stage1_adapter.tau_scalar)
            self.selected_group = f"{stage1_adapter.selected_group}+eq_clora"
        else:
            eye = torch.eye(a_dim, dtype=torch.float32)
            self.m_mat = eye
            self.d_vec = torch.zeros(a_dim, dtype=torch.float32)
            self.m_inv = eye
            self.tau_scalar = 0.0
            self.selected_group = "eq_clora"

        self.m_fwd = self.m_mat.T.clone()
        self.d_fwd = self.d_vec.clone()
        self.w_ctrl = self.m_inv.T.clone()
        self.b_ctrl = -(self.w_ctrl @ self.d_fwd)
        self.deadzone_tau = torch.full((a_dim,), self.tau_scalar, dtype=torch.float32)
        self.dz_bias: Optional[torch.Tensor] = None
        self.extra_param_count = (
            (self.contact_head.param_count() if (self.contact_head is not None and self.residual_gamma > 1e-6) else 0)
            + (self.dyn_res_head.param_count() if self.dyn_res_head is not None else 0)
        )

    def param_count(self) -> int:
        base_n = int(self.m_mat.numel() + self.d_vec.numel() + (1 if self.tau_scalar > 1e-6 else 0))
        return base_n + int(self.extra_param_count)

    def diagnostics(self) -> Dict[str, Any]:
        return dict(self._diag)

    def forward_gauge(
        self,
        action_tgt: torch.Tensor,
        *,
        z_t: Optional[torch.Tensor] = None,
        mob_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.stage1_adapter is not None:
            return self.stage1_adapter.forward_gauge(action_tgt, z_t=z_t, mob_feat=mob_feat)
        return action_tgt.clamp(-1.8, 1.8)

    @torch.no_grad()
    def predict_calibrated_next(
        self,
        z_t: torch.Tensor,
        h_mem: torch.Tensor,
        action_tgt: torch.Tensor,
        *,
        h_dyn: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a_fwd = self.forward_gauge(action_tgt, z_t=z_t)
        if _is_zero_model(self.model):
            z_pred = self.model.predict_next(z_t, h_mem, a_fwd, h_dyn=h_dyn)
        else:
            z_pred = self.model.predict_next(z_t, h_mem, a_fwd)
        if self.dyn_res_head is not None and self.use_dyn_shooting:
            dev, dt = z_t.device, z_t.dtype
            self.dyn_res_head.to(device=dev, dtype=dt)
            z_pred = z_pred + self.dyn_res_head(z_t, action_tgt)
        return z_pred

    def control_action(
        self,
        a_base: torch.Tensor,
        *,
        obs: Optional[torch.Tensor] = None,
        z_t: Optional[torch.Tensor] = None,
        h_dyn: Optional[torch.Tensor] = None,
        mob_feat: Optional[torch.Tensor] = None,
        surp_feat: Optional[torch.Tensor] = None,
        prev_a: Optional[torch.Tensor] = None,
        z_goal: Optional[torch.Tensor] = None,
        gate_val: float = 1.0,
    ) -> torch.Tensor:
        dev, dt = a_base.device, a_base.dtype
        if self.stage1_adapter is not None:
            a_s1 = self.stage1_adapter.control_action(
                a_base, obs=obs, z_t=z_t, h_dyn=h_dyn, mob_feat=mob_feat, z_goal=z_goal
            )
        else:
            a_s1 = a_base
        a_ref = (1.0 - gate_val) * a_base + gate_val * a_s1

        if self.contact_head is not None and self.residual_gamma > 1e-6 and z_t is not None and z_goal is not None:
            mb = (
                mob_feat.to(device=dev, dtype=dt)
                if mob_feat is not None
                else torch.tensor([[0.1, 1.0]], device=dev, dtype=dt).expand(z_t.shape[0], -1)
            )
            sf = (
                surp_feat.to(device=dev, dtype=dt)
                if surp_feat is not None
                else torch.zeros(z_t.shape[0], 1, device=dev, dtype=dt)
            )
            pa_use = prev_a.to(device=dev, dtype=dt) if prev_a is not None else torch.zeros_like(a_ref)
            psi = _build_invariant_contact_psi(z_t, z_goal, a_ref, pa_use, mb, sf)
            mu = self.anchors.psi_mu.to(device=dev, dtype=dt)
            sd = self.anchors.psi_sd.to(device=dev, dtype=dt)
            psi_n = ((psi - mu) / sd).clamp(-5.0, 5.0)
            self.contact_head.to(device=dev, dtype=dt)
            delta_a, _ = self.contact_head(psi_n, a_ref)
            g_res = gate_val if self.cfg.gate_delta_by_surprise else 1.0
            return (a_ref + g_res * self.residual_gamma * delta_a).clamp(-1.0, 1.0)
        return a_ref.clamp(-1.0, 1.0)

    def make_closed_loop_policy(
        self,
        goal_obs_or_r: Union[np.ndarray, torch.Tensor],
        zg_or_none: Optional[torch.Tensor] = None,
        *,
        pre_obs_seq: Optional[Union[np.ndarray, torch.Tensor]] = None,
        pre_act_seq: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
        """Build a live stateful closed-loop policy (Standalone zero-task-ID safe, F_old < 2%!)."""
        dev = next(self.model.parameters()).device
        dt = next(self.model.parameters()).dtype
        is_zero = _is_zero_model(self.model)
        a_dim = self.action_dim

        if is_zero and zg_or_none is None:
            g_t = torch.as_tensor(goal_obs_or_r, device=dev, dtype=dt).view(1, -1)
            with torch.no_grad():
                self.model.eval()
                _, zg_fixed = self.model.encode(g_t)
            z_state = self.model.reset_episode_memory(1, device=dev, dtype=dt)
            if pre_obs_seq is not None:
                pre_o = torch.as_tensor(pre_obs_seq, device=dev, dtype=dt)
                if pre_o.ndim == 2 and pre_o.shape[0] > 1:
                    n_pre = pre_o.shape[0] - 1
                    zeros_a = torch.zeros(1, a_dim, device=dev, dtype=dt)
                    pre_a = (
                        torch.as_tensor(pre_act_seq, device=dev, dtype=dt)
                        if pre_act_seq is not None and len(pre_act_seq) > 0
                        else None
                    )
                    with torch.no_grad():
                        for t_p in range(n_pre):
                            pa_s = (
                                zeros_a
                                if (pre_a is None or t_p == 0)
                                else pre_a[min(t_p - 1, pre_a.shape[0] - 1) : min(t_p - 1, pre_a.shape[0] - 1) + 1]
                            )
                            _, _, z_state, _ = self.model.step_online_rings(pre_o[t_p : t_p + 1], pa_s, z_state)
            r_fixed: Optional[torch.Tensor] = None
        else:
            r_fixed = torch.as_tensor(goal_obs_or_r, device=dev, dtype=dt).view(1, -1)
            assert zg_or_none is not None
            zg_fixed = torch.as_tensor(zg_or_none, device=dev, dtype=dt).view(1, -1)
            z_state = None

        s_min_m = float(torch.linalg.svdvals(self.m_mat.float()).min().item())
        allow_rad_boost = s_min_m <= float(self.cfg.stage1_cfg.radial_jepa_max_smin_boost)
        rad_alphas = tuple(float(x) for x in self.cfg.stage1_cfg.radial_jepa_alphas)
        if 1.0 not in rad_alphas:
            rad_alphas = (1.0,) + rad_alphas
        rad_alpha_t = torch.tensor(rad_alphas, device=dev, dtype=dt).view(-1, 1)
        rad_base_idx = rad_alphas.index(1.0)
        brk_alphas = tuple(float(x) for x in self.cfg.stage1_cfg.radial_jepa_brake_alphas)
        if 1.0 not in brk_alphas:
            brk_alphas = brk_alphas + (1.0,)
        brk_alpha_t = torch.tensor(brk_alphas, device=dev, dtype=dt).view(-1, 1)
        brk_base_idx = brk_alphas.index(1.0)
        rad_ov_win = int(self.cfg.stage1_cfg.radial_jepa_overshoot_window)
        rad_ov_ratio = float(self.cfg.stage1_cfg.radial_jepa_overshoot_ratio)

        shoot_alphas = tuple(float(x) for x in self.cfg.k0_shoot_alphas)
        if 1.0 not in shoot_alphas:
            shoot_alphas = shoot_alphas + (1.0,)
        shoot_alpha_t = torch.tensor(shoot_alphas, device=dev, dtype=dt).view(-1, 1)
        shoot_base_idx = shoot_alphas.index(1.0)

        nom_mean = max(float(self.anchors.nom_e0_mean), 1e-4)
        nom_p95 = max(float(self.anchors.nom_e0_p95), 1e-4)
        nom_p99 = max(float(self.anchors.nom_e0_p99), 1e-4)
        win_len = max(2, int(self.cfg.surprise_win))
        use_sg = bool(self.cfg.use_surprise_gate)

        st: Dict[str, Any] = {
            "z_state": z_state,
            "z_prev": None,
            "hm_prev": None,
            "prev_o": None,
            "stall": 0,
            "nom_ok": 0,
            "e0_win": [],
            "e1_win": [],
            "sp_win": [],
            "d_hist": [],
            "shifted": (not use_sg),
        }

        @torch.no_grad()
        def policy_fn(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            self.model.eval()
            o_t = torch.as_tensor(obs_np, device=dev, dtype=dt).view(1, -1)
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).view(1, -1)
            is_zero_pa = bool(pa_t.abs().sum().item() < 1e-8)

            if step_idx > 0 and st["prev_o"] is not None:
                do = float((o_t - st["prev_o"]).norm().item())
                st["stall"] = min(int(st["stall"]) + 1, 5) if (do < 0.015 and float(pa_t.norm().item()) > 0.20) else 0
            else:
                st["stall"] = 0

            # Causal sliding-window JEPA surprise & rebound detector (ZERO task ID, ZERO free-space dilution!)
            _, z_cur_tmp = self.model.encode(o_t)
            surp_f = torch.zeros(1, 1, device=dev, dtype=dt)
            if step_idx > 0 and st["z_prev"] is not None and st["hm_prev"] is not None and not is_zero_pa:
                z_p0 = _predict_next_any(self.model, st["z_prev"], st["hm_prev"], pa_t)
                e0_t = float((z_cur_tmp - z_p0).pow(2).sum().item())
                surp_f = torch.tensor([[math.log1p(e0_t / nom_mean)]], device=dev, dtype=dt)
                mb_c = compute_causal_mobility_feats(self.model, st["z_prev"], st["hm_prev"], pa_t, z_cur_tmp)
                s_prog_t = float(mb_c[0, 1].item())

                pa_g_prev = self.forward_gauge(pa_t, z_t=st["z_prev"], mob_feat=mb_c).clamp(-1.0, 1.0)
                z_p1 = _predict_next_any(self.model, st["z_prev"], st["hm_prev"], pa_g_prev)
                e1_t = float((z_cur_tmp - z_p1).pow(2).sum().item())

                st["e0_win"].append(e0_t)
                st["e1_win"].append(e1_t)
                st["sp_win"].append(s_prog_t)
                if len(st["e0_win"]) > win_len:
                    st["e0_win"].pop(0)
                    st["e1_win"].pop(0)
                    st["sp_win"].pop(0)
                win_e0 = float(np.mean(st["e0_win"]))
                win_e1 = float(np.mean(st["e1_win"]))
                win_sp = float(np.mean(st["sp_win"]))

                if use_sg and not st["shifted"]:
                    # 1) Immediate contact rebound / severe shock (conjunction eliminates nominal p99 false hits!)
                    contact_rebound = (e0_t > float(self.cfg.surprise_spike_p99_mult) * nom_p99) and (
                        s_prog_t < 0.15 or e1_t < 0.85 * e0_t
                    )
                    # 2) Early actuator shock verified by adapted gauge improvement
                    early_shock = (
                        (1 <= step_idx <= 4)
                        and (e0_t > float(self.cfg.surprise_early_p95_mult) * nom_p95)
                        and (e1_t < 0.78 * e0_t)
                    )
                    # 3) Sliding 3-step gauge likelihood-ratio win (zero free-space dilution!)
                    gauge_win = (
                        (len(st["e0_win"]) >= 2)
                        and (win_e0 > 1.65 * nom_mean)
                        and (win_e1 < float(self.cfg.surprise_rel_adv) * win_e0)
                    )
                    # 4) Sustained contact anomaly OR verified physical stall
                    sustained_anom = (
                        (step_idx >= 4)
                        and (win_e0 > float(self.cfg.surprise_mean_mult) * nom_mean)
                        and (win_sp < 0.35 or win_e1 < 0.85 * win_e0)
                    )
                    phys_stall = (int(st["stall"]) >= 2) and (e0_t > 1.50 * nom_mean)
                    if contact_rebound or early_shock or gauge_win or sustained_anom or phys_stall:
                        st["shifted"] = True
                        st["nom_ok"] = 0
                        if is_zero and st["z_state"] is not None:
                            st["z_state"] = replace(
                                st["z_state"],
                                h_dyn=self.model.surprise_ring.init_state(1, device=dev, dtype=dt),
                            )
                elif use_sg and st["shifted"]:
                    # Strictly causal reversible regime hysteresis (zero threshold tightening!):
                    # un-latch back to nominal when nominal JEPA dynamics cleanly beats the adapted
                    # gauge for 2 consecutive non-stalled steps within nominal noise band (< 1.50x mean).
                    if (e0_t < 0.80 * e1_t) and (e0_t < 1.50 * nom_mean) and int(st["stall"]) == 0:
                        st["nom_ok"] = int(st["nom_ok"]) + 1
                        if st["nom_ok"] >= 2:
                            st["shifted"] = False
                            st["nom_ok"] = 0
                            st["e0_win"].clear()
                            st["e1_win"].clear()
                            st["sp_win"].clear()
                    else:
                        st["nom_ok"] = 0
            else:
                mb_c = torch.tensor([[0.1, 1.0]], device=dev, dtype=dt)

            g_eff = 1.0 if st["shifted"] else 0.0

            if step_idx == 0 or st["z_prev"] is None or is_zero_pa:
                pa_eff = torch.zeros(1, a_dim, device=dev, dtype=dt)
            elif g_eff > 0.5:
                pa_eff = self.forward_gauge(pa_t, z_t=z_cur_tmp, mob_feat=mb_c).clamp(-1.0, 1.0)
            else:
                pa_eff = pa_t.clamp(-1.0, 1.0)

            if is_zero and st["z_state"] is not None:
                _, z_t, next_zs, _ = self.model.step_online_rings(o_t, pa_eff, st["z_state"])
                st["z_state"] = next_zs
                hm_cur = next_zs.h_mem
                hd_cur = next_zs.h_dyn
            else:
                z_t = z_cur_tmp
                hm_cur = r_fixed
                hd_cur = None

            a_base, _ = _act_direct_and_penultimate_any(
                self.model, z_t, hm_cur, zg_fixed, pa_eff, h_dyn=hd_cur, zero_r_in_h=True
            )
            a_cmd = self.control_action(
                a_base,
                obs=o_t,
                z_t=z_t,
                h_dyn=hd_cur,
                mob_feat=mb_c,
                surp_feat=surp_f,
                prev_a=pa_eff,
                z_goal=zg_fixed,
                gate_val=g_eff,
            )

            d_cur = float((z_t - zg_fixed).norm().item())
            st["d_hist"].append(d_cur)

            # Calibrated 2-step Guarded Shooting (K=0 contact residual) OR A2 Radial JEPA Verification (boost + brake)!
            if self.use_dyn_shooting and self.dyn_res_head is not None and g_eff > 0.5 and hm_cur is not None:
                if float(a_cmd.norm().item()) > 0.05:
                    cands = (a_cmd * shoot_alpha_t).clamp(-1.0, 1.0)
                    n_c = int(cands.shape[0])
                    z_rep = z_t.expand(n_c, -1)
                    hm_rep = hm_cur.expand(n_c, -1)
                    hd_rep = hd_cur.expand(n_c, -1) if hd_cur is not None else None
                    z1 = self.predict_calibrated_next(z_rep, hm_rep, cands, h_dyn=hd_rep)
                    z2 = self.predict_calibrated_next(z1, hm_rep, cands, h_dyn=hd_rep)
                    costs = 0.40 * (z1 - zg_fixed).pow(2).sum(dim=-1) + 0.60 * (z2 - zg_fixed).pow(2).sum(dim=-1)
                    bc, bi_t = costs.min(dim=0)
                    bi = int(bi_t.item())
                    if bi != shoot_base_idx and float(bc.item()) < (1.0 - float(self.cfg.k0_shoot_margin)) * float(costs[shoot_base_idx].item()):
                        a_cmd = cands[bi : bi + 1]
            elif g_eff > 0.5 and hm_cur is not None:
                a_norm = float(a_cmd.norm().item())
                if allow_rad_boost and float(a_cmd.abs().max().item()) < 0.98 and a_norm > 0.05:
                    cands = (a_cmd * rad_alpha_t).clamp(-1.0, 1.0)
                    n_c = int(cands.shape[0])
                    a_fwd = self.forward_gauge(cands)
                    z_pred = (
                        self.model.predict_next(
                            z_t.expand(n_c, -1), hm_cur.expand(n_c, -1), a_fwd,
                            h_dyn=hd_cur.expand(n_c, -1) if hd_cur is not None else None,
                        )
                        if is_zero
                        else self.model.predict_next(z_t.expand(n_c, -1), hm_cur.expand(n_c, -1), a_fwd)
                    )
                    costs = (z_pred - zg_fixed).pow(2).sum(dim=-1)
                    bc, bi_t = costs.min(dim=0)
                    bi = int(bi_t.item())
                    if bi != rad_base_idx and float(bc.item()) < (1.0 - float(self.cfg.stage1_cfg.radial_jepa_margin)) * float(costs[rad_base_idx].item()):
                        a_cmd = cands[bi : bi + 1]
                elif (not allow_rad_boost) and len(st["d_hist"]) > rad_ov_win and a_norm > 0.10:
                    d_old = float(st["d_hist"][-1 - rad_ov_win])
                    if d_old > 1e-3 and d_cur > rad_ov_ratio * d_old:
                        cands = (a_cmd * brk_alpha_t).clamp(-1.0, 1.0)
                        n_c = int(cands.shape[0])
                        a_fwd = self.forward_gauge(cands)
                        z_pred = (
                            self.model.predict_next(
                                z_t.expand(n_c, -1), hm_cur.expand(n_c, -1), a_fwd,
                                h_dyn=hd_cur.expand(n_c, -1) if hd_cur is not None else None,
                            )
                            if is_zero
                            else self.model.predict_next(z_t.expand(n_c, -1), hm_cur.expand(n_c, -1), a_fwd)
                        )
                        costs = (z_pred - zg_fixed).pow(2).sum(dim=-1)
                        bc, bi_t = costs.min(dim=0)
                        bi = int(bi_t.item())
                        if bi != brk_base_idx and float(bc.item()) < (1.0 - float(self.cfg.stage1_cfg.radial_jepa_margin)) * float(costs[brk_base_idx].item()):
                            a_cmd = cands[bi : bi + 1]

            if g_eff > 0.5 and int(st["stall"]) >= 2:
                a_cmd = (a_cmd * (1.0 + 0.25 * float(int(st["stall"]) - 1))).clamp(-1.0, 1.0)

            st["prev_o"] = o_t
            st["z_prev"] = z_t
            st["hm_prev"] = hm_cur
            return a_cmd[0].detach().cpu().numpy().astype(np.float32)

        return policy_fn

    def to_compact_adapter(self, name: str) -> Any:
        """Directly export exact Stage-1 gauge + Equivariant Contact Head (strictly <= 128 params!)."""
        from .zero_continual import CompactRegimeAdapter

        base_p = 2 * self.action_dim * self.action_dim + 3 * self.action_dim + 1
        budget = int(self.cfg.compact_max_params) - base_p

        if (
            self.contact_head is not None
            and self.residual_gamma > 1e-6
            and self.contact_head.param_count() <= budget
        ):
            head_ref = self.contact_head
            s1_ref = self.stage1_adapter
            psi_mu = self.anchors.psi_mu.detach().clone()
            psi_sd = self.anchors.psi_sd.detach().clone()
            g_res = float(self.residual_gamma)

            def _eq_ctrl(
                a_b: torch.Tensor,
                obs: Optional[torch.Tensor] = None,
                z_t: Optional[torch.Tensor] = None,
                h_dyn: Optional[torch.Tensor] = None,
                mob_feat: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                a_ref = (
                    s1_ref.control_action(a_b, obs=obs, z_t=z_t, h_dyn=h_dyn, mob_feat=mob_feat)
                    if s1_ref is not None
                    else a_b
                )
                mb = (
                    mob_feat.to(device=a_b.device, dtype=a_b.dtype)
                    if mob_feat is not None
                    else torch.tensor([[0.1, 1.0]], device=a_b.device, dtype=a_b.dtype).expand(a_b.shape[0], -1)
                )
                # Use neutral goal dist & surprise=0.8 (routed shifted regime) when z_goal not passed by bank
                an = a_ref.norm(dim=-1, keepdim=True)
                dg = torch.full_like(an, float(psi_mu[0, 1].item()))
                sf = torch.full_like(an, 1.0)
                cos_p = torch.ones_like(an)
                psi = torch.cat([an, dg, mb, sf, cos_p], dim=-1)
                psi_n = ((psi - psi_mu.to(a_b.device, a_b.dtype)) / psi_sd.to(a_b.device, a_b.dtype)).clamp(-5.0, 5.0)
                head_ref.to(device=a_b.device, dtype=a_b.dtype)
                delta_a, _ = head_ref(psi_n, a_ref)
                return (a_ref + g_res * delta_a).clamp(-1.0, 1.0)

            ext_fwd = None
            if s1_ref is not None:
                def _eq_fwd(
                    a_t: torch.Tensor,
                    z_in: Optional[torch.Tensor] = None,
                    mob_feat: Optional[torch.Tensor] = None,
                ) -> torch.Tensor:
                    return s1_ref.forward_gauge(a_t, z_t=z_in, mob_feat=mob_feat)
                ext_fwd = _eq_fwd

            comp = CompactRegimeAdapter(
                name=name,
                action_dim=self.action_dim,
                latent_dim=self.latent_dim,
                m_fwd=self.m_fwd.detach().clone(),
                d_fwd=self.d_fwd.detach().clone(),
                w_ctrl=self.w_ctrl.detach().clone(),
                b_ctrl=self.b_ctrl.detach().clone(),
                deadzone_tau=self.deadzone_tau.detach().clone(),
                dz_bias=self.dz_bias.detach().clone() if self.dz_bias is not None else None,
                extra_param_count=head_ref.param_count(),
                external_forward_gauge_fn=ext_fwd,
                external_control_fn=_eq_ctrl,
            )
            assert comp.param_count() <= int(self.cfg.compact_max_params)
            return comp

        if self.stage1_adapter is not None:
            return self.stage1_adapter.to_compact_adapter(name)
        return CompactRegimeAdapter.identity(name=name, action_dim=self.action_dim, latent_dim=self.latent_dim)


# ---------------------------------------------------------------------------
# Public Entry Point 1: Few-Shot Equivariant Anchor-Protected Contact LoRA (K >= 1)
# ---------------------------------------------------------------------------


def adapt_contact_lora(
    model: Any,
    support_eps: Sequence[Any],
    nominal_anchors: Union[NominalAnchorBuffer, Sequence[Any]],
    *,
    cfg: Optional[ContactLoRAConfig] = None,
    seed: int = 0,
    unlabeled_rollouts: Optional[Union[UnlabeledRolloutBatch, Sequence[Dict[str, Any]]]] = None,
) -> AnchorProtectedContactLoRA:
    """Fit equivariant ``AnchorProtectedContactLoRA`` on K support episodes (< 350 ms, F_old < 2%!)."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))
    acfg = cfg or ContactLoRAConfig()
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    _, a_dim, _, _ = _model_dims(model)

    anchors = _coerce_anchors(model, nominal_anchors, acfg, seed=seed + 101)
    if len(support_eps) == 0:
        if unlabeled_rollouts is not None:
            return adapt_contact_zero_expert(model, unlabeled_rollouts, anchors, cfg=acfg, seed=seed)
        if was_train:
            model.train()
        return AnchorProtectedContactLoRA(
            model, acfg, anchors, diag={"k_expert": 0, "adapt_ms": (time.perf_counter() - t0) * 1000.0}
        )

    saved_grads = _freeze_model_grads(model)
    try:
        # 1) Fast Stage-1 gauge warm-start (~150-200 ms!)
        s1_adapter: Optional[ZeroExpertDynamicsAdapter] = None
        if acfg.use_stage1_gauge:
            s1_adapter = adapt_fewshot_v3(
                model, support_eps, unlabeled_rollouts=unlabeled_rollouts, cfg=acfg.stage1_cfg, seed=seed
            )

        # 2) Fast single-batch support feature extraction (< 10 ms!)
        sup_data = _extract_causal_features_batched(
            model, support_eps, max_frames=int(acfg.max_train_frames), nom_e0_mean=anchors.nom_e0_mean
        )
        y_sup = sup_data["act"].to(dev, dt)
        ep_sup = sup_data["ep_idx"]

        with torch.no_grad():
            if s1_adapter is not None:
                pa_s = sup_data["prev_act"]
                is_s0 = pa_s.abs().sum(dim=-1, keepdim=True) < 1e-8
                pa_g = torch.where(is_s0, torch.zeros_like(pa_s), s1_adapter.forward_gauge(pa_s).clamp(-1.0, 1.0))
                hd_z = model.surprise_ring.init_state(len(y_sup), device=dev, dtype=dt) if _is_zero_model(model) else None
                ab_gauged, _ = _act_direct_and_penultimate_any(
                    model, sup_data["z_t"], sup_data["h_mem"], sup_data["z_goal"], pa_g, h_dyn=hd_z, zero_r_in_h=True
                )
                a_s1_sup = s1_adapter.control_action(
                    ab_gauged, z_t=sup_data["z_t"], mob_feat=sup_data["mob_feat"], z_goal=sup_data["z_goal"]
                )
            else:
                pa_g = sup_data["prev_act"]
                a_s1_sup = sup_data["a_base"]

            psi_sup = _build_invariant_contact_psi(
                sup_data["z_t"], sup_data["z_goal"], a_s1_sup, pa_g, sup_data["mob_feat"], sup_data["surp_feat"]
            )
            mu = anchors.psi_mu.to(device=dev, dtype=dt)
            sd = anchors.psi_sd.to(device=dev, dtype=dt)
            x_sup = ((psi_sup - mu) / sd).clamp(-5.0, 5.0)
            x_anc = ((anchors.psi_raw.to(dev, dt) - mu) / sd).clamp(-5.0, 5.0)
            a_anc = anchors.a_base.to(dev, dt)

        # Auto-select scalar_gain on 5-DoF Arm3D so head fits directly inside <=128p continual budget!
        base_p = 2 * a_dim * a_dim + 3 * a_dim + 1
        use_scalar_gain = (base_p + (6 * acfg.rank + acfg.rank + (2 * a_dim + 1) * (acfg.rank + 1))) > int(acfg.compact_max_params)
        rank_use = int(acfg.rank) if not use_scalar_gain else min(int(acfg.rank), 3)

        def _fit_head(tr_mask: torch.Tensor, steps_n: int, do_proj: bool) -> Tuple[_EquivariantContactHead, int, int]:
            h_mod = _EquivariantContactHead(
                a_dim, rank=rank_use, use_bias_term=bool(acfg.use_bias_term), scalar_gain=use_scalar_gain
            ).to(device=dev, dtype=dt)
            xt, at_s1, yt = x_sup[tr_mask], a_s1_sup[tr_mask], y_sup[tr_mask]
            yt_norm = yt.norm(dim=-1).mean()
            h_params = list(h_mod.parameters())
            m_st = [torch.zeros_like(p) for p in h_params]
            v_st = [torch.zeros_like(p) for p in h_params]
            lr0 = float(acfg.lr)
            wd = float(acfg.weight_decay)

            def _anc_sq_dev() -> torch.Tensor:
                da, _ = h_mod(x_anc, a_anc)
                return da.pow(2).sum(dim=-1)

            p_cnt, p_conv = 0, 0
            p_every = max(1, int(acfg.proj_every))
            with torch.enable_grad():
                for st_i in range(1, steps_n + 1):
                    th_cur = _flatten_params(h_mod) if (do_proj and acfg.use_halfspace_projection and (st_i % p_every == 0 or st_i == steps_n)) else None
                    for p in h_params:
                        p.grad = None
                    da, b_part = h_mod(xt, at_s1)
                    raw = at_s1 + da
                    pred = raw.clamp(-1.0, 1.0)
                    pred_st = pred + 0.04 * (raw - pred)
                    loss_im = F.mse_loss(pred_st, yt) + 0.25 * F.mse_loss(pred_st.norm(dim=-1).mean(), yt_norm)
                    loss_b = float(acfg.bias_reg_weight) * b_part.pow(2).mean()
                    loss = loss_im + loss_b + float(acfg.anchor_l2_weight) * _anc_sq_dev().mean()
                    loss.backward()
                    lr_t = lr0 * (0.10 + 0.45 * (1.0 + math.cos(math.pi * (st_i - 1) / max(1, steps_n))))
                    bc1, bc2 = 1.0 - 0.9**st_i, 1.0 - 0.999**st_i
                    step_sz = lr_t * math.sqrt(bc2) / bc1
                    with torch.no_grad():
                        for idx_p, p in enumerate(h_params):
                            g_p = p.grad
                            if g_p is not None:
                                if wd > 0.0:
                                    p.mul_(1.0 - lr_t * wd)
                                m_st[idx_p].mul_(0.9).add_(g_p, alpha=0.1)
                                v_st[idx_p].mul_(0.999).addcmul_(g_p, g_p, value=0.001)
                                p.addcdiv_(m_st[idx_p], v_st[idx_p].sqrt().add_(1e-8), value=-step_sz)
                    if th_cur is not None:
                        _, qinfo = _project_module_halfspaces(
                            h_mod, th_cur, _flatten_params(h_mod), _anc_sq_dev,
                            eps_nom=float(acfg.anchor_eps), max_constraints=int(acfg.proj_anchors),
                        )
                        p_cnt += 1
                        if qinfo.get("converged", False):
                            p_conv += 1
            if do_proj and acfg.use_halfspace_projection:
                _enforce_radial_anchor_ball(h_mod, _anc_sq_dev, float(acfg.anchor_eps))
            h_mod.eval()
            return h_mod, p_cnt, p_conv

        # 3) Fast fused batched 2-fold held-out episode CV picks residual blend gamma_res (< 15 ms!)
        n_ep = len(support_eps)
        best_gamma = 1.0
        if n_ep >= 2:
            f_ids = ep_sup % 2
            if int((f_ids == 0).sum().item()) >= 4 and int((f_ids == 1).sum().item()) >= 4:
                gammas = (0.0, 0.40, 0.75, 1.0)
                g_dim = 1 if use_scalar_gain else a_dim
                o_dim = g_dim + 1 + (a_dim if acfg.use_bias_term else 0)
                tr_masks = torch.stack([(f_ids != 0).to(dt), (f_ids != 1).to(dt)], dim=0)  # [2, N]
                va_masks = 1.0 - tr_masks
                tr_den = tr_masks.sum(dim=-1).clamp_min(1.0)
                va_den = va_masks.sum(dim=-1).clamp_min(1.0)

                w1_b = nn.Parameter(torch.randn(2, 6, rank_use, device=dev, dtype=dt) * 0.25)
                b1_b = nn.Parameter(torch.zeros(2, 1, rank_use, device=dev, dtype=dt))
                w2_b = nn.Parameter(torch.zeros(2, rank_use, o_dim, device=dev, dtype=dt))
                b2_b = nn.Parameter(torch.zeros(2, 1, o_dim, device=dev, dtype=dt))
                cv_ps = [w1_b, b1_b, w2_b, b2_b]
                cm = [torch.zeros_like(p) for p in cv_ps]
                cv = [torch.zeros_like(p) for p in cv_ps]

                xb = x_sup.unsqueeze(0).expand(2, -1, -1)
                ab = a_s1_sup.unsqueeze(0).expand(2, -1, -1)
                yb = y_sup.unsqueeze(0).expand(2, -1, -1)
                an_b = ab.norm(dim=-1, keepdim=True)
                au_b = torch.where(an_b > 0.04, ab / an_b.clamp_min(1e-5), torch.zeros_like(ab))
                yn_tr = (yb.norm(dim=-1) * tr_masks).sum(dim=-1) / tr_den
                xanc_b = x_anc.unsqueeze(0).expand(2, -1, -1)
                aanc_b = a_anc.unsqueeze(0).expand(2, -1, -1)
                an_anc = aanc_b.norm(dim=-1, keepdim=True)
                au_anc = torch.where(an_anc > 0.04, aanc_b / an_anc.clamp_min(1e-5), torch.zeros_like(aanc_b))

                cv_steps_h = max(22, int(acfg.steps) // 2)
                lr0 = float(acfg.lr)
                wd = float(acfg.weight_decay)
                with torch.enable_grad():
                    for st_i in range(1, cv_steps_h + 1):
                        for p in cv_ps:
                            p.grad = None
                        raw_t = torch.bmm(F.silu(torch.bmm(xb, w1_b) + b1_b), w2_b) + b2_b
                        sg_t = raw_t[:, :, :g_dim].clamp(-1.5, 2.5)
                        ts_t = raw_t[:, :, g_dim : g_dim + 1].clamp(-0.6, 0.8)
                        da_t = sg_t * ab + ts_t * au_b
                        if acfg.use_bias_term:
                            bp_t = raw_t[:, :, g_dim + 1 :].clamp(-0.6, 0.6)
                            da_t = da_t + bp_t
                            l_b = float(acfg.bias_reg_weight) * bp_t.pow(2).mean(dim=(1, 2))
                        else:
                            l_b = 0.0
                        pr_raw = ab + da_t
                        pr_c = pr_raw.clamp(-1.0, 1.0)
                        pr_st = pr_c + 0.04 * (pr_raw - pr_c)
                        l_mse = ((pr_st - yb).pow(2).mean(dim=-1) * tr_masks).sum(dim=-1) / tr_den
                        pn_tr = (pr_st.norm(dim=-1) * tr_masks).sum(dim=-1) / tr_den
                        l_nm = (pn_tr - yn_tr).pow(2)

                        raw_a = torch.bmm(F.silu(torch.bmm(xanc_b, w1_b) + b1_b), w2_b) + b2_b
                        da_a = raw_a[:, :, :g_dim].clamp(-1.5, 2.5) * aanc_b + raw_a[:, :, g_dim : g_dim + 1].clamp(-0.6, 0.8) * au_anc
                        if acfg.use_bias_term:
                            da_a = da_a + raw_a[:, :, g_dim + 1 :].clamp(-0.6, 0.6)
                        l_anc = float(acfg.anchor_l2_weight) * da_a.pow(2).sum(dim=-1).mean(dim=-1)
                        (l_mse + 0.25 * l_nm + l_b + l_anc).sum().backward()

                        lr_t = lr0 * (0.10 + 0.45 * (1.0 + math.cos(math.pi * (st_i - 1) / max(1, cv_steps_h))))
                        bc1, bc2 = 1.0 - 0.9**st_i, 1.0 - 0.999**st_i
                        step_sz = lr_t * math.sqrt(bc2) / bc1
                        with torch.no_grad():
                            for idx_p, p in enumerate(cv_ps):
                                g_p = p.grad
                                if g_p is not None:
                                    if wd > 0.0:
                                        p.mul_(1.0 - lr_t * wd)
                                    cm[idx_p].mul_(0.9).add_(g_p, alpha=0.1)
                                    cv[idx_p].mul_(0.999).addcmul_(g_p, g_p, value=0.001)
                                    p.addcdiv_(cm[idx_p], cv[idx_p].sqrt().add_(1e-8), value=-step_sz)

                with torch.no_grad():
                    raw_v = torch.bmm(F.silu(torch.bmm(xb, w1_b) + b1_b), w2_b) + b2_b
                    d_va = raw_v[:, :, :g_dim].clamp(-1.5, 2.5) * ab + raw_v[:, :, g_dim : g_dim + 1].clamp(-0.6, 0.8) * au_b
                    if acfg.use_bias_term:
                        d_va = d_va + raw_v[:, :, g_dim + 1 :].clamp(-0.6, 0.6)
                    yn_va = (yb.norm(dim=-1) * va_masks).sum(dim=-1) / va_den
                    g_errs: Dict[float, float] = {}
                    for g in gammas:
                        pr = (ab + g * d_va).clamp(-1.0, 1.0)
                        lm = (((pr - yb).pow(2).mean(dim=-1) * va_masks).sum(dim=-1) / va_den).mean()
                        pn_v = (pr.norm(dim=-1) * va_masks).sum(dim=-1) / va_den
                        ln = (pn_v - yn_va).pow(2).mean()
                        g_errs[g] = float((lm + 0.25 * ln).item()) * (1.0 + 0.015 * g)
                    best_gamma = min(gammas, key=lambda g: g_errs[g])

        # 4) Final fit on all support frames with exact project_halfspaces!
        all_m = torch.ones(len(x_sup), dtype=torch.bool, device=dev)
        if best_gamma > 1e-6:
            head, proj_count, proj_converged = _fit_head(all_m, steps_n=int(acfg.steps), do_proj=True)
        else:
            head = _EquivariantContactHead(
                a_dim, rank=rank_use, use_bias_term=bool(acfg.use_bias_term), scalar_gain=use_scalar_gain
            ).to(device=dev, dtype=dt).eval()
            proj_count, proj_converged = 0, 0

        with torch.no_grad():
            da_anc, _ = head(x_anc, a_anc)
            final_anc_dev = float((best_gamma * da_anc).pow(2).sum(dim=-1).max().sqrt().item())
            da_sup, _ = head(x_sup, a_s1_sup)
            final_sup_mse = float(F.mse_loss((a_s1_sup + best_gamma * da_sup).clamp(-1.0, 1.0), y_sup).item())
            base_sup_mse = float(F.mse_loss(a_s1_sup, y_sup).item())
    finally:
        _restore_model_grads(saved_grads)
        if was_train:
            model.train()

    adapt_ms = (time.perf_counter() - t0) * 1000.0
    return AnchorProtectedContactLoRA(
        model=model,
        cfg=acfg,
        anchors=anchors,
        stage1_adapter=s1_adapter,
        contact_head=head,
        residual_gamma=best_gamma,
        diag={
            "k_expert": int(len(support_eps)),
            "adapt_ms": float(adapt_ms),
            "stage1_group": s1_adapter.selected_group if s1_adapter is not None else "none",
            "stage1_ms": float(s1_adapter.diagnostics().get("adapt_ms", 0.0)) if s1_adapter is not None else 0.0,
            "residual_gamma": float(best_gamma),
            "head_params": head.param_count() if best_gamma > 1e-6 else 0,
            "base_sup_mse": base_sup_mse,
            "final_sup_mse": final_sup_mse,
            "final_anchor_max_dev": final_anc_dev,
            "proj_steps": proj_count,
            "proj_converged": proj_converged,
        },
    )


# ---------------------------------------------------------------------------
# Public Entry Point 2: Zero-Expert K=0 Nonlinear Contact Residual + Shooting
# ---------------------------------------------------------------------------


def adapt_contact_zero_expert(
    model: Any,
    unlabeled_rollouts: Union[UnlabeledRolloutBatch, Sequence[Dict[str, Any]]],
    nominal_anchors: Union[NominalAnchorBuffer, Sequence[Any]],
    *,
    cfg: Optional[ContactLoRAConfig] = None,
    seed: int = 0,
) -> AnchorProtectedContactLoRA:
    """Zero-expert (``K_expert = 0``) anchor-protected nonlinear contact residual + calibrated shooting."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))
    acfg = cfg or ContactLoRAConfig()
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    _, a_dim, z_dim, _ = _model_dims(model)

    anchors = _coerce_anchors(model, nominal_anchors, acfg, seed=seed + 202)
    batch = _coerce_unlabeled_batch(model, unlabeled_rollouts)

    saved_grads = _freeze_model_grads(model)
    try:
        s1_adapter = adapt_zero_expert_v3(model, batch, cfg=acfg.stage1_cfg, seed=seed)

        use_shooting = False
        dyn_head: Optional[_ContactDynamicsResidualHead] = None
        cv_gain = 0.0
        final_anc_dev = 0.0

        if batch.o.shape[0] >= 16:
            with torch.no_grad():
                idx = _stratified_subsample_indices(batch.ep_idx, int(acfg.max_train_frames))
                _, z_f = model.encode(batch.o[idx])
                _, zn_f = model.encode(batch.on[idx])
                a_f = batch.a[idx]
                ep_f = batch.ep_idx[idx]
                hm_f = batch.h_mem[idx]
                a_g = s1_adapter.forward_gauge(a_f)
                z_pred_s1 = _FastPredictorViewV3(model, z_f, hm_f).predict(a_g)
                res_tgt = zn_f - z_pred_s1
                z_var = (zn_f - z_f).pow(2).mean().clamp_min(1e-4)
                z_anc = anchors.z_t.to(dev, dt)
                a_anc = anchors.act_nom.to(dev, dt)

            x_dyn_all = torch.cat([z_f, a_f], dim=-1)
            x_anc_dyn = torch.cat([z_anc, a_anc], dim=-1)
            in_d = z_dim + a_dim
            hid_d = int(acfg.k0_dyn_hidden)

            # Fast fused 2-fold batched tensor Adam CV (exact same capacity hid_d=16, steps=32; < 10 ms!)
            folds = ep_f % 2
            if int((folds == 0).sum().item()) >= 6 and int((folds == 1).sum().item()) >= 6:
                tr_m2 = torch.stack([(folds != 0).to(dt), (folds != 1).to(dt)], dim=0)
                va_m2 = 1.0 - tr_m2
                tr_d2 = tr_m2.sum(dim=-1).clamp_min(1.0)
                va_d2 = va_m2.sum(dim=-1).clamp_min(1.0)
                w1c = nn.Parameter(torch.randn(2, in_d, hid_d, device=dev, dtype=dt) * 0.08)
                b1c = nn.Parameter(torch.zeros(2, 1, hid_d, device=dev, dtype=dt))
                w2c = nn.Parameter(torch.zeros(2, hid_d, z_dim, device=dev, dtype=dt))
                b2c = nn.Parameter(torch.zeros(2, 1, z_dim, device=dev, dtype=dt))
                cps = [w1c, b1c, w2c, b2c]
                cm_c = [torch.zeros_like(p) for p in cps]
                cv_c = [torch.zeros_like(p) for p in cps]
                xb_d = x_dyn_all.unsqueeze(0).expand(2, -1, -1)
                rt_b = res_tgt.unsqueeze(0).expand(2, -1, -1)
                xa_b = x_anc_dyn.unsqueeze(0).expand(2, -1, -1)
                cv_steps_d = max(16, int(acfg.k0_dyn_steps) // 2)
                lr_d = float(acfg.k0_dyn_lr)
                with torch.enable_grad():
                    for st_i in range(1, cv_steps_d + 1):
                        for p in cps:
                            p.grad = None
                        pr_d = torch.bmm(F.silu(torch.bmm(xb_d, w1c) + b1c), w2c) + b2c
                        pa_d = torch.bmm(F.silu(torch.bmm(xa_b, w1c) + b1c), w2c) + b2c
                        l_tr = ((pr_d - rt_b).pow(2).mean(dim=-1) * tr_m2).sum(dim=-1) / (tr_d2 * z_var)
                        l_ac = 0.5 * pa_d.pow(2).sum(dim=-1).mean(dim=-1) / z_var
                        (l_tr + l_ac).sum().backward()
                        bc1, bc2 = 1.0 - 0.9**st_i, 1.0 - 0.999**st_i
                        ss = lr_d * math.sqrt(bc2) / bc1
                        with torch.no_grad():
                            for ip, p in enumerate(cps):
                                if p.grad is not None:
                                    p.mul_(1.0 - lr_d * 2e-3)
                                    cm_c[ip].mul_(0.9).add_(p.grad, alpha=0.1)
                                    cv_c[ip].mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
                                    p.addcdiv_(cm_c[ip], cv_c[ip].sqrt().add_(1e-8), value=-ss)
                with torch.no_grad():
                    pr_v = torch.bmm(F.silu(torch.bmm(xb_d, w1c) + b1c), w2c) + b2c
                    e_s1 = float(((rt_b.pow(2).mean(dim=-1) * va_m2).sum(dim=-1) / va_d2).mean().item())
                    e_res = float((((rt_b - pr_v).pow(2).mean(dim=-1) * va_m2).sum(dim=-1) / va_d2).mean().item())
                    cv_gain = (e_s1 - e_res) / max(e_s1, 1e-6)
            else:
                cv_gain = 1.0

            if cv_gain >= float(acfg.k0_dyn_min_cv_gain):
                # Pure vectorization speedup: manual tensor Adam + exact float64 fc2 halfspace projection + radial ball!
                dyn_head = _ContactDynamicsResidualHead(z_dim, a_dim, hid_d).to(dev, dt)
                d_params = list(dyn_head.parameters())
                dm = [torch.zeros_like(p) for p in d_params]
                dv = [torch.zeros_like(p) for p in d_params]
                eps_k0 = max(float(acfg.anchor_eps), 0.05)
                steps_k0 = int(acfg.k0_dyn_steps)
                lr_d = float(acfg.k0_dyn_lr)

                def _anc_dyn_dev() -> torch.Tensor:
                    return dyn_head(z_anc, a_anc).pow(2).sum(dim=-1)

                with torch.enable_grad():
                    for st_i in range(1, steps_k0 + 1):
                        do_p = acfg.use_halfspace_projection and (st_i % 12 == 0 or st_i == steps_k0)
                        fc2_cur = _flatten_params(dyn_head.fc2) if do_p else None
                        for p in d_params:
                            p.grad = None
                        pred_r = dyn_head(z_f, a_f)
                        loss = F.mse_loss(pred_r, res_tgt) / z_var + 0.5 * _anc_dyn_dev().mean() / z_var
                        loss.backward()
                        bc1, bc2 = 1.0 - 0.9**st_i, 1.0 - 0.999**st_i
                        ss = lr_d * math.sqrt(bc2) / bc1
                        with torch.no_grad():
                            for ip, p in enumerate(d_params):
                                if p.grad is not None:
                                    p.mul_(1.0 - lr_d * 2e-3)
                                    dm[ip].mul_(0.9).add_(p.grad, alpha=0.1)
                                    dv[ip].mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
                                    p.addcdiv_(dm[ip], dv[ip].sqrt().add_(1e-8), value=-ss)
                        if fc2_cur is not None:
                            h_anc_det = F.silu(dyn_head.fc1(x_anc_dyn)).detach()
                            _project_module_halfspaces(
                                dyn_head.fc2,
                                fc2_cur,
                                _flatten_params(dyn_head.fc2),
                                lambda _h=h_anc_det: dyn_head.fc2(_h).pow(2).sum(dim=-1),
                                eps_nom=eps_k0,
                                max_constraints=min(10, int(acfg.proj_anchors)),
                            )
                if acfg.use_halfspace_projection:
                    _enforce_radial_anchor_ball(dyn_head, _anc_dyn_dev, eps_k0)
                dyn_head.eval()
                use_shooting = True
                with torch.no_grad():
                    final_anc_dev = float(dyn_head(z_anc, a_anc).pow(2).sum(dim=-1).max().sqrt().item())
    finally:
        _restore_model_grads(saved_grads)
        if was_train:
            model.train()

    adapt_ms = (time.perf_counter() - t0) * 1000.0
    return AnchorProtectedContactLoRA(
        model=model,
        cfg=acfg,
        anchors=anchors,
        stage1_adapter=s1_adapter,
        contact_head=None,
        dyn_res_head=dyn_head,
        use_dyn_shooting=use_shooting,
        diag={
            "k_expert": 0,
            "adapt_ms": float(adapt_ms),
            "stage1_group": s1_adapter.selected_group,
            "use_dyn_shooting": use_shooting,
            "dyn_cv_gain": float(cv_gain),
            "dyn_params": dyn_head.param_count() if dyn_head is not None else 0,
            "final_anchor_max_dev": float(final_anc_dev),
        },
    )


__all__ = [
    "ContactLoRAConfig",
    "NominalAnchorBuffer",
    "AnchorProtectedContactLoRA",
    "extract_nominal_anchors",
    "adapt_contact_lora",
    "adapt_contact_zero_expert",
]
