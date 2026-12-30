"""MQR x JEPA fused world model with INTACT intent-to-action operator and SADL diagnostics.

Implements the architecture in ``docs/MQR-JEPA.html`` Sections 02, 03, 06, and 07:
- Shared Encoder ``E_theta(o_t) -> h_enc`` and Projector ``g(h_enc) -> z_t`` (separating
  ``H`` and ``Z`` for exact SADL supply-demand analysis).
- Pluggable recurrent memory ``r_t`` (``orthogonal_ring``, ``orthogonal_cayley``, ``gru``,
  ``shift_register``, ``fixed_buffer``, ``no_memory``) receiving ONLY observation codes
  ``z_t`` (enforcing zero action leakage unless explicitly toggled for negative ablation).
- JEPA action-conditioned forward predictor ``P_phi(z_t, r_t^pred, a_t) -> z_hat_{t+1}``.
- INTACT isomorphic intent-to-action operator ``f_psi(z_t, r_t^act, m_t, a_{t-1}) -> a_hat_t``
  sharing parameters across local intent ``m_t^local`` and pre-action goal intent
  ``m_t^goal = sg(z_g) - z_t``.
- Supports three displacement modes for local intent (``obs_diff``, ``raw_diff``,
  ``compensated_diff``), four memory wiring modes (``dual_wired``, ``actor_only``,
  ``predictor_only``, ``no_memory``), and three inference modes (``Direct``, ``Guarded``,
  ``Pure CEM``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import RecurrentMemoryBase, build_memory, pair_separation_loss
from .sadl import SupplyAndDemandLoss, demand_regularizer


@dataclass
class WorldModelConfig:
    """Hyperparameters for MQRJEPAWorldModel."""

    obs_dim: int = 10
    action_dim: int = 2
    action_space: str = "continuous"  # "continuous" or "discrete"
    enc_dim: int = 32
    latent_dim: int = 16
    state_dim: int = 16
    hidden_dim: int = 64
    memory_kind: str = "orthogonal_ring"
    memory_wiring: str = "dual_wired"  # "dual_wired", "actor_only", "predictor_only", "no_memory"
    displacement_mode: str = "compensated_diff"  # "obs_diff", "raw_diff", "compensated_diff"
    projector_norm: str = "batch"  # "batch", "layer", or "none"
    use_local_intent: bool = True
    use_sadl: bool = False
    use_demand_reg: bool = True
    lambda_d: float = 0.05
    lambda_s: float = 0.15
    sadl_gamma: float = 9.0
    sadl_rho: float = 1e-3
    w_pred: float = 1.0
    w_goal_act: float = 1.0
    w_local_act: float = 0.5
    w_pair: float = 0.0
    n_rings: int = 1
    extra_scalars: int = 0
    input_conditioned_ring: bool = False
    retention: float = 1.0
    window_slots: int = 4
    shift_slots: int = 8
    action_leakage_ablation: bool = False


class MQRJEPAWorldModel(nn.Module):
    """Unified MQR + JEPA + INTACT + SADL world model."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        if cfg.memory_wiring not in ("dual_wired", "actor_only", "predictor_only", "no_memory"):
            raise ValueError(f"Unknown memory_wiring: {cfg.memory_wiring}")
        if cfg.displacement_mode not in ("obs_diff", "raw_diff", "compensated_diff"):
            raise ValueError(f"Unknown displacement_mode: {cfg.displacement_mode}")
        if cfg.action_space not in ("continuous", "discrete"):
            raise ValueError(f"Unknown action_space: {cfg.action_space}")
        self.cfg = cfg

        # Shared encoder E_theta(o_t) -> H
        self.encoder = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.enc_dim),
        )

        # Projector g(H) -> Z (BatchNorm option matches SADL Section 03 collapse mechanism)
        proj_layers = [nn.Linear(cfg.enc_dim, cfg.hidden_dim), nn.GELU(), nn.Linear(cfg.hidden_dim, cfg.latent_dim)]
        if cfg.projector_norm == "batch":
            proj_layers.append(nn.BatchNorm1d(cfg.latent_dim))
        elif cfg.projector_norm == "layer":
            proj_layers.append(nn.LayerNorm(cfg.latent_dim))
        self.projector = nn.Sequential(*proj_layers)

        # Memory receives observation code z_t (plus optional leaked action ONLY when testing leakage control).
        mem_in_dim = cfg.latent_dim + (cfg.action_dim if cfg.action_leakage_ablation else 0)
        mem_kind = "no_memory" if cfg.memory_wiring == "no_memory" else cfg.memory_kind
        self.memory: RecurrentMemoryBase = build_memory(
            mem_kind,
            mem_in_dim,
            cfg.state_dim,
            n_rings=cfg.n_rings,
            extra_scalars=cfg.extra_scalars,
            input_conditioned=cfg.input_conditioned_ring,
            retention=cfg.retention,
            window_slots=cfg.window_slots,
            n_slots=cfg.shift_slots,
        )

        # Projection mapping ring displacements (state_dim) into intent space (latent_dim)
        # so INTACT's single isomorphic operator f_psi consumes both goal and ring-compensated intents!
        self.ring_intent_proj = nn.Linear(cfg.state_dim, cfg.latent_dim)

        # JEPA action-conditioned forward predictor P_phi(z_t, r_t^pred, a_t) -> z_hat_{t+1}
        self.predictor = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.state_dim + cfg.action_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.latent_dim),
        )

        # INTACT isomorphic intent-to-action operator f_psi(z_t, r_t^act, m_t, a_{t-1}) -> a_t
        self.action_operator = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.state_dim + cfg.latent_dim + cfg.action_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.action_dim),
        )

        self.sadl = SupplyAndDemandLoss(
            gamma=cfg.sadl_gamma,
            rho=cfg.sadl_rho,
            lambda_d=cfg.lambda_d,
            lambda_s=cfg.lambda_s,
        )

    def encode(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode observations ``[..., obs_dim]`` into ``(H, Z)``."""
        orig_shape = obs.shape[:-1]
        flat = obs.reshape(-1, obs.shape[-1])
        h = self.encoder(flat)
        if self.cfg.projector_norm == "batch" and flat.shape[0] == 1 and self.training:
            # Avoid BatchNorm1d error on batch=1 during single-episode inference if training=True.
            was_train = self.projector.training
            self.projector.eval()
            z = self.projector(h)
            self.projector.train(was_train)
        else:
            z = self.projector(h)
        return h.view(*orig_shape, self.cfg.enc_dim), z.view(*orig_shape, self.cfg.latent_dim)

    def _wire_memory(self, r_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Route memory state to ``(r_actor, r_predictor)`` according to ``memory_wiring``."""
        zeros = torch.zeros_like(r_t)
        w = self.cfg.memory_wiring
        if w == "dual_wired":
            return r_t, r_t
        if w == "actor_only":
            return r_t, zeros
        if w == "predictor_only":
            return zeros, r_t
        return zeros, zeros

    def rollout_memory(
        self,
        obs_seq: torch.Tensor,
        *,
        write_mask: Optional[torch.Tensor] = None,
        leaked_actions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode an observation sequence ``[B, T, obs_dim]`` and advance recurrent memory."""
        h_enc, z_seq = self.encode(obs_seq)
        if self.cfg.action_leakage_ablation:
            if leaked_actions is None:
                leaked_actions = torch.zeros(
                    obs_seq.shape[0], obs_seq.shape[1], self.cfg.action_dim,
                    device=obs_seq.device, dtype=obs_seq.dtype,
                )
            mem_in = torch.cat([z_seq, leaked_actions], dim=-1)
        else:
            if leaked_actions is not None:
                raise RuntimeError("Action leakage into memory is prohibited unless action_leakage_ablation=True")
            mem_in = z_seq

        mem_out = self.memory.forward_sequence(mem_in, write_masks=write_mask)
        return {
            "h_enc": h_enc,
            "z_seq": z_seq,
            "z_last": z_seq[:, -1],
            "h_last": h_enc[:, -1],
            "r_seq": mem_out["states"],
            "r_last": mem_out["final_state"],
            "comp_diffs": mem_out["compensated_diffs"],
            "raw_diffs": mem_out["raw_diffs"],
        }

    def predict_next(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """JEPA action-conditioned forward predictor ``z_hat_{t+1} = z_t + P_phi(z_t, r_t^pred, a_t)``."""
        _, r_pred = self._wire_memory(r_t)
        delta_z = self.predictor(torch.cat([z_t, r_pred, action], dim=-1))
        return z_t + delta_z

    def _apply_action_head(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply shared INTACT operator ``f_psi(z_t, r_t^act, m_t, a_{t-1})``."""
        r_act, _ = self._wire_memory(r_t)
        raw = self.action_operator(torch.cat([z_t, r_act, intent, prev_action], dim=-1))
        if self.cfg.action_space == "continuous":
            return torch.tanh(raw)
        if legal_mask is not None:
            raw = raw.masked_fill(~legal_mask.bool(), -1e9)
        return raw

    def act_direct(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """INTACT Direct first action (0 candidates, before any forward predictor call)."""
        m_goal = z_goal.detach() - z_t
        return self._apply_action_head(z_t, r_t, m_goal, prev_action, legal_mask=legal_mask)

    @torch.no_grad()
    def act_pure_cem(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        n_samples: int = 128,
        n_elites: int = 16,
        n_iters: int = 4,
        horizon: int = 3,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, float]:
        """Pure CEM planning using ONLY the JEPA forward predictor ``P_phi``.

        Returns ``(best_first_action [B, action_dim], elapsed_ms)``.
        """
        if self.cfg.action_space != "continuous":
            raise ValueError("act_pure_cem currently supports continuous actions")
        t0 = time.perf_counter()
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        mean = torch.zeros(bsz, horizon, self.cfg.action_dim, device=dev, dtype=dt)
        std = torch.ones_like(mean) * 0.8

        z_rep = z_t.unsqueeze(1).expand(bsz, n_samples, -1).reshape(bsz * n_samples, -1)
        r_rep = r_t.unsqueeze(1).expand(bsz, n_samples, -1).reshape(bsz * n_samples, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, n_samples, -1).reshape(bsz * n_samples, -1)

        best_act = mean[:, 0]
        for _ in range(n_iters):
            noise = torch.randn(
                bsz, n_samples, horizon, self.cfg.action_dim, generator=gen, device=dev, dtype=dt
            )
            cands = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-1.0, 1.0)
            z_cur = z_rep
            for h_step in range(horizon):
                a_step = cands[:, :, h_step, :].reshape(bsz * n_samples, -1)
                z_cur = self.predict_next(z_cur, r_rep, a_step)
            cost = ((z_cur - zg_rep) ** 2).sum(dim=-1).view(bsz, n_samples)
            elite_idx = torch.topk(cost, k=min(n_elites, n_samples), largest=False, dim=1).indices
            gather_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, -1, horizon, self.cfg.action_dim)
            elites = torch.gather(cands, 1, gather_idx)
            mean = elites.mean(dim=1)
            std = elites.std(dim=1).clamp_min(0.05)
            best_idx = cost.argmin(dim=1)
            best_act = cands[torch.arange(bsz, device=dev), best_idx, 0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_act, elapsed_ms

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        n_candidates: int = 32,
        horizon: int = 2,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, float]:
        """INTACT Guarded inference: Direct proposal + symmetric/perturbed candidates scored by P_phi."""
        t0 = time.perf_counter()
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        direct_a = self.act_direct(z_t, r_t, z_goal, prev_action)  # [B, A]
        # Include Direct proposal, y-flipped branch proposal, and local Gaussian perturbations.
        flipped_a = direct_a.clone()
        if self.cfg.action_dim >= 2:
            flipped_a[:, 1] = -flipped_a[:, 1]
        n_rand = max(0, n_candidates - 2)
        cands_list = [direct_a.unsqueeze(1), flipped_a.unsqueeze(1)]
        if n_rand > 0:
            half = n_rand // 2
            noise1 = torch.randn(bsz, half, self.cfg.action_dim, generator=gen, device=dev, dtype=dt) * 0.25
            noise2 = torch.randn(bsz, n_rand - half, self.cfg.action_dim, generator=gen, device=dev, dtype=dt) * 0.25
            cands_list.append((direct_a.unsqueeze(1) + noise1).clamp(-1.0, 1.0))
            cands_list.append((flipped_a.unsqueeze(1) + noise2).clamp(-1.0, 1.0))
        first_cands = torch.cat(cands_list, dim=1)  # [B, K, A]
        k = first_cands.shape[1]

        z_cur = z_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        r_rep = r_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        a_step = first_cands.reshape(bsz * k, -1)
        z_cur = self.predict_next(z_cur, r_rep, a_step)
        for _ in range(horizon - 1):
            a_next = self.act_direct(z_cur, r_rep, zg_rep, a_step)
            z_cur = self.predict_next(z_cur, r_rep, a_next)
            a_step = a_next
        cost = ((z_cur - zg_rep) ** 2).sum(dim=-1).view(bsz, k)
        best_idx = cost.argmin(dim=1)
        best_act = first_cands[torch.arange(bsz, device=dev), best_idx]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_act, elapsed_ms

    def compute_local_intent(
        self,
        z_t: torch.Tensor,
        z_next: torch.Tensor,
        r_t: torch.Tensor,
        *,
        leaked_action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute local physical-change intent ``m_t^local`` according to ``displacement_mode``.

        - ``obs_diff``: ``z_{t+1} - z_t`` (standard INTACT)
        - ``raw_diff``: ``proj(r_{t+1} - r_t)`` where ``r_{t+1} = step(r_t, z_{t+1})``
        - ``compensated_diff``: ``proj(delta_t)`` where ``delta_t = r_{t+1} - Q_t r_t = B z_{t+1}``
          (note: ``r_t`` is ALSO fed alongside ``m_t^local`` into ``f_psi``, matching Section 07!).
        """
        mode = self.cfg.displacement_mode
        if mode == "obs_diff":
            return z_next - z_t
        if self.cfg.action_leakage_ablation:
            act_leak = (
                leaked_action
                if leaked_action is not None
                else torch.zeros(z_next.shape[0], self.cfg.action_dim, device=z_next.device, dtype=z_next.dtype)
            )
            mem_in = torch.cat([z_next, act_leak], dim=-1)
        else:
            mem_in = z_next
        r_next, delta_comp = self.memory.step(r_t, mem_in)
        if mode == "raw_diff":
            return self.ring_intent_proj(r_next - r_t)
        return self.ring_intent_proj(delta_comp)

    def training_loss(
        self,
        obs_seq: torch.Tensor,
        goal_obs: torch.Tensor,
        prev_action: torch.Tensor,
        action_target: torch.Tensor,
        next_obs: torch.Tensor,
        *,
        write_mask: Optional[torch.Tensor] = None,
        legal_mask: Optional[torch.Tensor] = None,
        extra_trans: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        pair_indices: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        precomputed_roll: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute full MQR x JEPA + INTACT + SADL loss on a batch of episodes.

        Args:
            obs_seq: ``[B, T, obs_dim]`` history up to and including decision step.
            goal_obs: ``[B, obs_dim]`` goal observation given before acting.
            prev_action: ``[B, action_dim]`` previous action before decision step.
            action_target: ``[B, action_dim]`` continuous action or ``[B]`` discrete class index.
            next_obs: ``[B, obs_dim]`` true post-action next observation.
            extra_trans: Optional tuple ``(obs_k, act_k, next_obs_k, r_k)`` for multi-step
                physical transitions (e.g., open + blocked-door transitions so JEPA forward
                predictor learns true physical wall/door collision dynamics!).
            pair_indices: Optional ``(idx_a, idx_b)`` of opposite-action twin histories for
                Proposition 3 separation loss ``L_pair``.
            precomputed_roll: Optional dict returned by ``rollout_memory`` to avoid running the
                recurrence twice per gradient step.
        """
        roll = precomputed_roll if precomputed_roll is not None else self.rollout_memory(obs_seq, write_mask=write_mask)
        z_t = roll["z_last"]
        r_t = roll["r_last"]

        # Pool next_obs and goal_obs with current decision observations during encoding so
        # BatchNorm1d projectors never receive a zero-variance batch of identical goal vectors!
        bsz = obs_seq.shape[0]
        if self.cfg.projector_norm == "batch" and self.training:
            pooled_obs = torch.cat([obs_seq[:, -1], next_obs, goal_obs], dim=0)
            h_p, z_p = self.encode(pooled_obs)
            h_next, h_goal = h_p[bsz : 2 * bsz], h_p[2 * bsz :]
            z_next, z_goal = z_p[bsz : 2 * bsz], z_p[2 * bsz :]
        else:
            h_next, z_next = self.encode(next_obs)
            h_goal, z_goal = self.encode(goal_obs)

        # 1) JEPA Forward Prediction Loss
        if self.cfg.action_space == "continuous":
            act_for_pred = action_target
        else:
            act_for_pred = F.one_hot(action_target.long(), num_classes=self.cfg.action_dim).to(z_t.dtype)

        z_next_pred = self.predict_next(z_t, r_t, act_for_pred)
        loss_pred = F.mse_loss(z_next_pred, z_next.detach())

        # Optional extra physical transitions (e.g. along closed-loop trajectory & blocked door)
        if extra_trans is not None:
            o_k, a_k, o_kn, r_k = extra_trans
            h_k, z_k = self.encode(o_k)
            _, z_kn = self.encode(o_kn)
            z_kn_pred = self.predict_next(z_k, r_k, a_k)
            loss_pred = 0.5 * (loss_pred + F.mse_loss(z_kn_pred, z_kn.detach()))
            # Also train INTACT on along-trajectory steps toward goal!
            m_goal_k = z_goal.detach().repeat_interleave(o_k.shape[0] // z_goal.shape[0], dim=0) if o_k.shape[0] % z_goal.shape[0] == 0 else None
            sadl_h_extra, sadl_z_extra = h_k, z_k
        else:
            sadl_h_extra = sadl_z_extra = None

        # 2) INTACT Goal-Intent Action Loss (deployment branch: sg(z_g) - z_t)
        a_goal_pred = self.act_direct(z_t, r_t, z_goal, prev_action, legal_mask=legal_mask)
        if self.cfg.action_space == "continuous":
            loss_act_goal = F.mse_loss(a_goal_pred, action_target)
        else:
            loss_act_goal = F.cross_entropy(a_goal_pred, action_target.long())

        # 3) INTACT Local-Intent Action Loss (training branch: encoder grad flows through z_{t+1}!)
        if self.cfg.use_local_intent:
            m_local = self.compute_local_intent(
                z_t, z_next, r_t,
                leaked_action=(act_for_pred if self.cfg.action_leakage_ablation else None),
            )
            a_local_pred = self._apply_action_head(z_t, r_t, m_local, prev_action, legal_mask=legal_mask)
            if self.cfg.action_space == "continuous":
                loss_act_local = F.mse_loss(a_local_pred, action_target)
            else:
                loss_act_local = F.cross_entropy(a_local_pred, action_target.long())
        else:
            loss_act_local = z_t.new_zeros(())

        # 4) SADL / Demand Regularization on pooled batch (H, Z) across sequence & next states
        # When sequences are very long (e.g. L=128..256), subsample evenly along time (up to 32 frames)
        # while always including cue frames (0..3) and decision frame (-1), keeping float64 SADL fast!
        t_len = roll["h_enc"].shape[1]
        if t_len > 24:
            t_idx = torch.unique(torch.cat([
                torch.arange(min(4, t_len), device=obs_seq.device),
                torch.linspace(0, t_len - 1, steps=20, device=obs_seq.device).long(),
            ]))
            h_seq_sub = roll["h_enc"][:, t_idx].reshape(-1, self.cfg.enc_dim)
            z_seq_sub = roll["z_seq"][:, t_idx].reshape(-1, self.cfg.latent_dim)
        else:
            h_seq_sub = roll["h_enc"].reshape(-1, self.cfg.enc_dim)
            z_seq_sub = roll["z_seq"].reshape(-1, self.cfg.latent_dim)
        h_pool = torch.cat([h_seq_sub, h_next, h_goal], dim=0)
        z_pool = torch.cat([z_seq_sub, z_next, z_goal], dim=0)
        if sadl_h_extra is not None:
            h_pool = torch.cat([h_pool, sadl_h_extra], dim=0)
            z_pool = torch.cat([z_pool, sadl_z_extra], dim=0)

        sadl_loss, sadl_info = self.sadl(h_pool, z_pool)
        if self.cfg.use_sadl:
            loss_reg = sadl_loss
        elif self.cfg.use_demand_reg:
            loss_reg = self.cfg.lambda_d * demand_regularizer(z_pool.double()).to(z_t.dtype)
        else:
            loss_reg = z_t.new_zeros(())

        # 5) Optional Proposition 3 Pair Separation Loss
        if self.cfg.w_pair > 0.0 and pair_indices is not None:
            idx_a, idx_b = pair_indices
            loss_pair = pair_separation_loss(r_t[idx_a], r_t[idx_b], action_gap=1.0)
        else:
            loss_pair = z_t.new_zeros(())

        total = (
            self.cfg.w_pred * loss_pred
            + self.cfg.w_goal_act * loss_act_goal
            + self.cfg.w_local_act * loss_act_local
            + loss_reg
            + self.cfg.w_pair * loss_pair
        )

        metrics = {
            "loss_total": float(total.detach()),
            "loss_pred": float(loss_pred.detach()),
            "loss_act_goal": float(loss_act_goal.detach()),
            "loss_act_local": float(loss_act_local.detach()),
            "loss_reg": float(loss_reg.detach()),
            "loss_pair": float(loss_pair.detach()),
            "exc_h": sadl_info["exc_h"],
            "exc_z": sadl_info["exc_z"],
            "tr": sadl_info["tr"],
            "eff_rank_h": sadl_info["eff_rank_h"],
            "eff_rank_z": sadl_info["eff_rank_z"],
            "ortho_err": self.memory.orthogonality_error(),
        }
        return total, metrics
