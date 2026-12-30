"""Strict-Parity SOTA JEPA & Embodied Control Baselines v2.

Enforces **100% recipe, architecture, loss-weight, and parameter-budget parity** between
all SOTA baselines and ``MQRJEPAZeroWorldModel`` (via the shared ``SharedBackboneConfig``
/ ``build_shared_encoder_projector`` factory):

1. ``peak_1nn``                : Non-parametric Peak-Memory + 1-NN (exact ``protocol_check.py``)
2. ``ema_latch_1nn``           : Non-parametric EMA/Mean/Std Latch + 1-NN
3. ``intact_sadl_direct``      : Markovian INTACT-JEPA v2 + SADL (Direct, 0-candidate)
4. ``window_intact``           : Explicit recent-``W=6`` frame stack + INTACT + SADL
5. ``lewm_cem``                : LeWM / V-JEPA Pure-CEM + SADL (no direct actor)
6. ``memjepa_gru``             : Live GRU memory + INTACT + SADL + MemJEPA latent erasure
7. ``memjepa_lstm``            : Live LSTM memory + INTACT + SADL + MemJEPA latent erasure
8. ``causal_transformer_jepa`` : Parameter-matched Causal Multi-Head Transformer + INTACT + SADL + erasure
9. ``jepa_ttt_selfsup``        : Paper-faithful Self-Sup JEPA-TTT (``adapt_actor=False``, ``K_expert=0``
                                 unlabeled target rollouts -> predictor update + Guarded/CEM planning)
10. ``jepa_ttt_supervised``    : Supervised JEPA-TTT (``adapt_actor=True`` on K expert demos)
11. ``base_lora``              : Frozen base backbone + compact low-rank LoRA residual adapter (matched
                                 storage budget for fair continual-learning comparison)
"""

from __future__ import annotations

import copy
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmark_v2 import (
    PushCubeV2Env,
    ReacherV2Env,
    RoboticsV2Episode,
    TwoRoomV2Env,
    build_dense_v2_tensors,
    episodes_v2_to_tensors,
    eval_lookup_baseline,
    rollout_v2_episode,
)
from .sadl import SupplyAndDemandLoss, demand_regularizer


# ---------------------------------------------------------------------------
# Strict Recipe Parity Factory (Shared with zero_fusion.py!)
# ---------------------------------------------------------------------------


@dataclass
class SharedBackboneConfig:
    """Single source of truth for encoder/projector architecture & loss weights across ALL v2 models."""

    obs_dim: int = 13
    action_dim: int = 2
    enc_dim: int = 32
    latent_dim: int = 16
    state_dim: int = 16
    hidden_dim: int = 64
    projector_norm: str = "layer"     # "layer" or "batch"
    # Strictly identical training recipe knobs across MQR-JEPA-Zero and all SOTA baselines!
    prev_action_dropout: float = 0.25
    w_pred: float = 1.0
    w_goal_act: float = 1.5
    w_local_act: float = 0.5
    w_erasure: float = 0.15           # MemJEPA-style latent erasure regularization weight
    erasure_prob: float = 0.10        # probability of erasing a latent frame during sequence training
    lambda_d: float = 0.05
    lambda_s: float = 0.15
    sadl_gamma: float = 9.0
    sadl_rho: float = 1e-3
    lr: float = 3e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0


# Alias matching @fewshot-eng #41 blueprint
RecipeConfig = SharedBackboneConfig


def build_shared_encoder(in_dim: int, hidden_dim: int, enc_dim: int) -> nn.Sequential:
    """Canonical 3-layer GELU encoder ``E_theta`` shared by MQR-JEPA-Zero & all SOTA v2 baselines."""
    return nn.Sequential(
        nn.Linear(int(in_dim), int(hidden_dim)),
        nn.GELU(),
        nn.Linear(int(hidden_dim), int(hidden_dim)),
        nn.GELU(),
        nn.Linear(int(hidden_dim), int(enc_dim)),
    )


def build_shared_projector(
    enc_dim: int,
    hidden_dim: int,
    latent_dim: int,
    norm: str = "layer",
) -> nn.Sequential:
    """Canonical 2-layer GELU + LayerNorm/BatchNorm projector ``g(H) -> Z``."""
    layers: List[nn.Module] = [
        nn.Linear(int(enc_dim), int(hidden_dim)),
        nn.GELU(),
        nn.Linear(int(hidden_dim), int(latent_dim)),
    ]
    if norm == "layer":
        layers.append(nn.LayerNorm(int(latent_dim)))
    elif norm == "batch":
        layers.append(nn.BatchNorm1d(int(latent_dim)))
    return nn.Sequential(*layers)


def build_shared_encoder_projector(
    cfg: SharedBackboneConfig,
    *,
    in_dim_override: Optional[int] = None,
) -> Tuple[nn.Sequential, nn.Sequential]:
    """Instantiate exact matched ``(encoder, projector)`` pair from ``SharedBackboneConfig``."""
    in_dim = int(cfg.obs_dim if in_dim_override is None else in_dim_override)
    return (
        build_shared_encoder(in_dim, cfg.hidden_dim, cfg.enc_dim),
        build_shared_projector(cfg.enc_dim, cfg.hidden_dim, cfg.latent_dim, norm=cfg.projector_norm),
    )


def count_parameters(model: nn.Module, *, trainable_only: bool = False) -> int:
    """Count total (or trainable-only) parameters in a PyTorch module."""
    if trainable_only:
        return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------------------
# Causal Multi-Head Self-Attention Memory (Parameter-Matched Transformer-JEPA)
# ---------------------------------------------------------------------------


class _SinusoidalPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / max(d_model, 2)))
        pe[:, 0::2] = torch.sin(pos * div)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(pos * div[:-1])
        else:
            pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        if t <= self.pe.shape[0]:
            return x + self.pe[:t].unsqueeze(0).to(dtype=x.dtype, device=x.device)
        # Dynamic sinusoidal fallback for long delay extrapolation beyond max_len
        d_model = x.shape[-1]
        pos = torch.arange(0, t, dtype=torch.float32, device=x.device).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32, device=x.device) * (-math.log(10000.0) / max(d_model, 2)))
        pe_dyn = torch.zeros(t, d_model, device=x.device, dtype=torch.float32)
        pe_dyn[:, 0::2] = torch.sin(pos * div)
        pe_dyn[:, 1::2] = torch.cos(pos * (div[:-1] if d_model % 2 == 1 else div))
        return x + pe_dyn.unsqueeze(0).to(dtype=x.dtype)


class CausalTransformerMemory(nn.Module):
    """Parameter-matched 2-layer causal self-attention backbone over latent sequence ``z_{0..t}``."""

    def __init__(
        self,
        input_dim: int,
        state_dim: int,
        *,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.state_dim = int(state_dim)
        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = _SinusoidalPosEnc(d_model, max_len=512)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_proj = nn.Linear(d_model, state_dim)

    def forward_sequence(self, z_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal self-attention over ``z_seq [B, T, D]`` -> ``(r_seq [B, T, S], r_last [B, S])``."""
        t = z_seq.shape[1]
        h = self.pos_enc(self.in_proj(z_seq))
        causal_mask = torch.triu(
            torch.full((t, t), float("-inf"), device=z_seq.device, dtype=z_seq.dtype), diagonal=1
        )
        out = self.encoder(h, mask=causal_mask)
        r_seq = self.out_proj(out)
        return r_seq, r_seq[:, -1]


# ---------------------------------------------------------------------------
# Unified SOTA v2 World Model (Strict Parity across All Neural Baselines)
# ---------------------------------------------------------------------------


@dataclass
class SOTABaselineV2Config:
    kind: str = "intact_sadl_direct"
    # Valid neural kinds:
    #   "intact_sadl_direct", "window_intact", "lewm_cem",
    #   "memjepa_gru", "memjepa_lstm", "causal_transformer_jepa"
    recipe: SharedBackboneConfig = None  # type: ignore[assignment]
    window_k: int = 6
    transformer_d_model: int = 32
    transformer_heads: int = 4
    transformer_layers: int = 2
    cem_samples: int = 192
    cem_elites: int = 24
    cem_iters: int = 5
    cem_horizon: int = 5
    macro_stride: int = 3
    guarded_candidates: int = 32
    guarded_horizon: int = 2
    guarded_margin: float = 0.25
    w_state_preserve: float = 0.5

    def __post_init__(self) -> None:
        if self.recipe is None:
            self.recipe = SharedBackboneConfig()


class SOTABaselineV2Model(nn.Module):
    """Unified strict-parity implementation of all neural SOTA v2 baselines."""

    NEURAL_KINDS = (
        "intact_sadl_direct",
        "window_intact",
        "lewm_cem",
        "memjepa_gru",
        "memjepa_lstm",
        "causal_transformer_jepa",
    )

    def __init__(self, cfg: SOTABaselineV2Config) -> None:
        super().__init__()
        if cfg.kind not in self.NEURAL_KINDS:
            raise ValueError(f"Unknown neural SOTA v2 kind: {cfg.kind}")
        self.cfg = cfg
        r = cfg.recipe
        self.recipe = r

        self.is_window = cfg.kind == "window_intact"
        self.is_pure_cem = cfg.kind == "lewm_cem"
        self.is_gru = cfg.kind == "memjepa_gru"
        self.is_lstm = cfg.kind == "memjepa_lstm"
        self.is_transformer = cfg.kind == "causal_transformer_jepa"
        self.has_memory = self.is_gru or self.is_lstm or self.is_transformer

        in_obs_dim = r.obs_dim * (cfg.window_k if self.is_window else 1)
        self.encoder, self.projector = build_shared_encoder_projector(r, in_dim_override=in_obs_dim)

        if self.is_gru:
            self.gru_cell: Optional[nn.GRUCell] = nn.GRUCell(r.latent_dim + r.action_dim, r.state_dim)
            # Standard long-horizon update-gate bias=+1.0 (in PyTorch GRUCell: h'=(1-z)*n + z*h)
            with torch.no_grad():
                h_s = int(r.state_dim)
                self.gru_cell.bias_ih[h_s : 2 * h_s].fill_(1.0)
            self.lstm_cell: Optional[nn.LSTMCell] = None
            self.transformer_mem: Optional[CausalTransformerMemory] = None
        elif self.is_lstm:
            self.gru_cell = None
            self.lstm_cell = nn.LSTMCell(r.latent_dim + r.action_dim, r.state_dim)
            # Standard Jozefowicz et al. (2015) forget-gate bias=+1.0 for long-horizon memory
            with torch.no_grad():
                h_s = int(r.state_dim)
                self.lstm_cell.bias_ih[h_s : 2 * h_s].fill_(1.0)
            self.transformer_mem = None
        elif self.is_transformer:
            self.gru_cell = None
            self.lstm_cell = None
            self.transformer_mem = CausalTransformerMemory(
                r.latent_dim + r.action_dim,
                r.state_dim,
                d_model=cfg.transformer_d_model,
                n_heads=cfg.transformer_heads,
                n_layers=cfg.transformer_layers,
            )
        else:
            self.gru_cell = None
            self.lstm_cell = None
            self.transformer_mem = None

        mem_dim = r.state_dim if self.has_memory else 0
        self._mem_dim = mem_dim

        # Forward JEPA predictor P_phi(z_t, [r_t], a_t) -> z_t + delta_z
        self.predictor = nn.Sequential(
            nn.Linear(r.latent_dim + mem_dim + r.action_dim, r.hidden_dim),
            nn.GELU(),
            nn.Linear(r.hidden_dim, r.hidden_dim),
            nn.GELU(),
            nn.Linear(r.hidden_dim, r.latent_dim),
        )
        self.use_macro_pred = bool(self.is_pure_cem and cfg.macro_stride > 1)
        self.aux_state_head: Optional[nn.Module] = (
            nn.Linear(r.latent_dim, r.obs_dim) if self.is_pure_cem else None
        )

        # Shared INTACT isomorphic intent-to-action operator f_psi(z_t, [r_t], m_t, a_{t-1}) -> a_t
        if not self.is_pure_cem:
            self.action_operator: Optional[nn.Module] = nn.Sequential(
                nn.Linear(r.latent_dim + mem_dim + r.latent_dim + r.action_dim, r.hidden_dim),
                nn.GELU(),
                nn.Linear(r.hidden_dim, r.hidden_dim),
                nn.GELU(),
                nn.Linear(r.hidden_dim, r.action_dim),
            )
        else:
            self.action_operator = None

        self.sadl = SupplyAndDemandLoss(
            gamma=r.sadl_gamma,
            rho=r.sadl_rho,
            lambda_d=r.lambda_d,
            lambda_s=r.lambda_s,
        )

    def _windowize_seq(self, obs_seq: torch.Tensor) -> torch.Tensor:
        if not self.is_window:
            return obs_seq
        bsz, steps, dim = obs_seq.shape
        k = self.cfg.window_k
        pad = obs_seq[:, :1, :].expand(bsz, k - 1, dim)
        padded = torch.cat([pad, obs_seq], dim=1)
        return torch.cat([padded[:, off : off + steps, :] for off in range(k)], dim=-1)

    def encode_raw(self, raw_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = raw_obs.shape[:-1]
        flat = raw_obs.reshape(-1, raw_obs.shape[-1])
        h = self.encoder(flat)
        if self.recipe.projector_norm == "batch" and flat.shape[0] == 1 and self.training:
            was = self.projector.training
            self.projector.eval()
            z = self.projector(h)
            self.projector.train(was)
        else:
            z = self.projector(h)
        return h.view(*orig_shape, self.recipe.enc_dim), z.view(*orig_shape, self.recipe.latent_dim)

    def encode_obs(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_window:
            obs = obs.repeat(1, self.cfg.window_k)
        return self.encode_raw(obs)

    def _build_prev_act_seq(self, obs_seq: torch.Tensor, hist_actions: Optional[torch.Tensor]) -> torch.Tensor:
        """Align previous actions ``[0, a_0, ..., a_{T-2}]`` with ``obs_seq [B, T, D]`` (strictly causal!)."""
        bsz, steps, _ = obs_seq.shape
        a_dim = self.recipe.action_dim
        zeros = obs_seq.new_zeros(bsz, 1, a_dim)
        if hist_actions is None or hist_actions.shape[1] == 0:
            return obs_seq.new_zeros(bsz, steps, a_dim)
        # hist_actions has shape [B, T-1, A]; prepend zero for t=0 so step t sees ONLY a_{t-1}!
        take = min(hist_actions.shape[1], steps - 1)
        if take == steps - 1:
            return torch.cat([zeros, hist_actions[:, :take, :]], dim=1)
        pad = obs_seq.new_zeros(bsz, steps - 1 - take, a_dim)
        return torch.cat([zeros, hist_actions[:, :take, :], pad], dim=1)

    def rollout_history(
        self,
        obs_seq: torch.Tensor,
        *,
        hist_actions: Optional[torch.Tensor] = None,
        erasure_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Encode sequence ``[B, T, D]`` and advance GRU/LSTM/Transformer memory causally."""
        bsz, steps, _ = obs_seq.shape
        if self.is_window:
            h_enc, z_seq = self.encode_raw(self._windowize_seq(obs_seq))
        else:
            h_enc, z_seq = self.encode_raw(obs_seq)

        z_in = z_seq * erasure_mask.unsqueeze(-1) if erasure_mask is not None else z_seq
        pa_seq = self._build_prev_act_seq(obs_seq, hist_actions)
        mem_in = torch.cat([z_in, pa_seq], dim=-1)  # strictly causal [z_t, a_{t-1}]

        if self.is_gru and self.gru_cell is not None:
            # Fused fast GRU forward matching exact GRUCell weights!
            h0 = z_seq.new_zeros(1, bsz, self.recipe.state_dim)
            r_seq, h_n = torch._VF.gru(
                mem_in,
                h0,
                (self.gru_cell.weight_ih, self.gru_cell.weight_hh, self.gru_cell.bias_ih, self.gru_cell.bias_hh),
                True, 1, 0.0, self.training, False, True,
            )
            state_carry: Any = h_n[0]
            r_last = h_n[0]
        elif self.is_lstm and self.lstm_cell is not None:
            h0 = z_seq.new_zeros(1, bsz, self.recipe.state_dim)
            c0 = z_seq.new_zeros(1, bsz, self.recipe.state_dim)
            r_seq, h_n, c_n = torch._VF.lstm(
                mem_in,
                (h0, c0),
                (self.lstm_cell.weight_ih, self.lstm_cell.weight_hh, self.lstm_cell.bias_ih, self.lstm_cell.bias_hh),
                True, 1, 0.0, self.training, False, True,
            )
            state_carry = (h_n[0], c_n[0])
            r_last = h_n[0]
        elif self.is_transformer and self.transformer_mem is not None:
            r_seq, r_last = self.transformer_mem.forward_sequence(mem_in)
            state_carry = mem_in  # causal token history buffer
        else:
            r_seq = z_seq.new_zeros(bsz, steps, self.recipe.state_dim)
            r_last = r_seq[:, -1]
            state_carry = r_last

        return {
            "h_enc": h_enc,
            "z_seq": z_seq,
            "z_last": z_seq[:, -1],
            "r_seq": r_seq,
            "r_last": r_last,
            "state_carry": state_carry,
        }

    def step_memory_online(
        self,
        z_t: torch.Tensor,
        prev_action: torch.Tensor,
        state_carry: Any,
        *,
        max_ctx: int = 256,
    ) -> Tuple[torch.Tensor, Any]:
        """Update live memory online at every closed-loop MuJoCo control step."""
        mem_in = torch.cat([z_t, prev_action], dim=-1)
        if self.is_gru and self.gru_cell is not None:
            h_next = self.gru_cell(mem_in, state_carry)
            return h_next, h_next
        if self.is_lstm and self.lstm_cell is not None:
            h_next, c_next = self.lstm_cell(mem_in, state_carry)
            return h_next, (h_next, c_next)
        if self.is_transformer and self.transformer_mem is not None:
            new_hist = torch.cat([state_carry, mem_in.unsqueeze(1)], dim=1)
            if new_hist.shape[1] > max_ctx:
                new_hist = new_hist[:, -max_ctx:, :]
            _, r_last = self.transformer_mem.forward_sequence(new_hist)
            return r_last, new_hist
        return z_t.new_zeros(z_t.shape[0], self.recipe.state_dim), state_carry

    def predict_next(self, z_t: torch.Tensor, r_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([z_t, r_t, action], dim=-1) if self._mem_dim > 0 else torch.cat([z_t, action], dim=-1)
        return z_t + self.predictor(inp)

    def apply_action_head(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        if self.action_operator is None:
            raise RuntimeError(f"Baseline '{self.cfg.kind}' has no direct actor head")
        inp = (
            torch.cat([z_t, r_t, intent, prev_action], dim=-1)
            if self._mem_dim > 0
            else torch.cat([z_t, intent, prev_action], dim=-1)
        )
        return torch.tanh(self.action_operator(inp))

    def act_direct(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        return self.apply_action_head(z_t, r_t, z_goal.detach() - z_t, prev_action)

    @torch.no_grad()
    def act_pure_cem(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        init_mean: Optional[torch.Tensor] = None,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_s = self.cfg.cem_samples
        n_e = self.cfg.cem_elites
        iters = self.cfg.cem_iters
        horiz = self.cfg.cem_horizon
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        if init_mean is not None and init_mean.shape == (bsz, horiz, self.recipe.action_dim):
            mean = init_mean.clone()
            std = torch.ones_like(mean) * 0.55
        else:
            mean = torch.zeros(bsz, horiz, self.recipe.action_dim, device=dev, dtype=dt)
            std = torch.ones_like(mean) * 0.85

        z_rep = z_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
        r_rep = r_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1)

        best_act = mean[:, 0]
        for _ in range(iters):
            noise = torch.randn(bsz, n_s, horiz, self.recipe.action_dim, generator=gen, device=dev, dtype=dt)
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
            g_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, -1, horiz, self.recipe.action_dim)
            elites = torch.gather(cands, 1, g_idx)
            mean = elites.mean(dim=1)
            std = elites.std(dim=1).clamp_min(0.05)
            best_idx = cost.argmin(dim=1)
            best_act = cands[torch.arange(bsz, device=dev), best_idx, 0]
        return best_act, mean

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        r_t: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        seed: int = 0,
    ) -> torch.Tensor:
        """Predictor-guarded candidate selection (used by True Self-Sup JEPA-TTT with adapted P_phi!)."""
        n_c = self.cfg.guarded_candidates
        horiz = self.cfg.guarded_horizon
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        direct_a = self.act_direct(z_t, r_t, z_goal, prev_action)
        cands_list = [direct_a.unsqueeze(1)]
        n_rand = max(0, n_c - 1)
        if n_rand > 0:
            # Mix local perturbations + wider exploratory candidates so adapted P_phi can correct large shifts!
            n_loc = n_rand // 2
            n_wide = n_rand - n_loc
            cands_list.append(
                (direct_a.unsqueeze(1) + torch.randn(bsz, n_loc, self.recipe.action_dim, generator=gen, device=dev, dtype=dt) * 0.25).clamp(-1.0, 1.0)
            )
            cands_list.append(
                torch.empty(bsz, n_wide, self.recipe.action_dim, device=dev, dtype=dt).uniform_(-1.0, 1.0, generator=gen)
            )
        first_cands = torch.cat(cands_list, dim=1)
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
        cost = ((z_cur - zg_rep) ** 2).sum(dim=-1).view(bsz, k)
        best_idx = cost.argmin(dim=1)
        return first_cands[torch.arange(bsz, device=dev), best_idx]


# ---------------------------------------------------------------------------
# Parameter Budget Matcher (Ensures SOTA Baselines >= MQR Parameter Budget)
# ---------------------------------------------------------------------------


def match_hidden_dim_v2(
    kind: str,
    target_params: int,
    base_recipe: SharedBackboneConfig,
    *,
    window_k: int = 6,
    min_hidden: int = 32,
    max_hidden: int = 160,
) -> SOTABaselineV2Config:
    """Return ``SOTABaselineV2Config`` with total params >= ``target_params`` (closest fair match)."""
    best_h = base_recipe.hidden_dim
    best_excess = float("inf")
    for h in range(min_hidden, max_hidden + 1, 2):
        rec = copy.deepcopy(base_recipe)
        rec.hidden_dim = h
        cfg = SOTABaselineV2Config(kind=kind, recipe=rec, window_k=window_k)
        n_p = count_parameters(SOTABaselineV2Model(cfg))
        if n_p >= target_params:
            excess = n_p - target_params
            if excess < best_excess:
                best_excess = excess
                best_h = h
            break
    rec_fin = copy.deepcopy(base_recipe)
    rec_fin.hidden_dim = best_h
    return SOTABaselineV2Config(kind=kind, recipe=rec_fin, window_k=window_k)


# ---------------------------------------------------------------------------
# Real MuJoCo Exploratory & Unlabeled Autonomous Rollout Collectors
# ---------------------------------------------------------------------------


def collect_v2_exploratory_transitions(
    env: Any,
    episodes: Sequence[RoboticsV2Episode],
    *,
    n_random_per_ep: int = 8,
    hold_steps: int = 1,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Collect real ``mujoco.mj_step`` off-policy transitions for accurate JEPA predictors."""
    rng = np.random.default_rng(int(seed))
    obs_l, act_l, next_l, ep_l = [], [], [], []
    hs = max(1, int(hold_steps))

    for i, ep in enumerate(episodes):
        t_nav = len(ep.nav_actions)
        for _ in range(n_random_per_ep):
            t_idx = int(rng.integers(0, max(1, t_nav)))
            if isinstance(env, TwoRoomV2Env):
                env.reset(
                    qpos=ep.init_qpos, qvel=ep.init_qvel, goal_xy=ep.goal_xy,
                    open_door=ep.regime, env_params=ep.env_params,
                )
            elif isinstance(env, ReacherV2Env):
                env.reset(
                    qpos=ep.init_qpos, qvel=ep.init_qvel, goal_xy=ep.goal_xy,
                    regime=ep.regime, env_params=ep.env_params,
                )
            elif isinstance(env, PushCubeV2Env):
                env.reset(
                    goal_xy=ep.goal_xy, obs_goal_xy=ep.meta.get("obs_goal_xy", ep.goal_xy),
                    regime=ep.regime, qpos=ep.init_qpos, qvel=ep.init_qvel, env_params=ep.env_params,
                )
            else:
                raise TypeError(f"Unsupported env: {type(env)}")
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


def collect_unlabeled_target_rollouts(
    env: Any,
    base_policy_factory: Callable[[RoboticsV2Episode], Callable[[np.ndarray, int, np.ndarray], np.ndarray]],
    seed_episodes: Sequence[RoboticsV2Episode],
    *,
    explore_noise: float = 0.35,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Collect **ZERO-EXPERT (K_expert=0)** unlabeled target-env transitions via base policy + exploration noise.

    Shared identically by ``True Self-Sup JEPA-TTT`` and ``ZeroExpertDynamicsAdapter``!
    Never accesses ``ep.nav_actions`` or any expert label — strictly autonomous real-MuJoCo interaction!
    """
    rng = np.random.default_rng(int(seed))
    obs_l, prev_l, act_l, next_l, goal_l, ep_l = [], [], [], [], [], []
    max_steps = int(getattr(env.cfg, "max_steps", getattr(env.cfg, "max_nav_steps", 45)))

    for i, ep in enumerate(seed_episodes):
        if isinstance(env, TwoRoomV2Env):
            obs = env.reset(
                qpos=ep.init_qpos, qvel=ep.init_qvel, goal_xy=ep.goal_xy,
                open_door=ep.regime, env_params=ep.env_params,
            )
        elif isinstance(env, ReacherV2Env):
            obs = env.reset(
                qpos=ep.init_qpos, qvel=ep.init_qvel, goal_xy=ep.goal_xy,
                regime=ep.regime, env_params=ep.env_params,
            )
        elif isinstance(env, PushCubeV2Env):
            obs = env.reset(
                goal_xy=ep.goal_xy, obs_goal_xy=ep.meta.get("obs_goal_xy", ep.goal_xy),
                regime=ep.regime, qpos=ep.init_qpos, qvel=ep.init_qvel, env_params=ep.env_params,
            )
        else:
            raise TypeError(f"Unsupported env: {type(env)}")

        pol = base_policy_factory(ep)
        prev_a = ep.prev_action.copy()
        for step in range(max_steps):
            a_base = np.asarray(pol(obs, step, prev_a), dtype=np.float32)
            # Mix base-policy rollout + zero-mean exploration bursts to excite all actuator axes!
            if step % 3 == 0:
                a_exec = np.clip(a_base + rng.normal(0.0, explore_noise, size=a_base.shape), -1.0, 1.0).astype(np.float32)
            else:
                a_exec = np.clip(a_base, -1.0, 1.0).astype(np.float32)
            o_nxt, info = env.step_physics(a_exec)
            obs_l.append(obs.copy())
            prev_l.append(prev_a.copy())
            act_l.append(a_exec.copy())
            next_l.append(o_nxt.copy())
            goal_l.append(ep.goal_obs.copy())
            ep_l.append(i)
            prev_a = a_exec
            obs = o_nxt
            if info.get("reached", False) or info.get("contact_violation", False):
                break

    return {
        "obs": np.stack(obs_l, axis=0),
        "prev_action": np.stack(prev_l, axis=0),
        "action": np.stack(act_l, axis=0),
        "next_obs": np.stack(next_l, axis=0),
        "goal_obs": np.stack(goal_l, axis=0),
        "ep_idx": np.asarray(ep_l, dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# Strict-Parity Trainer (MemJEPA Erasure + SADL + INTACT + Anti-Copycat Dropout)
# ---------------------------------------------------------------------------


def _build_full_episode_tensors(
    episodes: Sequence[RoboticsV2Episode],
    *,
    macro_horizon: int = 3,
    device: torch.device | str = "cpu",
) -> Dict[str, Any]:
    """Pack full continuous episodes ``[obs_seq, nav_obs[1:]]`` for exact train/eval live-memory parity."""
    n_ep = len(episodes)
    obs_dim = episodes[0].obs_seq.shape[-1]
    act_dim = episodes[0].nav_actions.shape[-1]
    t_hist = episodes[0].obs_seq.shape[0]
    t_dec = t_hist - 1
    max_full = max(t_hist + ep.nav_actions.shape[0] for ep in episodes)

    full_obs = np.zeros((n_ep, max_full, obs_dim), dtype=np.float32)
    full_act = np.zeros((n_ep, max(max_full - 1, 0), act_dim), dtype=np.float32)
    per_ep_obs: List[np.ndarray] = []
    per_ep_pa: List[np.ndarray] = []
    per_ep_act: List[np.ndarray] = []
    per_ep_nxt: List[np.ndarray] = []
    per_ep_mac: List[np.ndarray] = []
    per_ep_tidx: List[np.ndarray] = []

    for i, ep in enumerate(episodes):
        t_nav = ep.nav_actions.shape[0]
        seq_o = np.concatenate([ep.obs_seq, ep.nav_obs[1:]], axis=0)
        seq_a = (
            np.concatenate([ep.hist_actions, ep.nav_actions], axis=0)
            if ep.hist_actions.shape[0] > 0
            else ep.nav_actions
        )
        full_obs[i, : seq_o.shape[0]] = seq_o
        if seq_o.shape[0] < max_full:
            full_obs[i, seq_o.shape[0] :] = seq_o[-1]
        if seq_a.shape[0] > 0:
            full_act[i, : seq_a.shape[0]] = seq_a

        pa_list = [ep.prev_action] + [ep.nav_actions[t - 1] for t in range(1, t_nav)]
        mac_list = [ep.nav_obs[min(t + macro_horizon, t_nav)] for t in range(t_nav)]
        per_ep_obs.append(ep.nav_obs[:t_nav].astype(np.float32))
        per_ep_pa.append(np.stack(pa_list, axis=0).astype(np.float32))
        per_ep_act.append(ep.nav_actions.astype(np.float32))
        per_ep_nxt.append(ep.nav_obs[1 : t_nav + 1].astype(np.float32))
        per_ep_mac.append(np.stack(mac_list, axis=0).astype(np.float32))
        per_ep_tidx.append(np.arange(t_dec, t_dec + t_nav, dtype=np.int64))

    return {
        "full_obs": torch.from_numpy(full_obs).to(device),
        "full_act": torch.from_numpy(full_act).to(device),
        "t_dec": t_dec,
        "ep_obs": [torch.from_numpy(x).to(device) for x in per_ep_obs],
        "ep_pa": [torch.from_numpy(x).to(device) for x in per_ep_pa],
        "ep_act": [torch.from_numpy(x).to(device) for x in per_ep_act],
        "ep_nxt": [torch.from_numpy(x).to(device) for x in per_ep_nxt],
        "ep_mac": [torch.from_numpy(x).to(device) for x in per_ep_mac],
        "ep_tidx": [torch.from_numpy(x).to(device) for x in per_ep_tidx],
    }


def train_sota_v2_baseline(
    train_episodes: Sequence[RoboticsV2Episode],
    cfg: SOTABaselineV2Config,
    *,
    env: Optional[Any] = None,
    seed: int = 0,
    steps: int = 500,
    batch_nav: int = 256,
    ep_batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> SOTABaselineV2Model:
    """Train any neural SOTA v2 baseline with 100% recipe parity against ``MQRJEPAZeroWorldModel``."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    r = cfg.recipe
    model = SOTABaselineV2Model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=r.lr, weight_decay=r.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=r.lr * 0.05)

    n_ep = len(train_episodes)
    ep_t = episodes_v2_to_tensors(train_episodes, device=dev)
    stride = cfg.macro_stride if model.use_macro_pred else 1
    dense = build_dense_v2_tensors(train_episodes, macro_horizon=stride, device=dev)
    n_dense = dense["obs"].shape[0]
    has_hist = ep_t["obs_seq"].shape[1] > 1
    full_t = _build_full_episode_tensors(train_episodes, macro_horizon=stride, device=dev) if model.has_memory else None

    expl_t = None
    if env is not None:
        expl_np = collect_v2_exploratory_transitions(
            env, train_episodes, n_random_per_ep=8, hold_steps=stride, seed=seed + 31
        )
        expl_t = {
            "obs": torch.from_numpy(expl_np["obs"]).to(dev),
            "action": torch.from_numpy(expl_np["action"]).to(dev),
            "next_obs": torch.from_numpy(expl_np["next_obs"]).to(dev),
            "ep_idx": torch.from_numpy(expl_np["ep_idx"]).to(dev),
        }

    # Precompute Window-INTACT dense history stacks along trajectories
    if model.is_window:
        w_obs_l, w_nxt_l = [], []
        k = cfg.window_k
        for ep in train_episodes:
            full_o = np.concatenate([ep.obs_seq[:-1], ep.nav_obs], axis=0)
            off0 = ep.obs_seq.shape[0] - 1
            for t in range(ep.nav_actions.shape[0]):
                end_i = off0 + t + 1
                idxs = [max(0, end_i - k + j) for j in range(k)]
                idxs_n = [max(0, end_i + 1 - k + j) for j in range(k)]
                w_obs_l.append(full_o[idxs].reshape(-1))
                w_nxt_l.append(full_o[idxs_n].reshape(-1))
        dense_w_obs = torch.from_numpy(np.stack(w_obs_l)).to(dev)
        dense_w_nxt = torch.from_numpy(np.stack(w_nxt_l)).to(dev)
    else:
        dense_w_obs = dense_w_nxt = None

    rng = torch.Generator(device=dev).manual_seed(int(seed) + 77)
    model.train()
    for _ in range(steps):
        opt.zero_grad()

        if model.has_memory and full_t is not None:
            # Exact live-memory parity: roll out memory over BOTH delay AND full closed-loop nav trajectory!
            if n_ep > ep_batch_size:
                ep_sel = torch.randperm(n_ep, generator=rng, device=dev)[:ep_batch_size]
            else:
                ep_sel = torch.arange(n_ep, device=dev)
            ep_sel_list = ep_sel.tolist()
            t_dec = int(full_t["t_dec"])

            roll_full = model.rollout_history(
                full_t["full_obs"][ep_sel], hist_actions=full_t["full_act"][ep_sel]
            )
            z_dec = roll_full["z_seq"][:, t_dec]
            r_dec = roll_full["r_seq"][:, t_dec]
            h_goal, z_goal = model.encode_obs(ep_t["goal_obs"][ep_sel])
            h_nxt0, z_nxt0 = model.encode_obs(ep_t["next_obs"][ep_sel])
            first_act_b = ep_t["first_action"][ep_sel]
            prev_act_b = ep_t["prev_action"][ep_sel]

            # 1) JEPA Forward Prediction (decision step + live delay steps!)
            loss_pred = F.mse_loss(model.predict_next(z_dec, r_dec, first_act_b), z_nxt0.detach())
            if has_hist and t_dec > 0:
                z_h_cur = roll_full["z_seq"][:, :t_dec, :].reshape(-1, r.latent_dim)
                r_h_cur = roll_full["r_seq"][:, :t_dec, :].reshape(-1, r.state_dim)
                a_h_cur = ep_t["hist_actions"][ep_sel].reshape(-1, r.action_dim)
                z_h_nxt = roll_full["z_seq"][:, 1 : t_dec + 1, :].reshape(-1, r.latent_dim)
                sub_h = min(256, z_h_cur.shape[0])
                idx_h = torch.randint(0, z_h_cur.shape[0], (sub_h,), generator=rng, device=dev)
                loss_pred = 0.5 * (
                    loss_pred
                    + F.mse_loss(
                        model.predict_next(z_h_cur[idx_h], r_h_cur[idx_h], a_h_cur[idx_h]),
                        z_h_nxt[idx_h].detach(),
                    )
                )

            # 2) Dense closed-loop minibatch indexed at EXACT live step memory r_full[local_ep, t_dec + nav_step]!
            cat_obs = torch.cat([full_t["ep_obs"][i] for i in ep_sel_list], dim=0)
            cat_pa = torch.cat([full_t["ep_pa"][i] for i in ep_sel_list], dim=0)
            cat_act = torch.cat([full_t["ep_act"][i] for i in ep_sel_list], dim=0)
            cat_nxt = torch.cat([full_t["ep_nxt"][i] for i in ep_sel_list], dim=0)
            cat_tidx = torch.cat([full_t["ep_tidx"][i] for i in ep_sel_list], dim=0)
            cat_loc = torch.cat(
                [torch.full((full_t["ep_obs"][i].shape[0],), loc_i, dtype=torch.long, device=dev) for loc_i, i in enumerate(ep_sel_list)],
                dim=0,
            )
            mb = min(batch_nav, cat_obs.shape[0])
            idx = torch.randint(0, cat_obs.shape[0], (mb,), generator=rng, device=dev)
            loc_sub = cat_loc[idx]
            tidx_sub = cat_tidx[idx]
            r_sub = roll_full["r_seq"][loc_sub, tidx_sub]
            zg_sub = z_goal[loc_sub]
            a_sub = cat_act[idx]
            pa_sub = cat_pa[idx]
            h_o, z_o = model.encode_obs(cat_obs[idx])
            h_n, z_n = model.encode_obs(cat_nxt[idx])
            loss_pred = loss_pred + 0.5 * F.mse_loss(model.predict_next(z_o, r_sub, a_sub), z_n.detach())

            if expl_t is not None:
                # Map exploratory transitions from episodes in ep_sel using decision-step memory r_dec
                ep_map = torch.full((n_ep,), -1, dtype=torch.long, device=dev)
                ep_map[ep_sel] = torch.arange(len(ep_sel_list), device=dev)
                mapped = ep_map[expl_t["ep_idx"]]
                valid = torch.nonzero(mapped >= 0, as_tuple=False).squeeze(-1)
                if valid.numel() > 0:
                    mbe = min(128, valid.numel())
                    pick = valid[torch.randint(0, valid.numel(), (mbe,), generator=rng, device=dev)]
                    _, ze0 = model.encode_obs(expl_t["obs"][pick])
                    _, ze1 = model.encode_obs(expl_t["next_obs"][pick])
                    re = r_dec[mapped[pick]]
                    loss_pred = loss_pred + 0.75 * F.mse_loss(
                        model.predict_next(ze0, re, expl_t["action"][pick]), ze1.detach()
                    )

            # 3) INTACT Action Losses (identical prev_action_dropout & weights!)
            if r.prev_action_dropout > 0.0:
                keep_d = (torch.rand(len(ep_sel_list), 1, generator=rng, device=dev) > r.prev_action_dropout).to(pa_sub.dtype)
                keep_s = (torch.rand(mb, 1, generator=rng, device=dev) > r.prev_action_dropout).to(pa_sub.dtype)
                pa_dec_in = keep_d * prev_act_b
                pa_sub_in = keep_s * pa_sub
            else:
                pa_dec_in = prev_act_b
                pa_sub_in = pa_sub

            a_dec_g = model.act_direct(z_dec, r_dec, z_goal, pa_dec_in)
            a_sub_g = model.act_direct(z_o, r_sub, zg_sub, pa_sub_in)
            loss_act_goal = 0.5 * F.mse_loss(a_dec_g, first_act_b) + F.mse_loss(a_sub_g, a_sub)

            a_dec_l = model.apply_action_head(z_dec, r_dec, z_nxt0 - z_dec, pa_dec_in)
            a_sub_l = model.apply_action_head(z_o, r_sub, z_n - z_o, pa_sub_in)
            loss_act_local = 0.5 * (F.mse_loss(a_dec_l, first_act_b) + F.mse_loss(a_sub_l, a_sub))

            # 4) MemJEPA-style Latent Erasure Regularization on delay history
            if has_hist and r.w_erasure > 0.0:
                obs_seq_b = ep_t["obs_seq"][ep_sel]
                hist_act_b = ep_t["hist_actions"][ep_sel]
                bsz_e, t_e, _ = obs_seq_b.shape
                e_mask = (torch.rand(bsz_e, t_e, generator=rng, device=dev) > r.erasure_prob).to(z_dec.dtype)
                e_mask[:, -1] = 1.0
                roll_er = model.rollout_history(obs_seq_b, hist_actions=hist_act_b, erasure_mask=e_mask)
                loss_erasure = F.mse_loss(
                    model.predict_next(z_dec, roll_er["r_last"], first_act_b), z_nxt0.detach()
                ) + F.mse_loss(
                    model.act_direct(z_dec, roll_er["r_last"], z_goal, prev_act_b), first_act_b
                )
            else:
                loss_erasure = z_dec.new_zeros(())
        else:
            roll = model.rollout_history(ep_t["obs_seq"], hist_actions=ep_t["hist_actions"])
            z_dec = roll["z_last"]
            r_dec = roll["r_last"]
            h_goal, z_goal = model.encode_obs(ep_t["goal_obs"])
            h_nxt0, z_nxt0 = model.encode_obs(ep_t["next_obs"])

            # 1) JEPA Forward Prediction (decision step + live delay steps if has_hist!)
            z_pred0 = model.predict_next(z_dec, r_dec, ep_t["first_action"])
            loss_pred = F.mse_loss(z_pred0, z_nxt0.detach())
            if has_hist and ep_t["hist_actions"].shape[1] > 0:
                z_h_cur = roll["z_seq"][:, :-1, :].reshape(-1, r.latent_dim)
                r_h_cur = roll["r_seq"][:, :-1, :].reshape(-1, r.state_dim)
                a_h_cur = ep_t["hist_actions"].reshape(-1, r.action_dim)
                z_h_nxt = roll["z_seq"][:, 1:, :].reshape(-1, r.latent_dim)
                sub_h = min(256, z_h_cur.shape[0])
                idx_h = torch.randint(0, z_h_cur.shape[0], (sub_h,), generator=rng, device=dev)
                loss_pred = 0.5 * (
                    loss_pred
                    + F.mse_loss(
                        model.predict_next(z_h_cur[idx_h], r_h_cur[idx_h], a_h_cur[idx_h]),
                        z_h_nxt[idx_h].detach(),
                    )
                )

            # 2) Dense closed-loop minibatch
            mb = min(batch_nav, n_dense)
            idx = torch.randint(0, n_dense, (mb,), generator=rng, device=dev)
            ep_sub = dense["ep_idx"][idx]
            r_sub = r_dec[ep_sub]
            zg_sub = z_goal[ep_sub]
            a_sub = dense["action"][idx]
            pa_sub = dense["prev_action"][idx]

            if model.is_window and dense_w_obs is not None and dense_w_nxt is not None:
                h_o, z_o = model.encode_raw(dense_w_obs[idx])
                h_n, z_n = model.encode_raw(dense_w_nxt[idx])
            else:
                h_o, z_o = model.encode_obs(dense["obs"][idx])
                nxt_obs_t = dense["macro_obs"][idx] if model.use_macro_pred else dense["next_obs"][idx]
                h_n, z_n = model.encode_obs(nxt_obs_t)

            loss_pred = loss_pred + 0.5 * F.mse_loss(model.predict_next(z_o, r_sub, a_sub), z_n.detach())

            if expl_t is not None:
                mbe = min(128, expl_t["obs"].shape[0])
                idxe = torch.randint(0, expl_t["obs"].shape[0], (mbe,), generator=rng, device=dev)
                _, ze0 = model.encode_obs(expl_t["obs"][idxe])
                _, ze1 = model.encode_obs(expl_t["next_obs"][idxe])
                re = r_dec[expl_t["ep_idx"][idxe]]
                loss_pred = loss_pred + 0.75 * F.mse_loss(
                    model.predict_next(ze0, re, expl_t["action"][idxe]), ze1.detach()
                )

            # 3) INTACT Action Losses (or Pure-CEM auxiliary state preservation)
            if not model.is_pure_cem:
                if r.prev_action_dropout > 0.0:
                    keep_d = (torch.rand(len(ep_t["prev_action"]), 1, generator=rng, device=dev) > r.prev_action_dropout).to(pa_sub.dtype)
                    keep_s = (torch.rand(mb, 1, generator=rng, device=dev) > r.prev_action_dropout).to(pa_sub.dtype)
                    pa_dec_in = keep_d * ep_t["prev_action"]
                    pa_sub_in = keep_s * pa_sub
                else:
                    pa_dec_in = ep_t["prev_action"]
                    pa_sub_in = pa_sub

                a_dec_g = model.act_direct(z_dec, r_dec, z_goal, pa_dec_in)
                a_sub_g = model.act_direct(z_o, r_sub, zg_sub, pa_sub_in)
                loss_act_goal = 0.5 * F.mse_loss(a_dec_g, ep_t["first_action"]) + F.mse_loss(a_sub_g, a_sub)

                a_dec_l = model.apply_action_head(z_dec, r_dec, z_nxt0 - z_dec, pa_dec_in)
                a_sub_l = model.apply_action_head(z_o, r_sub, z_n - z_o, pa_sub_in)
                loss_act_local = 0.5 * (F.mse_loss(a_dec_l, ep_t["first_action"]) + F.mse_loss(a_sub_l, a_sub))
            else:
                loss_act_goal = z_dec.new_zeros(())
                loss_act_local = z_dec.new_zeros(())
                if model.aux_state_head is not None and cfg.w_state_preserve > 0.0:
                    loss_pred = loss_pred + cfg.w_state_preserve * (
                        F.mse_loss(model.aux_state_head(z_o), dense["obs"][idx])
                        + F.mse_loss(model.aux_state_head(z_goal), ep_t["goal_obs"])
                    )
            loss_erasure = z_dec.new_zeros(())

        # 5) Exact SADL Regularization on pooled (H, Z)
        h_pool = torch.cat([h_o, h_n, h_goal], dim=0)
        z_pool = torch.cat([z_o, z_n, z_goal], dim=0)
        loss_sadl, _ = model.sadl(h_pool, z_pool)

        total = (
            r.w_pred * loss_pred
            + r.w_goal_act * loss_act_goal
            + r.w_local_act * loss_act_local
            + r.w_erasure * loss_erasure
            + loss_sadl
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), r.grad_clip)
        opt.step()
        sched.step()

    model.eval()
    return model


# ---------------------------------------------------------------------------
# True Self-Supervised JEPA-TTT, Supervised JEPA-TTT, and Base + LoRA
# ---------------------------------------------------------------------------


def adapt_jepa_ttt_selfsup(
    base_model: SOTABaselineV2Model,
    unlabeled_transitions: Dict[str, np.ndarray],
    *,
    steps: int = 80,
    lr: float = 5e-3,
    anchor_reg: float = 1e-3,
    device: torch.device | str = "cpu",
) -> Tuple[SOTABaselineV2Model, float]:
    """Paper-faithful **True Self-Sup JEPA-TTT** (``adapt_actor=False``, ``K_expert=0``).

    Freezes encoder, projector, memory, AND actor head; updates ONLY the forward predictor
    ``P_phi`` via self-supervised JEPA forward prediction on unlabeled target-world rollouts!
    Must be evaluated via ``inference_mode="guarded"`` or ``"pure_cem"`` so the updated
    world model actively guides action selection!
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    adapted = copy.deepcopy(base_model).to(dev)
    if len(unlabeled_transitions["obs"]) == 0:
        adapted.eval()
        return adapted, (time.perf_counter() - t0) * 1000.0

    for p in adapted.parameters():
        p.requires_grad_(False)
    trainable = list(adapted.predictor.parameters())
    for p in trainable:
        p.requires_grad_(True)
    init_snap = [p.detach().clone() for p in trainable]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

    obs_t = torch.from_numpy(unlabeled_transitions["obs"]).to(dev)
    act_t = torch.from_numpy(unlabeled_transitions["action"]).to(dev)
    nxt_t = torch.from_numpy(unlabeled_transitions["next_obs"]).to(dev)

    adapted.eval()
    with torch.no_grad():
        _, z_o = adapted.encode_obs(obs_t)
        _, z_n = adapted.encode_obs(nxt_t)
        r_zero = z_o.new_zeros(z_o.shape[0], adapted.recipe.state_dim)

    adapted.predictor.train()
    for _ in range(steps):
        opt.zero_grad()
        z_hat = adapted.predict_next(z_o, r_zero, act_t)
        loss = F.mse_loss(z_hat, z_n)
        if anchor_reg > 0.0:
            loss = loss + anchor_reg * sum(((p - p0) ** 2).mean() for p, p0 in zip(trainable, init_snap))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()

    adapted.eval()
    return adapted, (time.perf_counter() - t0) * 1000.0


def adapt_jepa_ttt_supervised(
    base_model: SOTABaselineV2Model,
    support_episodes: Sequence[RoboticsV2Episode],
    *,
    steps: int = 70,
    lr: float = 5e-3,
    anchor_reg: float = 1e-3,
    device: torch.device | str = "cpu",
) -> Tuple[SOTABaselineV2Model, float]:
    """Supervised JEPA-TTT (``adapt_actor=True``): frozen encoder/projector, adapts predictor + actor on K demos."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    adapted = copy.deepcopy(base_model).to(dev)
    if len(support_episodes) == 0:
        adapted.eval()
        return adapted, (time.perf_counter() - t0) * 1000.0

    for p in adapted.parameters():
        p.requires_grad_(False)
    trainable = list(adapted.predictor.parameters())
    if adapted.action_operator is not None:
        trainable.extend(list(adapted.action_operator.parameters()))
    for p in trainable:
        p.requires_grad_(True)
    init_snap = [p.detach().clone() for p in trainable]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

    ep_t = episodes_v2_to_tensors(support_episodes, device=dev)
    dense = build_dense_v2_tensors(support_episodes, macro_horizon=2, device=dev)

    adapted.eval()
    with torch.no_grad():
        roll = adapted.rollout_history(ep_t["obs_seq"], hist_actions=ep_t["hist_actions"])
        z_dec, r_dec = roll["z_last"], roll["r_last"]
        _, z_goal = adapted.encode_obs(ep_t["goal_obs"])
        _, z_nxt0 = adapted.encode_obs(ep_t["next_obs"])
        _, z_o = adapted.encode_obs(dense["obs"])
        _, z_n = adapted.encode_obs(dense["next_obs"])
        r_sub = r_dec[dense["ep_idx"]]
        zg_sub = z_goal[dense["ep_idx"]]

    adapted.predictor.train()
    if adapted.action_operator is not None:
        adapted.action_operator.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = 0.5 * F.mse_loss(adapted.predict_next(z_dec, r_dec, ep_t["first_action"]), z_nxt0)
        loss = loss + F.mse_loss(adapted.predict_next(z_o, r_sub, dense["action"]), z_n)
        if adapted.action_operator is not None:
            ag0 = adapted.act_direct(z_dec, r_dec, z_goal, ep_t["prev_action"])
            agn = adapted.act_direct(z_o, r_sub, zg_sub, dense["prev_action"])
            al0 = adapted.apply_action_head(z_dec, r_dec, z_nxt0 - z_dec, ep_t["prev_action"])
            aln = adapted.apply_action_head(z_o, r_sub, z_n - z_o, dense["prev_action"])
            loss = loss + 0.5 * F.mse_loss(ag0, ep_t["first_action"]) + 1.5 * F.mse_loss(agn, dense["action"])
            loss = loss + 0.25 * (F.mse_loss(al0, ep_t["first_action"]) + F.mse_loss(aln, dense["action"]))
        if anchor_reg > 0.0:
            loss = loss + anchor_reg * sum(((p - p0) ** 2).mean() for p, p0 in zip(trainable, init_snap))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()

    adapted.eval()
    return adapted, (time.perf_counter() - t0) * 1000.0


class BasePlusLoRAAdapter(nn.Module):
    """Frozen base model + compact low-rank LoRA action residual (matched storage budget for continual eval)."""

    def __init__(self, base_model: SOTABaselineV2Model, *, rank: int = 2) -> None:
        super().__init__()
        self.base_model = copy.deepcopy(base_model).eval()
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        r = base_model.recipe
        in_dim = r.latent_dim + r.latent_dim + r.action_dim  # [z_t, m_goal, a_base]
        self.rank = int(rank)
        self.lora_a = nn.Linear(in_dim, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, r.action_dim, bias=True)
        nn.init.normal_(self.lora_a.weight, std=0.05)
        nn.init.zeros_(self.lora_b.weight)
        nn.init.zeros_(self.lora_b.bias)

    def adapter_param_count(self) -> int:
        return int(sum(p.numel() for p in (*self.lora_a.parameters(), *self.lora_b.parameters())))

    def act(self, z_t: torch.Tensor, r_t: torch.Tensor, z_goal: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        a_base = self.base_model.act_direct(z_t, r_t, z_goal, prev_action)
        feat = torch.cat([z_t, z_goal.detach() - z_t, a_base], dim=-1)
        return torch.clamp(a_base + self.lora_b(self.lora_a(feat)), -1.0, 1.0)


def adapt_base_lora(
    base_model: SOTABaselineV2Model,
    support_episodes: Sequence[RoboticsV2Episode],
    *,
    rank: int = 3,
    steps: int = 80,
    lr: float = 1e-2,
    device: torch.device | str = "cpu",
) -> Tuple[BasePlusLoRAAdapter, float]:
    """Fit compact ``Base + LoRA`` adapter (< 128 params at rank=3!) on K support episodes."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    lora = BasePlusLoRAAdapter(base_model, rank=rank).to(dev)
    if len(support_episodes) == 0:
        lora.eval()
        return lora, (time.perf_counter() - t0) * 1000.0

    ep_t = episodes_v2_to_tensors(support_episodes, device=dev)
    dense = build_dense_v2_tensors(support_episodes, macro_horizon=2, device=dev)
    with torch.no_grad():
        roll = lora.base_model.rollout_history(ep_t["obs_seq"], hist_actions=ep_t["hist_actions"])
        r_dec = roll["r_last"]
        _, z_goal = lora.base_model.encode_obs(ep_t["goal_obs"])
        _, z_o = lora.base_model.encode_obs(dense["obs"])
        r_sub = r_dec[dense["ep_idx"]]
        zg_sub = z_goal[dense["ep_idx"]]

    opt = torch.optim.AdamW(list(lora.lora_a.parameters()) + list(lora.lora_b.parameters()), lr=lr, weight_decay=1e-3)
    lora.train()
    lora.base_model.eval()
    for _ in range(steps):
        opt.zero_grad()
        pred = lora.act(z_o, r_sub, zg_sub, dense["prev_action"])
        loss = F.mse_loss(pred, dense["action"])
        loss.backward()
        opt.step()
    lora.eval()
    return lora, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Unified Live Closed-Loop MuJoCo v2 Evaluator
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_sota_v2_baseline(
    model: SOTABaselineV2Model | BasePlusLoRAAdapter,
    env: Any,
    eval_episodes: Sequence[RoboticsV2Episode],
    *,
    inference_mode: Optional[str] = None,
    live_memory_update: bool = True,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate any SOTA v2 model via LIVE closed-loop MuJoCo 3.3.7 rollouts."""
    is_lora = isinstance(model, BasePlusLoRAAdapter)
    base_cpu = copy.deepcopy(model.base_model if is_lora else model).cpu().eval()
    lora_cpu = copy.deepcopy(model).cpu().eval() if is_lora else None

    if inference_mode is None:
        inf_mode = "pure_cem" if base_cpu.is_pure_cem else "direct"
    else:
        inf_mode = inference_mode

    ep_t = episodes_v2_to_tensors(eval_episodes, device="cpu")
    roll = base_cpu.rollout_history(ep_t["obs_seq"], hist_actions=ep_t["hist_actions"])
    _, z_goal = base_cpu.encode_obs(ep_t["goal_obs"])

    successes, raw_reached, collisions, hit_walls, hit_barriers = [], [], [], [], []
    final_dists, first_accs, step_lat_ms = [], [], []

    for i, ep in enumerate(eval_episodes):
        zg_i = z_goal[i : i + 1]
        r_init = roll["r_last"][i : i + 1]
        sc = roll["state_carry"]
        if base_cpu.is_lstm:
            carry_init: Any = (sc[0][i : i + 1], sc[1][i : i + 1])
        else:
            carry_init = sc[i : i + 1]

        k = base_cpu.cfg.window_k
        hist_buf: deque[np.ndarray] = deque(maxlen=k)
        tail = ep.obs_seq[-k:]
        for _ in range(max(0, k - len(tail))):
            hist_buf.append(tail[0].copy())
        for row in tail:
            hist_buf.append(row.copy())

        live_state: Dict[str, Any] = {"r": r_init, "carry": carry_init, "cem_mean": None}

        def policy_fn(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            t0 = time.perf_counter()
            if base_cpu.is_window:
                if step_idx > 0:
                    hist_buf.append(obs_np.copy())
                stacked = np.concatenate(list(hist_buf), axis=-1).astype(np.float32)
                _, z_c = base_cpu.encode_raw(torch.from_numpy(stacked).unsqueeze(0))
            else:
                _, z_c = base_cpu.encode_obs(torch.from_numpy(obs_np).unsqueeze(0))
            pa_t = torch.from_numpy(prev_a_np).unsqueeze(0)

            # Live step-by-step memory update during closed-loop navigation!
            if live_memory_update and base_cpu.has_memory and step_idx > 0:
                r_c, carry_c = base_cpu.step_memory_online(z_c, pa_t, live_state["carry"])
                live_state["r"] = r_c
                live_state["carry"] = carry_c
            else:
                r_c = live_state["r"]

            if is_lora and lora_cpu is not None:
                act = lora_cpu.act(z_c, r_c, zg_i, pa_t)[0].numpy()
            elif inf_mode == "direct":
                act = base_cpu.act_direct(z_c, r_c, zg_i, pa_t)[0].numpy()
            elif inf_mode == "guarded":
                act = base_cpu.act_guarded(z_c, r_c, zg_i, pa_t, seed=seed + i * 97 + step_idx)[0].numpy()
            elif inf_mode == "pure_cem":
                prev_m = live_state["cem_mean"]
                warm = torch.cat([prev_m[:, 1:, :], prev_m[:, -1:, :]], dim=1) if prev_m is not None else None
                act_t, mean_p = base_cpu.act_pure_cem(
                    z_c, r_c, zg_i, init_mean=warm, seed=seed + i * 97 + step_idx
                )
                live_state["cem_mean"] = mean_p
                act = act_t[0].numpy()
            else:
                raise ValueError(f"Unknown inference_mode: {inf_mode}")

            step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            return act

        res = rollout_v2_episode(env, ep, policy_fn)
        coll = bool(res["contact_violation"])
        ok = bool(res["reached"] and not coll)
        successes.append(float(ok))
        raw_reached.append(float(res.get("raw_reached", res["reached"])))
        collisions.append(float(coll))
        hit_walls.append(float(res.get("hit_wall", False)))
        hit_barriers.append(float(res.get("hit_barrier", False)))
        final_dists.append(float(res["final_dist"]))
        first_accs.append(float(res.get("first_action_correct", ok)))

    mean_lat = float(np.mean(step_lat_ms)) if step_lat_ms else 0.0
    return {
        "success_rate": float(np.mean(successes)),
        "raw_reached": float(np.mean(raw_reached)),
        "collision_rate": float(np.mean(collisions)),
        "hit_wall_rate": float(np.mean(hit_walls)),
        "hit_barrier_rate": float(np.mean(hit_barriers)),
        "final_dist": float(np.mean(final_dists)),
        "first_action_acc": float(np.mean(first_accs)),
        "latency_ms": mean_lat,
        "control_hz": float(1000.0 / max(mean_lat, 1e-6)),
        "param_count": float(count_parameters(base_cpu)),
        "adapter_param_count": float(lora_cpu.adapter_param_count() if lora_cpu is not None else 0),
    }
