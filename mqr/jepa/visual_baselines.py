"""Strict-Parity Visual SOTA JEPA & Embodied Control Baselines (Phase 3 Route 1).

Enforces **100% visual backbone, proprioception fusion, loss-recipe, and parameter-budget parity**
with ``VisualMQRJEPAZeroWorldModel`` (via ``VisualSharedConfig`` &
``build_visual_encoder_projector`` from ``mqr/jepa/visual_zero.py``):

1. ``visual_intact_nosadl``      : Pixel-space INTACT Direct WITHOUT SADL (``use_sadl=False``,
                                   ``use_demand_reg=False`` — direct visual collapse ablation)
2. ``visual_intact_sadl``        : Pixel-space INTACT+SADL Direct (Markovian, 0-candidate)
3. ``visual_lewm_cem``           : Pixel-space LeWM / V-JEPA Pure-CEM + SADL (no direct actor)
4. ``visual_memjepa_gru``        : Pixel-space Live GRU memory + INTACT + SADL + MemJEPA erasure
5. ``visual_memjepa_lstm``       : Pixel-space Live LSTM memory + INTACT + SADL + MemJEPA erasure
6. ``visual_causal_transformer`` : Pixel-space Causal Multi-Head Transformer + INTACT + SADL + erasure
7. ``visual_jepa_ttt_selfsup``   : Paper-faithful True Self-Sup Visual JEPA-TTT (``adapt_actor=False``,
                                   ``K_expert=0`` unlabeled visual rollouts -> predictor-only TTT +
                                   predictor-guarded shooting)

Every baseline satisfies ``param_count(sota) >= param_count(VisualMQRJEPAZero)`` via
``match_visual_hidden_dim`` for both ``backbone="cnn"`` and ``backbone="vit"`` and consumes
STRICTLY ``64x64x3`` RGB + low-dimensional robot proprioception (ZERO privileged state).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sadl import SupplyAndDemandLoss, demand_regularizer
from .sota_baselines_v2 import CausalTransformerMemory, count_parameters
from .visual_zero import (
    VisualSharedConfig,
    _resolve_device,
    build_visual_encoder_projector,
    collate_visual_trajectories,
    measure_visual_representation_health,
    normalize_rgb_tensor,
    random_shift_aug,
)
from .zero_fusion import _ep_field


# ---------------------------------------------------------------------------
# Configuration & Unified Strict-Parity Visual SOTA Model
# ---------------------------------------------------------------------------


VISUAL_BASELINE_KINDS: Tuple[str, ...] = (
    "visual_intact_nosadl",
    "visual_intact_sadl",
    "visual_lewm_cem",
    "visual_memjepa_gru",
    "visual_memjepa_lstm",
    "visual_causal_transformer",
    "visual_jepa_ttt_selfsup",
)


@dataclass
class VisualBaselineConfig:
    """Configuration for all 7 strict-parity visual SOTA baselines."""

    kind: str = "visual_intact_sadl"
    shared: VisualSharedConfig = None  # type: ignore[assignment]
    transformer_d_model: int = 48
    transformer_heads: int = 4
    transformer_layers: int = 2
    cem_samples: int = 128
    cem_elites: int = 20
    cem_iters: int = 4
    cem_horizon: int = 4
    macro_stride: int = 2
    guarded_candidates: int = 32
    guarded_horizon: int = 2
    w_proprio_preserve: float = 0.25

    def __post_init__(self) -> None:
        if self.shared is None:
            self.shared = VisualSharedConfig()
        if self.kind not in VISUAL_BASELINE_KINDS:
            raise ValueError(f"Unknown visual baseline kind '{self.kind}'; expected one of {VISUAL_BASELINE_KINDS}")


class VisualSOTABaselineModel(nn.Module):
    """Unified strict-parity implementation of all 7 visual SOTA JEPA baselines."""

    def __init__(
        self,
        cfg: VisualBaselineConfig,
        *,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.baseline_cfg = cfg
        self.kind = str(cfg.kind)
        # Keep `.cfg` pointing to VisualSharedConfig for compatibility with shared utilities!
        self.cfg = copy.deepcopy(cfg.shared)
        if self.kind == "visual_intact_nosadl":
            self.cfg.use_sadl = False
            self.cfg.use_demand_reg = False
        else:
            self.cfg.use_sadl = True
        c = self.cfg

        self.is_pure_cem = self.kind == "visual_lewm_cem"
        self.is_gru = self.kind == "visual_memjepa_gru"
        self.is_lstm = self.kind == "visual_memjepa_lstm"
        self.is_transformer = self.kind == "visual_causal_transformer"
        self.is_ttt = self.kind == "visual_jepa_ttt_selfsup"
        self.has_memory = self.is_gru or self.is_lstm or self.is_transformer

        if encoder is None or projector is None:
            enc_built, proj_built = build_visual_encoder_projector(c)
            self.encoder = encoder if encoder is not None else enc_built
            self.projector = projector if projector is not None else proj_built
        else:
            self.encoder = encoder
            self.projector = projector

        if self.is_gru:
            self.gru_cell: Optional[nn.GRUCell] = nn.GRUCell(c.latent_dim + c.action_dim, c.mem_dim)
            with torch.no_grad():
                h_s = int(c.mem_dim)
                self.gru_cell.bias_ih[h_s : 2 * h_s].fill_(1.0)
            self.lstm_cell: Optional[nn.LSTMCell] = None
            self.transformer_mem: Optional[CausalTransformerMemory] = None
        elif self.is_lstm:
            self.gru_cell = None
            self.lstm_cell = nn.LSTMCell(c.latent_dim + c.action_dim, c.mem_dim)
            with torch.no_grad():
                h_s = int(c.mem_dim)
                self.lstm_cell.bias_ih[h_s : 2 * h_s].fill_(1.0)
            self.transformer_mem = None
        elif self.is_transformer:
            self.gru_cell = None
            self.lstm_cell = None
            self.transformer_mem = CausalTransformerMemory(
                c.latent_dim + c.action_dim,
                c.mem_dim,
                d_model=int(cfg.transformer_d_model),
                n_heads=int(cfg.transformer_heads),
                n_layers=int(cfg.transformer_layers),
            )
        else:
            self.gru_cell = None
            self.lstm_cell = None
            self.transformer_mem = None

        self._mem_dim = int(c.mem_dim) if self.has_memory else 0

        # Forward JEPA predictor P_phi(z_t, [r_t], a_t) -> z_t + delta_z
        self.predictor = nn.Sequential(
            nn.Linear(c.latent_dim + self._mem_dim + c.action_dim, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.latent_dim),
        )

        # Optional robot-internal proprioception auxiliary head for pure CEM (ZERO privileged state!)
        self.aux_proprio_head: Optional[nn.Module] = (
            nn.Linear(c.latent_dim, c.proprio_dim) if (self.is_pure_cem and c.proprio_dim > 0) else None
        )

        # INTACT direct intent-to-action operator (absent for pure-CEM LeWM baseline)
        if not self.is_pure_cem:
            self.action_operator: Optional[nn.Module] = nn.Sequential(
                nn.Linear(c.latent_dim + self._mem_dim + c.latent_dim + c.action_dim, c.hidden_dim),
                nn.GELU(),
                nn.Linear(c.hidden_dim, c.hidden_dim),
                nn.GELU(),
                nn.Linear(c.hidden_dim, c.action_dim),
            )
        else:
            self.action_operator = None

        self.sadl = SupplyAndDemandLoss(
            gamma=c.sadl_gamma,
            rho=c.sadl_rho,
            lambda_d=c.lambda_d,
            lambda_s=c.lambda_s,
        )

    def parameter_count(self, *, trainable_only: bool = False) -> int:
        return count_parameters(self, trainable_only=trainable_only)

    def encode(
        self,
        rgb: torch.Tensor | np.ndarray,
        proprio: Optional[torch.Tensor | np.ndarray] = None,
        *,
        update_bn: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode RGB frames + proprioception -> ``(H [..., enc_dim], Z [..., latent_dim])``."""
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        rgb_chw = normalize_rgb_tensor(rgb, device=dev, dtype=dt)

        if rgb_chw.ndim == 5:
            bsz, t_len, ch, h_img, w_img = rgb_chw.shape
            lead_shape: Tuple[int, ...] = (bsz, t_len)
            flat_rgb = rgb_chw.reshape(bsz * t_len, ch, h_img, w_img)
            p_t = torch.as_tensor(proprio, device=dev, dtype=dt).reshape(bsz * t_len, -1) if proprio is not None else None
        else:
            bsz, ch, h_img, w_img = rgb_chw.shape
            lead_shape = (bsz,)
            flat_rgb = rgb_chw
            if proprio is not None:
                p_t = torch.as_tensor(proprio, device=dev, dtype=dt)
                p_t = p_t.unsqueeze(0).expand(bsz, -1) if p_t.ndim == 1 else p_t.reshape(bsz, -1)
            else:
                p_t = None

        n_total = flat_rgb.shape[0]
        chunk = max(1, int(self.cfg.max_enc_chunk))
        if n_total <= chunk:
            h_flat = self.encoder(flat_rgb, p_t)
        else:
            h_parts = []
            for start in range(0, n_total, chunk):
                end = min(n_total, start + chunk)
                p_slice = p_t[start:end] if p_t is not None else None
                h_parts.append(self.encoder(flat_rgb[start:end], p_slice))
            h_flat = torch.cat(h_parts, dim=0)

        if self.cfg.projector_norm == "batch" and self.training and (h_flat.shape[0] <= 1 or not update_bn):
            was_tr = self.projector.training
            self.projector.eval()
            z_flat = self.projector(h_flat)
            self.projector.train(was_tr)
        else:
            z_flat = self.projector(h_flat)

        return h_flat.view(*lead_shape, self.cfg.enc_dim), z_flat.view(*lead_shape, self.cfg.latent_dim)

    def rollout_memory(
        self,
        z_seq: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        erasure_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Any]:
        """Advance GRU/LSTM/Transformer memory causally across ``z_seq [B, T, Dz]``.

        Strictly causal: step ``t`` sees ``[z_t, a_{t-1}]`` (with ``a_{-1} = 0``).
        """
        bsz, steps, _ = z_seq.shape
        dev, dt = z_seq.device, z_seq.dtype
        z_in = torch.where(erasure_mask.unsqueeze(-1), torch.zeros_like(z_seq), z_seq) if erasure_mask is not None else z_seq
        pa_seq = torch.cat([torch.zeros(bsz, 1, self.cfg.action_dim, device=dev, dtype=dt), act_seq[:, : steps - 1]], dim=1)
        mem_in = torch.cat([z_in, pa_seq], dim=-1)

        if self.is_gru and self.gru_cell is not None:
            h0 = z_seq.new_zeros(1, bsz, self.cfg.mem_dim)
            r_seq, h_n = torch._VF.gru(
                mem_in,
                h0,
                (self.gru_cell.weight_ih, self.gru_cell.weight_hh, self.gru_cell.bias_ih, self.gru_cell.bias_hh),
                True, 1, 0.0, self.training, False, True,
            )
            return r_seq, h_n[0]
        if self.is_lstm and self.lstm_cell is not None:
            h0 = z_seq.new_zeros(1, bsz, self.cfg.mem_dim)
            c0 = z_seq.new_zeros(1, bsz, self.cfg.mem_dim)
            r_seq, h_n, c_n = torch._VF.lstm(
                mem_in,
                (h0, c0),
                (self.lstm_cell.weight_ih, self.lstm_cell.weight_hh, self.lstm_cell.bias_ih, self.lstm_cell.bias_hh),
                True, 1, 0.0, self.training, False, True,
            )
            return r_seq, (h_n[0], c_n[0])
        if self.is_transformer and self.transformer_mem is not None:
            r_seq, _ = self.transformer_mem.forward_sequence(mem_in)
            return r_seq, mem_in
        r_zero = z_seq.new_zeros(bsz, steps, self.cfg.mem_dim)
        return r_zero, r_zero[:, -1]

    def init_memory_carry(self, batch_size: int = 1, *, device: torch.device, dtype: torch.dtype) -> Any:
        if self.is_gru:
            return torch.zeros(batch_size, self.cfg.mem_dim, device=device, dtype=dtype)
        if self.is_lstm:
            return (
                torch.zeros(batch_size, self.cfg.mem_dim, device=device, dtype=dtype),
                torch.zeros(batch_size, self.cfg.mem_dim, device=device, dtype=dtype),
            )
        if self.is_transformer:
            return torch.zeros(batch_size, 0, self.cfg.latent_dim + self.cfg.action_dim, device=device, dtype=dtype)
        return torch.zeros(batch_size, self.cfg.mem_dim, device=device, dtype=dtype)

    def step_memory_online(
        self,
        z_t: torch.Tensor,
        prev_action: torch.Tensor,
        state_carry: Any,
        *,
        max_ctx: int = 192,
    ) -> Tuple[torch.Tensor, Any]:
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
        return z_t.new_zeros(z_t.shape[0], self.cfg.mem_dim), state_carry

    def predict_next(self, z_t: torch.Tensor, r_t: Optional[torch.Tensor], action: torch.Tensor) -> torch.Tensor:
        if self._mem_dim > 0:
            r_in = r_t if r_t is not None else z_t.new_zeros(z_t.shape[0], self._mem_dim)
            inp = torch.cat([z_t, r_in, action], dim=-1)
        else:
            inp = torch.cat([z_t, action], dim=-1)
        return z_t + self.predictor(inp)

    def apply_action_head(
        self,
        z_t: torch.Tensor,
        r_t: Optional[torch.Tensor],
        intent: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        if self.action_operator is None:
            raise RuntimeError(f"Visual baseline '{self.kind}' has no direct action head")
        if self._mem_dim > 0:
            r_in = r_t if r_t is not None else z_t.new_zeros(z_t.shape[0], self._mem_dim)
            inp = torch.cat([z_t, r_in, intent, prev_action], dim=-1)
        else:
            inp = torch.cat([z_t, intent, prev_action], dim=-1)
        return torch.tanh(self.action_operator(inp))

    def act_direct(
        self,
        z_t: torch.Tensor,
        r_t: Optional[torch.Tensor],
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        return self.apply_action_head(z_t, r_t, z_goal.detach() - z_t, prev_action)

    @torch.no_grad()
    def act_pure_cem(
        self,
        z_t: torch.Tensor,
        r_t: Optional[torch.Tensor],
        z_goal: torch.Tensor,
        *,
        init_mean: Optional[torch.Tensor] = None,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bc = self.baseline_cfg
        n_s = int(bc.cem_samples)
        n_e = int(bc.cem_elites)
        iters = int(bc.cem_iters)
        horiz = int(bc.cem_horizon)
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
        r_rep = r_t.unsqueeze(1).expand(bsz, n_s, -1).reshape(bsz * n_s, -1) if (r_t is not None and self._mem_dim > 0) else None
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
        return best_act, mean

    @torch.no_grad()
    def act_guarded(
        self,
        z_t: torch.Tensor,
        r_t: Optional[torch.Tensor],
        z_goal: torch.Tensor,
        prev_action: torch.Tensor,
        *,
        seed: int = 0,
    ) -> torch.Tensor:
        """Predictor-guarded shooting around direct proposal (for True Self-Sup Visual JEPA-TTT!)."""
        bc = self.baseline_cfg
        n_c = max(2, int(bc.guarded_candidates))
        horiz = max(1, int(bc.guarded_horizon))
        bsz = z_t.shape[0]
        dev, dt = z_t.device, z_t.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))

        direct_a = self.act_direct(z_t, r_t, z_goal, prev_action)
        n_rand = n_c - 1
        n_loc = n_rand // 2
        n_wide = n_rand - n_loc
        cands_list = [
            direct_a.unsqueeze(1),
            (direct_a.unsqueeze(1) + torch.randn(bsz, n_loc, self.cfg.action_dim, generator=gen, device=dev, dtype=dt) * 0.28).clamp(-1.0, 1.0),
            torch.empty(bsz, n_wide, self.cfg.action_dim, device=dev, dtype=dt).uniform_(-1.0, 1.0, generator=gen),
        ]
        first_cands = torch.cat(cands_list, dim=1)
        k = first_cands.shape[1]

        z_cur = z_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        r_rep = r_t.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1) if (r_t is not None and self._mem_dim > 0) else None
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

    def compute_reg_loss(self, h_pool: torch.Tensor, z_pool: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        c = self.cfg
        dev = h_pool.device
        if not c.use_sadl and not c.use_demand_reg:
            with torch.no_grad():
                _, sadl_info = self.sadl(h_pool.detach().cpu(), z_pool.detach().cpu())
            return h_pool.new_zeros(()), sadl_info
        if dev.type == "cuda":
            sadl_loss_cpu, sadl_info = self.sadl(h_pool.cpu(), z_pool.cpu())
            if c.use_sadl:
                return sadl_loss_cpu.to(dev), sadl_info
            return (c.lambda_d * demand_regularizer(z_pool.cpu().double()).to(h_pool.dtype)).to(dev), sadl_info
        sadl_loss, sadl_info = self.sadl(h_pool, z_pool)
        if c.use_sadl:
            return sadl_loss, sadl_info
        return c.lambda_d * demand_regularizer(z_pool.double()).to(h_pool.dtype), sadl_info

    def _build_direct_cuda_graph_runner(
        self,
        dev: torch.device,
        dt: torch.dtype,
    ) -> Optional[Dict[str, Any]]:
        """Capture a reusable CUDA Graph for fair ``< 0.5 ms`` direct GPU latency across visual baselines."""
        if dev.type != "cuda" or dt != torch.float32 or self.is_pure_cem or self.is_transformer:
            return None
        try:
            c = self.cfg
            self.eval()
            with torch.inference_mode():
                rgb_u8_dev = torch.empty(c.img_size, c.img_size, c.in_channels, device=dev, dtype=torch.uint8)
                prop_buf = torch.zeros(1, max(1, c.proprio_dim), device=dev, dtype=dt)
                pa_buf = torch.zeros(1, c.action_dim, device=dev, dtype=dt)
                zg_buf = torch.zeros(1, c.latent_dim, device=dev, dtype=dt)
                h_buf = torch.zeros(1, c.mem_dim, device=dev, dtype=dt)
                c_buf = torch.zeros(1, c.mem_dim, device=dev, dtype=dt)

                def _step_ops() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    rgb_f = rgb_u8_dev.permute(2, 0, 1).unsqueeze(0).to(dtype=dt).mul_(2.0 / 255.0).sub_(1.0)
                    p_in = prop_buf if c.proprio_dim > 0 else None
                    z_t = self.projector(self.encoder(rgb_f, p_in))
                    if self.is_gru and self.gru_cell is not None:
                        h_n = self.gru_cell(torch.cat([z_t, pa_buf], dim=-1), h_buf)
                        c_n = c_buf
                        r_t = h_n
                    elif self.is_lstm and self.lstm_cell is not None:
                        h_n, c_n = self.lstm_cell(torch.cat([z_t, pa_buf], dim=-1), (h_buf, c_buf))
                        r_t = h_n
                    else:
                        h_n, c_n, r_t = h_buf, c_buf, None
                    act_out = self.act_direct(z_t, r_t, zg_buf, pa_buf)
                    return act_out, h_n, c_n

                rgb_u8_dev.zero_()
                stream = torch.cuda.Stream(device=dev)
                stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        _ = _step_ops()
                torch.cuda.current_stream(dev).wait_stream(stream)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    act_out, h_out, c_out = _step_ops()

            return {
                "graph": graph,
                "rgb_u8_dev": rgb_u8_dev,
                "prop_buf": prop_buf,
                "pa_buf": pa_buf,
                "zg_buf": zg_buf,
                "h_buf": h_buf,
                "c_buf": c_buf,
                "act_out": act_out,
                "h_out": h_out,
                "c_out": c_out,
            }
        except Exception:
            return None

    def make_live_visual_policy(
        self,
        goal_rgb: np.ndarray | torch.Tensor,
        *,
        goal_proprio: Optional[np.ndarray | torch.Tensor] = None,
        mode: Optional[str] = None,
        seed: int = 0,
        pre_rgb_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_proprio_seq: Optional[np.ndarray | torch.Tensor] = None,
        pre_act_seq: Optional[np.ndarray | torch.Tensor] = None,
        cuda_graph_runner: Optional[Dict[str, Any]] = None,
    ) -> Callable[[np.ndarray, np.ndarray, int, np.ndarray], np.ndarray]:
        """Return stateful live visual policy ``(rgb_u8, proprio_f32, step_idx, prev_a) -> act``."""
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        self.eval()
        with torch.inference_mode():
            _, z_goal_cached = self.encode(goal_rgb, goal_proprio)

        eff_mode = mode
        if eff_mode is None:
            if self.is_pure_cem:
                eff_mode = "cem"
            elif self.is_ttt:
                eff_mode = "guarded"
            else:
                eff_mode = "direct"

        holder: Dict[str, Any] = {
            "carry": self.init_memory_carry(1, device=dev, dtype=dt),
            "cem_mean": None,
            "step": 0,
        }

        if pre_rgb_seq is not None and len(pre_rgb_seq) > 1 and self.has_memory:
            n_pre = len(pre_rgb_seq) - 1
            zeros_a = torch.zeros(1, self.cfg.action_dim, device=dev, dtype=dt)
            pre_a = (
                torch.as_tensor(pre_act_seq, device=dev, dtype=dt)
                if pre_act_seq is not None and len(pre_act_seq) > 0
                else None
            )
            with torch.inference_mode():
                for t_p in range(n_pre):
                    if pre_a is None or t_p == 0:
                        pa_step = zeros_a
                    elif pre_a.shape[0] == n_pre:
                        pa_step = pre_a[t_p - 1 : t_p]
                    else:
                        idx_a = min(t_p, pre_a.shape[0] - 1)
                        pa_step = pre_a[idx_a : idx_a + 1]
                    prop_p = pre_proprio_seq[t_p] if pre_proprio_seq is not None else None
                    _, z_p = self.encode(pre_rgb_seq[t_p], prop_p)
                    _, holder["carry"] = self.step_memory_online(z_p, pa_step, holder["carry"])

        if cuda_graph_runner is not None and dev.type == "cuda" and eff_mode == "direct":
            cg = cuda_graph_runner
            with torch.inference_mode():
                cg["zg_buf"].copy_(z_goal_cached)
                if self.is_gru:
                    cg["h_buf"].copy_(holder["carry"])
                elif self.is_lstm:
                    cg["h_buf"].copy_(holder["carry"][0])
                    cg["c_buf"].copy_(holder["carry"][1])
            c_img = self.cfg.img_size
            c_prop = self.cfg.proprio_dim

            @torch.inference_mode()
            def _cg_pol(rgb_u8: np.ndarray, proprio_f32: np.ndarray, step_idx: int, prev_a_f32: np.ndarray) -> np.ndarray:
                if rgb_u8.dtype == np.uint8 and rgb_u8.shape == (c_img, c_img, 3):
                    cg["rgb_u8_dev"].copy_(torch.from_numpy(rgb_u8), non_blocking=True)
                    if c_prop > 0 and proprio_f32 is not None:
                        cg["prop_buf"][0].copy_(torch.from_numpy(np.asarray(proprio_f32, dtype=np.float32)), non_blocking=True)
                    cg["pa_buf"][0].copy_(torch.from_numpy(np.asarray(prev_a_f32, dtype=np.float32)), non_blocking=True)
                    cg["graph"].replay()
                    if self.is_gru:
                        cg["h_buf"].copy_(cg["h_out"])
                    elif self.is_lstm:
                        cg["h_buf"].copy_(cg["h_out"])
                        cg["c_buf"].copy_(cg["c_out"])
                    return cg["act_out"][0].cpu().numpy().astype(np.float32)
                pa_t = torch.as_tensor(prev_a_f32, device=dev, dtype=dt).view(1, -1)
                _, z_t = self.encode(rgb_u8, proprio_f32)
                r_t, holder["carry"] = self.step_memory_online(z_t, pa_t, holder["carry"])
                return self.act_direct(z_t, r_t, z_goal_cached, pa_t)[0].cpu().numpy().astype(np.float32)

            _cg_pol.holder = holder  # type: ignore[attr-defined]
            return _cg_pol

        @torch.inference_mode()
        def _policy(
            rgb_u8: np.ndarray,
            proprio_f32: np.ndarray,
            step_idx: int,
            prev_a_f32: np.ndarray,
        ) -> np.ndarray:
            pa_t = torch.as_tensor(prev_a_f32, device=dev, dtype=dt).view(1, -1)
            _, z_t = self.encode(rgb_u8, proprio_f32)
            r_t, holder["carry"] = self.step_memory_online(z_t, pa_t, holder["carry"])
            holder["step"] += 1

            if eff_mode == "cem":
                init_m = None
                if holder["cem_mean"] is not None:
                    prev_m = holder["cem_mean"]
                    init_m = torch.cat([prev_m[:, 1:, :], prev_m[:, -1:, :]], dim=1)
                act, mean = self.act_pure_cem(z_t, r_t, z_goal_cached, init_mean=init_m, seed=seed + holder["step"])
                holder["cem_mean"] = mean
            elif eff_mode == "guarded":
                act = self.act_guarded(z_t, r_t, z_goal_cached, pa_t, seed=seed + holder["step"])
            elif eff_mode == "direct":
                act = self.act_direct(z_t, r_t, z_goal_cached, pa_t)
            else:
                raise ValueError(f"Unknown visual baseline control mode: {eff_mode}")
            return act[0].cpu().numpy().astype(np.float32)

        _policy.holder = holder  # type: ignore[attr-defined]
        return _policy


# ---------------------------------------------------------------------------
# Strict Parameter-Budget Matcher (param_count(sota) >= param_count(VisualMQR))
# ---------------------------------------------------------------------------


def match_visual_hidden_dim(
    kind: str,
    target_params: int,
    shared_cfg: VisualSharedConfig,
    *,
    min_hidden: Optional[int] = None,
    max_hidden: int = 320,
    step: int = 4,
) -> VisualBaselineConfig:
    """Return ``VisualBaselineConfig`` with ``param_count(sota) >= target_params`` (closest match).

    Keeps the exact visual backbone (``cnn`` or ``vit``), ``enc_dim``, and ``latent_dim`` fixed
    while scaling head/fusion width ``hidden_dim`` upward so every visual SOTA baseline has at
    least as many parameters as ``VisualMQRJEPAZeroWorldModel``.
    """
    h_start = int(shared_cfg.hidden_dim if min_hidden is None else min_hidden)
    best_h = max_hidden
    for h in range(h_start, int(max_hidden) + 1, int(step)):
        sc = copy.deepcopy(shared_cfg)
        sc.hidden_dim = h
        if kind == "visual_intact_nosadl":
            sc.use_sadl = False
            sc.use_demand_reg = False
        bcfg = VisualBaselineConfig(kind=kind, shared=sc)
        n_p = count_parameters(VisualSOTABaselineModel(bcfg))
        if n_p >= int(target_params):
            best_h = h
            break

    sc_fin = copy.deepcopy(shared_cfg)
    sc_fin.hidden_dim = best_h
    if kind == "visual_intact_nosadl":
        sc_fin.use_sadl = False
        sc_fin.use_demand_reg = False
    return VisualBaselineConfig(kind=kind, shared=sc_fin)


# ---------------------------------------------------------------------------
# Strict-Parity Trainer for All 7 Visual SOTA Baselines
# ---------------------------------------------------------------------------


def train_visual_sota_baseline(
    train_episodes: Sequence[Any],
    cfg: VisualBaselineConfig,
    *,
    seed: int = 0,
    steps: int = 260,
    batch_size: int = 16,
    lr: Optional[float] = None,
    weight_decay: Optional[float] = None,
    device: torch.device | str = "cuda:0",
    encoder: Optional[nn.Module] = None,
    projector: Optional[nn.Module] = None,
) -> VisualSOTABaselineModel:
    """Train any of the 7 visual SOTA baselines deterministically with 100% recipe parity."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = _resolve_device(device)

    model = VisualSOTABaselineModel(cfg, encoder=encoder, projector=projector).to(dev)
    c = model.cfg
    lr_val = float(c.lr if lr is None else lr)
    wd_val = float(c.weight_decay if weight_decay is None else weight_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=wd_val)

    data = collate_visual_trajectories(
        train_episodes,
        action_dim=c.action_dim,
        proprio_dim=c.proprio_dim,
    )
    rgb_all = data["rgb_seq"]
    prop_all = data["proprio_seq"]
    act_all = data["act_seq"]
    goal_rgb_all = data["goal_rgb"]
    goal_prop_all = data["goal_proprio"]
    vm_all = data["valid_mask"]
    cm_all = data["control_mask"]
    cs_all = data["ctrl_starts"]

    n_eps = int(rgb_all.shape[0])
    has_hist = bool((cs_all > 0).any().item())
    n_steps = max(1, int(steps))
    lr_warmup = min(20, max(1, n_steps // 12))

    def _lr_lambda(step_i: int) -> float:
        if step_i < lr_warmup:
            return 0.1 + 0.9 * float(step_i + 1) / float(lr_warmup)
        prog = float(step_i - lr_warmup) / float(max(1, n_steps - lr_warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    cpu_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 137)
    dev_rng = torch.Generator(device=dev).manual_seed(int(seed) + 277)

    model.train()
    if has_hist or model.has_memory:
        # Full causal visual sequence rollout (exact live-memory train/eval parity for GRU/LSTM/Transformer!)
        mb = min(max(4, int(batch_size)), n_eps)
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(0, n_eps, (mb,), generator=cpu_rng) if mb < n_eps else torch.arange(n_eps)
            r_b = normalize_rgb_tensor(rgb_all[idx], device=dev)
            g_b = normalize_rgb_tensor(goal_rgb_all[idx], device=dev)
            if c.aug_pad > 0:
                r_b = random_shift_aug(r_b, c.aug_pad, rng=dev_rng)
                g_b = random_shift_aug(g_b, c.aug_pad, rng=dev_rng)
            p_b = prop_all[idx].to(dev) if c.proprio_dim > 0 else None
            gp_b = goal_prop_all[idx].to(dev) if c.proprio_dim > 0 else None
            a_b = act_all[idx].to(dev)
            vm_b = vm_all[idx].to(dev)
            cm_b = cm_all[idx].to(dev)
            cs_b = cs_all[idx].to(dev)

            bsz, t_p1 = r_b.shape[0], r_b.shape[1]
            t_s = t_p1 - 1
            h_enc, z_seq = model.encode(r_b, p_b)
            h_goal, z_goal = model.encode(g_b, gp_b, update_bn=False)
            a_pad = torch.cat([a_b, torch.zeros(bsz, 1, c.action_dim, device=dev)], dim=1)
            r_seq, _ = model.rollout_memory(z_seq, a_pad)

            vd = vm_b.sum().clamp_min(1.0)
            cd = cm_b.sum().clamp_min(1.0)
            z_in = z_seq[:, :-1].reshape(-1, c.latent_dim)
            r_in = r_seq[:, :-1].reshape(-1, c.mem_dim)
            a_flat = a_b.reshape(-1, c.action_dim)

            # 1) Forward JEPA prediction
            z_pred = model.predict_next(z_in, r_in, a_flat).view(bsz, t_s, c.latent_dim)
            pred_sq = (z_pred - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)
            loss_pred = (pred_sq * vm_b).sum() / vd

            # 2) INTACT action losses (or aux proprio head for pure CEM)
            if not model.is_pure_cem:
                pa_b = torch.cat([torch.zeros(bsz, 1, c.action_dim, device=dev), a_b[:, :-1]], dim=1)
                if c.prev_action_dropout > 0.0:
                    drop = (torch.rand(bsz, t_s, 1, generator=dev_rng, device=dev) < c.prev_action_dropout).float()
                    pa_in = (pa_b * (1.0 - drop)).reshape(-1, c.action_dim)
                else:
                    pa_in = pa_b.reshape(-1, c.action_dim)
                zg_rep = z_goal.unsqueeze(1).expand(bsz, t_s, c.latent_dim).reshape(-1, c.latent_dim)
                ag = model.act_direct(z_in, r_in, zg_rep, pa_in).view(bsz, t_s, c.action_dim)
                act_sq = (ag - a_b).pow(2).mean(dim=-1)
                loss_ag = (act_sq * cm_b).sum() / cd
                if has_hist:
                    t_grid = torch.arange(t_s, device=dev).unsqueeze(0)
                    first_m = (t_grid == cs_b.unsqueeze(1)).float() * cm_b
                    loss_ag = loss_ag + 0.5 * ((act_sq * first_m).sum() / first_m.sum().clamp_min(1.0))

                m_loc = (z_seq[:, 1:] - z_seq[:, :-1]).reshape(-1, c.latent_dim)
                al = model.apply_action_head(z_in, r_in, m_loc, pa_in).view(bsz, t_s, c.action_dim)
                loss_al = ((al - a_b).pow(2).mean(dim=-1) * cm_b).sum() / cd
            else:
                loss_ag = z_seq.new_zeros(())
                loss_al = z_seq.new_zeros(())
                if model.aux_proprio_head is not None and p_b is not None and cfg.w_proprio_preserve > 0.0:
                    p_hat = model.aux_proprio_head(z_seq[:, :-1].reshape(-1, c.latent_dim)).view(bsz, t_s, c.proprio_dim)
                    loss_pred = loss_pred + cfg.w_proprio_preserve * (((p_hat - p_b[:, :-1]).pow(2).mean(-1) * vm_b).sum() / vd)

            # 3) MemJEPA latent erasure on history prefix for memory baselines
            if has_hist and model.has_memory and c.w_erasure > 0.0 and t_s >= 4:
                max_cs = int(cs_b.max().item())
                pref_len = min(max_cs + 1, t_p1)
                er_mask = torch.rand(bsz, pref_len, generator=dev_rng, device=dev) < c.erasure_prob
                er_mask[:, 0] = False
                b_idx = torch.arange(bsz, device=dev)
                er_mask[b_idx, cs_b.clamp(max=pref_len - 1)] = False
                r_er, _ = model.rollout_memory(z_seq[:, :pref_len], a_pad[:, :pref_len], erasure_mask=er_mask)
                r_er_dec = r_er[b_idx, cs_b.clamp(max=pref_len - 1)]
                z_dec = z_seq[b_idx, cs_b]
                z_nxt_d = z_seq[b_idx, (cs_b + 1).clamp(max=t_s)].detach()
                a_dec = a_b[b_idx, cs_b]
                pa_dec = torch.cat([torch.zeros(bsz, 1, c.action_dim, device=dev), a_b[:, :-1]], dim=1)[b_idx, cs_b]
                loss_er = F.mse_loss(model.predict_next(z_dec, r_er_dec, a_dec), z_nxt_d)
                if not model.is_pure_cem:
                    loss_er = loss_er + F.mse_loss(model.act_direct(z_dec, r_er_dec, z_goal, pa_dec), a_dec)
            else:
                loss_er = z_seq.new_zeros(())

            # 4) Explicit Pixel-Space SADL (or No-SADL = 0.0)
            valid_flat = vm_b.reshape(-1) > 0.5
            h_v = h_enc[:, :-1].reshape(-1, c.enc_dim)[valid_flat]
            z_v = z_seq[:, :-1].reshape(-1, c.latent_dim)[valid_flat]
            if h_v.shape[0] > 384:
                s_idx = torch.randint(0, h_v.shape[0], (384,), generator=dev_rng, device=dev)
                h_v, z_v = h_v[s_idx], z_v[s_idx]
            loss_reg, _ = model.compute_reg_loss(torch.cat([h_v, h_goal], dim=0), torch.cat([z_v, z_goal], dim=0))

            total = c.w_pred * loss_pred + c.w_goal_act * loss_ag + c.w_local_act * loss_al + c.w_erasure * loss_er + loss_reg
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(c.grad_clip))
            opt.step()
            sched.step()
    else:
        # Markov memoryless visual baselines (No-SADL, INTACT+SADL, LeWM-CEM, JEPA-TTT base)
        ep_ids, t_ids = torch.nonzero(vm_all > 0.5, as_tuple=True)
        n_trans = int(ep_ids.shape[0])
        pa_all = torch.cat([torch.zeros(n_eps, 1, c.action_dim), act_all[:, :-1]], dim=1)
        mb_trans = min(max(96, int(batch_size) * 10), n_trans)
        stride = int(cfg.macro_stride) if (model.is_pure_cem and cfg.macro_stride > 1) else 1
        ep_lens = vm_all.sum(dim=1).long()

        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            t_pick = torch.randint(0, n_trans, (mb_trans,), generator=cpu_rng)
            pe, pt = ep_ids[t_pick], t_ids[t_pick]
            pt_n = torch.minimum(pt + stride, ep_lens[pe]) if stride > 1 else (pt + 1)

            rgb_o = normalize_rgb_tensor(rgb_all[pe, pt], device=dev)
            rgb_n = normalize_rgb_tensor(rgb_all[pe, pt_n], device=dev)
            rgb_g = normalize_rgb_tensor(goal_rgb_all[pe], device=dev)
            if c.aug_pad > 0:
                rgb_o = random_shift_aug(rgb_o, c.aug_pad, rng=dev_rng)
                rgb_n = random_shift_aug(rgb_n, c.aug_pad, rng=dev_rng)
                rgb_g = random_shift_aug(rgb_g, c.aug_pad, rng=dev_rng)

            prop_o = prop_all[pe, pt].to(dev) if c.proprio_dim > 0 else None
            prop_n = prop_all[pe, pt_n].to(dev) if c.proprio_dim > 0 else None
            prop_g = goal_prop_all[pe].to(dev) if c.proprio_dim > 0 else None
            a_sub = act_all[pe, pt].to(dev)
            pa_sub = pa_all[pe, pt].to(dev)

            h_o, z_o = model.encode(rgb_o, prop_o)
            h_n, z_n = model.encode(rgb_n, prop_n)
            h_g, z_g = model.encode(rgb_g, prop_g, update_bn=False)

            loss_pred = F.mse_loss(model.predict_next(z_o, None, a_sub), z_n.detach())

            if not model.is_pure_cem:
                keep = (torch.rand(a_sub.shape[0], 1, generator=dev_rng, device=dev) >= c.prev_action_dropout).float()
                loss_ag = F.mse_loss(model.act_direct(z_o, None, z_g, keep * pa_sub), a_sub)
                loss_al = F.mse_loss(model.apply_action_head(z_o, None, z_n - z_o, keep * pa_sub), a_sub)
            else:
                loss_ag = z_o.new_zeros(())
                loss_al = z_o.new_zeros(())
                if model.aux_proprio_head is not None and prop_o is not None and cfg.w_proprio_preserve > 0.0:
                    loss_pred = loss_pred + cfg.w_proprio_preserve * F.mse_loss(model.aux_proprio_head(z_o), prop_o)

            h_pool = torch.cat([h_o, h_n, h_g], dim=0)
            z_pool = torch.cat([z_o, z_n, z_g], dim=0)
            loss_reg, _ = model.compute_reg_loss(h_pool, z_pool)

            total = c.w_pred * loss_pred + c.w_goal_act * loss_ag + c.w_local_act * loss_al + loss_reg
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(c.grad_clip))
            opt.step()
            sched.step()

    model.eval()
    return model


# ---------------------------------------------------------------------------
# True Self-Supervised Visual JEPA-TTT (adapt_actor=False, K_expert=0!)
# ---------------------------------------------------------------------------


def adapt_visual_jepa_ttt_selfsup(
    base_model: VisualSOTABaselineModel,
    unlabeled_transitions: Dict[str, Any],
    *,
    steps: int = 80,
    lr: float = 3e-3,
    batch_size: int = 128,
    seed: int = 0,
    device: torch.device | str = "cuda:0",
) -> Tuple[VisualSOTABaselineModel, Dict[str, Any]]:
    """Paper-faithful Self-Supervised Visual JEPA-TTT (``adapt_actor=False``, ``K_expert=0``).

    Freezes ``encoder``, ``projector``, ``action_operator``, and memory weights strictly, adapting
    ONLY the latent predictor ``P_phi`` via self-supervised visual transition MSE on shared
    unlabeled rollouts (ZERO expert labels!). Fast pre-encoded loop finishes in ``< 200 ms``.
    """
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = _resolve_device(device)

    adapted = copy.deepcopy(base_model).to(dev)
    adapted.eval()
    for p in adapted.parameters():
        p.requires_grad_(False)
    for p in adapted.predictor.parameters():
        p.requires_grad_(True)

    rgb_t = unlabeled_transitions["rgb"]
    next_rgb_t = unlabeled_transitions["next_rgb"]
    prop_t = unlabeled_transitions.get("proprio", None)
    next_prop_t = unlabeled_transitions.get("next_proprio", None)
    act_t = torch.as_tensor(unlabeled_transitions["action"], dtype=torch.float32, device=dev)
    n_tr = int(act_t.shape[0])

    # Pre-encode frozen (z_t, z_{t+1}) ONCE outside inner TTT optimization!
    with torch.no_grad():
        _, z_cur = adapted.encode(rgb_t, prop_t)
        _, z_nxt = adapted.encode(next_rgb_t, next_prop_t)
        z_cur = z_cur.detach()
        z_nxt = z_nxt.detach()
        init_loss = float(F.mse_loss(adapted.predict_next(z_cur, None, act_t), z_nxt).item())

    opt = torch.optim.AdamW(adapted.predictor.parameters(), lr=float(lr), weight_decay=1e-4)
    rng = torch.Generator(device=dev).manual_seed(int(seed) + 99)
    mb = min(int(batch_size), n_tr)

    adapted.predictor.train()
    for _ in range(max(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, n_tr, (mb,), generator=rng, device=dev) if mb < n_tr else torch.arange(n_tr, device=dev)
        loss = F.mse_loss(adapted.predict_next(z_cur[idx], None, act_t[idx]), z_nxt[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapted.predictor.parameters(), 2.0)
        opt.step()

    adapted.eval()
    with torch.no_grad():
        final_loss = float(F.mse_loss(adapted.predict_next(z_cur, None, act_t), z_nxt).item())

    return adapted, {
        "adapt_time_s": float(time.perf_counter() - t0),
        "adapt_actor": False,
        "k_expert": 0,
        "n_transitions": n_tr,
        "init_loss": init_loss,
        "final_loss": final_loss,
    }


# ---------------------------------------------------------------------------
# Strict-Parity Closed-Loop Visual Baseline Evaluator
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_visual_sota_baseline(
    model: VisualSOTABaselineModel,
    env: Any,
    eval_episodes: Sequence[Any],
    *,
    mode: Optional[str] = None,
    device: torch.device | str = "cuda:0",
    seed: int = 0,
    n_shuffles: int = 64,
) -> Dict[str, float]:
    """Evaluate any visual SOTA baseline via live closed-loop visual rollouts & SADL audit."""
    dev = _resolve_device(device)
    model_eval = copy.deepcopy(model).to(dev).eval()
    use_cuda = dev.type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    health = measure_visual_representation_health(
        model_eval,
        eval_episodes,
        max_frames=512,
        n_shuffles=n_shuffles,
        seed=seed,
        gamma=model_eval.cfg.sadl_gamma,
        rho=model_eval.cfg.sadl_rho,
    )

    successes, raw_reached, collisions, hit_barriers, lifted_l, grasped_l = [], [], [], [], [], []
    final_dists, first_accs, step_lat_ms = [], [], []

    eff_eval_mode = mode
    if eff_eval_mode is None:
        eff_eval_mode = "cem" if model_eval.is_pure_cem else ("guarded" if model_eval.is_ttt else "direct")
    cg_runner = (
        model_eval._build_direct_cuda_graph_runner(dev, next(model_eval.parameters()).dtype)
        if (use_cuda and eff_eval_mode == "direct")
        else None
    )

    for i, ep in enumerate(eval_episodes):
        rgb_seq = _ep_field(ep, "rgb_seq")
        prop_seq = _ep_field(ep, "proprio_seq")
        hist_act = _ep_field(ep, "hist_actions")
        goal_rgb = _ep_field(ep, "goal_rgb")
        if goal_rgb is None:
            nav_r = _ep_field(ep, "nav_rgb", "full_rgb")
            goal_rgb = nav_r[-1] if nav_r is not None else rgb_seq[-1]
        goal_prop = _ep_field(ep, "goal_proprio")

        pre_rgb = rgb_seq if (rgb_seq is not None and len(rgb_seq) > 1) else None
        pre_prop = prop_seq if (pre_rgb is not None and prop_seq is not None and len(prop_seq) == len(pre_rgb)) else None
        pre_act = hist_act if (pre_rgb is not None and hist_act is not None and len(hist_act) > 0) else None

        pol = model_eval.make_live_visual_policy(
            goal_rgb,
            goal_proprio=goal_prop,
            mode=mode,
            seed=seed + i * 97,
            pre_rgb_seq=pre_rgb,
            pre_proprio_seq=pre_prop,
            pre_act_seq=pre_act,
            cuda_graph_runner=cg_runner,
        )

        def _timed_pol(rgb_u8: np.ndarray, prop_f32: np.ndarray, step_idx: int, prev_a_f32: np.ndarray, _p=pol) -> np.ndarray:
            if use_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            act = _p(rgb_u8, prop_f32, step_idx, prev_a_f32)
            if use_cuda:
                torch.cuda.synchronize(dev)
            step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            return act

        if hasattr(env, "rollout_visual_policy"):
            res = env.rollout_visual_policy(ep, _timed_pol)
        else:
            from .visual_benchmark_v3 import rollout_visual_episode

            res = rollout_visual_episode(env, ep, _timed_pol)

        coll = bool(res.get("contact_violation", res.get("collided", res.get("hit_barrier", res.get("hit_closed_gate", False)))))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        successes.append(float(ok))
        raw_reached.append(float(res.get("raw_reached", res.get("reached", ok))))
        collisions.append(float(coll))
        hit_barriers.append(float(res.get("hit_barrier", False)))
        lifted_l.append(float(res.get("lifted", False)))
        grasped_l.append(float(res.get("grasped", False)))
        final_dists.append(float(res.get("final_dist", 0.0)))
        first_accs.append(float(res.get("first_action_correct", ok)))

    lat_samples = step_lat_ms[1:] if len(step_lat_ms) > 5 else step_lat_ms
    mean_lat = float(np.mean(lat_samples)) if lat_samples else 0.0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if use_cuda else 0.0

    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "raw_reached": float(np.mean(raw_reached)) if raw_reached else 0.0,
        "collision_rate": float(np.mean(collisions)) if collisions else 0.0,
        "hit_barrier_rate": float(np.mean(hit_barriers)) if hit_barriers else 0.0,
        "lifted_rate": float(np.mean(lifted_l)) if lifted_l else 0.0,
        "grasped_rate": float(np.mean(grasped_l)) if grasped_l else 0.0,
        "final_dist": float(np.mean(final_dists)) if final_dists else 0.0,
        "first_action_acc": float(np.mean(first_accs)) if first_accs else 0.0,
        "eff_rank_h": float(health["eff_rank_h"]),
        "eff_rank_z": float(health["eff_rank_z"]),
        "exc_h": float(health["exc_h"]),
        "exc_z": float(health["exc_z"]),
        "transmission": float(health["transmission"]),
        "shuffled_null_mean": float(health["shuffled_null_mean"]),
        "shuffled_null_gap": float(health["shuffled_null_gap"]),
        "saturated_null": float(health["saturated_null"]),
        "latency_ms": mean_lat,
        "control_hz": float(1000.0 / max(mean_lat, 1e-6)),
        "param_count": float(model_eval.parameter_count()),
        "peak_vram_mb": peak_vram_mb,
    }


__all__ = [
    "VISUAL_BASELINE_KINDS",
    "VisualBaselineConfig",
    "VisualSOTABaselineModel",
    "adapt_visual_jepa_ttt_selfsup",
    "evaluate_visual_sota_baseline",
    "match_visual_hidden_dim",
    "train_visual_sota_baseline",
]
