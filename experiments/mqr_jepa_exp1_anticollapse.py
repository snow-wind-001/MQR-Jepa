#!/usr/bin/env python3
"""Experiment 1 (Phase 4): Causal Anti-Collapse & Representation Health Ablation.

The ten arms share the initial backbone, dataset and Phase-1 schedule.
All arms reserve the same final Phase-2 window for validation. E, F and G4
share the protected update recipe. The remaining arms adapt without OGD.

  - ``A_pure_jepa``:              Pure JEPA (no SADL, no memory ring)
  - ``B_jepa_official_sadl``:     JEPA + Official SADL (detached-Z + D(0)-calibrated SIGReg)
  - ``C_jepa_mqr``:               JEPA + MQR (1 orthogonal ring, no SADL)
  - ``D_jepa_sadl_mqr``:          JEPA + Official SADL + MQR (1 orthogonal ring)
  - ``E_plus_online_ogd``:        D + Online OGD + Nullspace Halfspaces + Trust-Region Rollback
  - ``F_plus_dynamic_grow_ring``: D + Online OGD + Dynamic Grow-Ring (B_{N+1}=0 + utility gate)
  - ``G1_matched_gru_sadl``:      Matched-param GRU + Official SADL (exact same backbone/predictor/actor)
  - ``G2_matched_lstm_sadl``:     Matched-param LSTM + Official SADL (exact same backbone/predictor/actor)
  - ``G3_matched_non_ortho_sadl``:Matched-param Non-Orthogonal Recurrent + Official SADL
  - ``G4_fixed_multiring_sadl``:  Fixed Final-Capacity Multi-Ring (N=2) + Official SADL

Benchmark suites (MuJoCo 3.3.7 contact and delayed-query memory):
  1. ``pushcube_partial_contact``: Partial-State Hidden Contact (12d; hides cube yaw/angvel/mass/friction;
     Phase 1 nominal -> Phase 2 heavy_rubber continual shift).
  2. ``pushcube_state_multievent``: Multi-Event State PushCube (16d partial_state + memory_v4;
     Both phases use two indexed keys. Phase 2 introduces heavy_rubber).
  3. ``pushcube_rgb_multievent``: Multi-Event RGB+Proprio PushCube (64x64x3 MuJoCo EGL RGB
     + 4d proprio, two indexed keys, nominal -> heavy_rubber).

Reports exact ``per_seed`` values for ALL 6 required metrics plus exact 2^N seed-clustered
paired sign-flip permutation p-values and step-down Holm-Bonferroni corrections:
  1. ``eff_rank(H, Z)`` (+ SADL excitation & shuffled-null transmission excess)
  2. ``eff_rank(h_ring, m_t)``
  3. ``linear_history_decodability`` (50/50 CV ridge linear probe on frozen memory state)
  4. ``collapse_seed_fraction`` (pre-registered objective rank/transmission collapse indicator)
  5. ``continual_representation_drift`` (held-out Phase-1 Z/H/m drift & signed old success drop)
  6. ``collision_free_closed_loop_success`` (live MuJoCo 3.3.7 closed-loop rollouts)

Usage:
  Smoke test (1 seed, all 10 arms x all 3 suites):
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 MUJOCO_GL=egl LP_NUM_THREADS=8 OMP_NUM_THREADS=1 \\
      python3 experiments/mqr_jepa_exp1_anticollapse.py --smoke --rgb-gpu 0

  Full 16-seed state + 12-seed RGB run (with atomic checkpoint resume):
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 MUJOCO_GL=egl LP_NUM_THREADS=8 OMP_NUM_THREADS=1 \\
      python3 experiments/mqr_jepa_exp1_anticollapse.py --n-seeds 16 --n-rgb-seeds 12 --workers 12 --rgb-gpu 0 --resume
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Enforce headless EGL & single-thread BLAS defaults before MuJoCo / PyTorch imports
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("LP_NUM_THREADS", "8")

import numpy as np
import torch
import torch.nn as nn

from experiments.mqr_jepa_v4_eval import (
    exact_seed_clustered_stats,
    holm_bonferroni_adjust,
)
from mqr.jepa.contact_benchmark_v4 import (
    ContactEpisodeV4,
    PushCubeV4Config,
    PushCubeV4Env,
    audit_v4_dataset_integrity,
    eval_key_indexed_latch_baseline,
    generate_pushcube_v4_dataset,
    verify_v4_antishortcut_gate,
)
from mqr.jepa.grow_admission import (
    AdmissionUtilityWeights,
    compute_candidate_utility,
)
from mqr.jepa.grow_online import (
    OnlineJEPAWindowLearner,
    OnlineLearnerConfig,
    OnlineWindowBatch,
)
from mqr.jepa.grow_world_model import (
    GrowOnlineState,
    MQRJEPAGrowConfig,
    MQRJEPAGrowWorldModel,
    OfficialSADLLoss,
    BALANCED_BASE_KWARGS,
    _ridge_cv_decodability,
    actor_training_inputs,
    control_feature_balance,
    evaluate_grow_world_model,
)
from mqr.jepa.official_baselines import (
    MatchedGRUMemory,
    MatchedLSTMMemory,
    ParityMemoryBase,
)
from mqr.jepa.sadl import effective_rank, shuffled_transmission_null
from mqr.jepa.visual_zero import collate_visual_trajectories
from mqr.jepa.zero_fusion import collate_full_trajectories


# ---------------------------------------------------------------------------
# Constants: Arms, Suites, Seeds, and Pre-Registered Collapse Criteria
# ---------------------------------------------------------------------------

EXP1_ARMS: Tuple[str, ...] = (
    "A_pure_jepa",
    "B_jepa_official_sadl",
    "C_jepa_mqr",
    "D_jepa_sadl_mqr",
    "E_plus_online_ogd",
    "F_plus_dynamic_grow_ring",
    "G1_matched_gru_sadl",
    "G2_matched_lstm_sadl",
    "G3_matched_non_ortho_sadl",
    "G4_fixed_multiring_sadl",
)

EXP1_ARM_LABELS: Dict[str, str] = {
    "A_pure_jepa": "A: Pure JEPA",
    "B_jepa_official_sadl": "B: JEPA+Official SADL",
    "C_jepa_mqr": "C: JEPA+MQR",
    "D_jepa_sadl_mqr": "D: JEPA+SADL+MQR",
    "E_plus_online_ogd": "E: +Online OGD",
    "F_plus_dynamic_grow_ring": "F: +Dynamic Grow-Ring",
    "G1_matched_gru_sadl": "G1: Matched GRU+SADL",
    "G2_matched_lstm_sadl": "G2: Matched LSTM+SADL",
    "G3_matched_non_ortho_sadl": "G3: Matched Non-Orthogonal Recurrent+SADL",
    "G4_fixed_multiring_sadl": "G4: Fixed Final-Capacity Multi-Ring+SADL+OGD",
}

EXP1_SUITES: Tuple[str, ...] = (
    "pushcube_partial_contact",
    "pushcube_state_multievent",
    "pushcube_rgb_multievent",
)

# Dedicated independent Exp-1 seeds (strictly disjoint from v1/v2/v3 9101..9315, RSI v4 9401..9931,
# Exp2/Exp4 9701..9731, and retired pre-P0-1 smoke seed 7101!)
SMOKE_EXP1_SEED: int = 9401
DEFAULT_EXP1_SEEDS: Tuple[int, ...] = tuple(7201 + 2 * i for i in range(16))  # 7201..7231

# Pre-registered objective collapse thresholds:
# Primary collapse indicator: effective rank collapses below 2.5D (near-1D/2D representation collapse)
# OR shuffled-null transmission excess drops below 0.15 (broken encoder->projector correspondence).
# We ALSO persist the relative 25%-of-dim threshold (`collapse_ratio25_seed`) for full transparency.
COLLAPSE_ABS_RANK_THRESH = 2.5
COLLAPSE_Z_RATIO_THRESH = 0.25
COLLAPSE_H_RATIO_THRESH = 0.15
COLLAPSE_TR_EXCESS_THRESH = 0.15
COLLAPSE_STRICT_Z_RATIO_THRESH = 0.35

# Pre-registered causal comparison pairs (candidate, reference) for exact 2^N sign-flip + Holm-Bonferroni
CAUSAL_COMPARISON_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("sadl_causal_B_vs_A", "B_jepa_official_sadl", "A_pure_jepa"),
    ("mqr_causal_C_vs_A", "C_jepa_mqr", "A_pure_jepa"),
    ("mqr_over_sadl_D_vs_B", "D_jepa_sadl_mqr", "B_jepa_official_sadl"),
    ("sadl_over_mqr_D_vs_C", "D_jepa_sadl_mqr", "C_jepa_mqr"),
    ("mqr_vs_gru_D_vs_G1", "D_jepa_sadl_mqr", "G1_matched_gru_sadl"),
    ("mqr_vs_lstm_D_vs_G2", "D_jepa_sadl_mqr", "G2_matched_lstm_sadl"),
    ("ortho_isolation_D_vs_G3", "D_jepa_sadl_mqr", "G3_matched_non_ortho_sadl"),
    ("grow_vs_fixed_multi_F_vs_G4", "F_plus_dynamic_grow_ring", "G4_fixed_multiring_sadl"),
    ("ogd_vs_unprot_E_vs_D", "E_plus_online_ogd", "D_jepa_sadl_mqr"),
    ("grow_vs_unprot_F_vs_D", "F_plus_dynamic_grow_ring", "D_jepa_sadl_mqr"),
    ("grow_vs_ogd_F_vs_E", "F_plus_dynamic_grow_ring", "E_plus_online_ogd"),
)


# ---------------------------------------------------------------------------
# Suite Hyperparameters (Single Source of Truth Shared by All 10 Arms!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteRecipe:
    suite_name: str
    obs_mode: str                   # "state" or "visual"
    obs_protocol: str               # "partial_state" or "rgb_proprio"
    mode: str                       # "markov" or "memory_v4"
    obs_dim: int
    proprio_dim: int
    action_dim: int
    enc_dim: int
    latent_dim: int
    hidden_dim: int
    mem_dim: int
    ring_dim: int
    ring_hidden_dim: int
    # Dataset budgets
    n_train_p1: int
    n_eval_old: int
    n_adapt_p2: int
    n_eval_new: int
    # Memory schedule
    event_window: int
    delay: int
    p1_task_id: int
    p2_task_id: int
    memory_rule: str
    p1_shift: str
    p2_shift: str
    # Shared Phase-1 training budget
    p1_steps: int
    p1_batch_size: int
    p1_grad_accum: int
    p1_lr: float
    p1_weight_decay: float
    p1_grad_clip: float
    max_env_steps: int
    # Shared Phase-2 continual adaptation budget
    p2_window_size: int
    p2_steps_per_window: int
    p2_unprot_lr: float
    p2_ogd_lr: float
    p2_backbone_lr_ratio: float
    # Shared loss weights
    w_pred: float
    w_goal_act: float
    w_local_act: float
    w_gate_reg: float
    erasure_prob: float
    lambda_d: float
    lambda_s: float
    sigreg_num_proj: int
    balanced_base: bool = False

    def recipe_hash(self) -> str:
        sources = [Path(__file__)] + [
            REPO_ROOT / "mqr" / "jepa" / name for name in (
                "grow_online.py", "grow_world_model.py", "grow_admission.py",
                "official_baselines.py", "contact_benchmark_v4.py",
            )
        ]
        spec = {"protocol": "matched_ogd_holdout_v3", "recipe": asdict(self),
                "source": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}}
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def get_suite_recipe(suite_name: str, *, smoke: bool = False, balanced_base: bool = False) -> SuiteRecipe:
    if suite_name == "pushcube_partial_contact":
        return SuiteRecipe(
            balanced_base=balanced_base,
            suite_name=suite_name,
            obs_mode="state",
            obs_protocol="partial_state",
            mode="markov",
            obs_dim=12,
            proprio_dim=4,
            action_dim=2,
            enc_dim=32,
            latent_dim=16,
            hidden_dim=64,
            mem_dim=16,
            ring_dim=16,
            ring_hidden_dim=20,
            n_train_p1=24 if smoke else 80,
            n_eval_old=8 if smoke else 24,
            n_adapt_p2=12 if smoke else 24,
            n_eval_new=8 if smoke else 24,
            event_window=14,
            delay=16,
            p1_task_id=0,
            p2_task_id=0,
            memory_rule="parity",
            p1_shift="nominal",
            p2_shift="heavy_rubber",
            p1_steps=40 if smoke else 200,
            p1_batch_size=16 if smoke else 32,
            p1_grad_accum=1,
            p1_lr=3.0e-3,
            p1_weight_decay=1e-4,
            p1_grad_clip=2.0,
            max_env_steps=65,
            p2_window_size=6 if smoke else 8,
            p2_steps_per_window=4 if smoke else 8,
            p2_unprot_lr=2.0e-3,
            p2_ogd_lr=1.2e-2,
            p2_backbone_lr_ratio=0.02,
            w_pred=1.5,
            w_goal_act=1.0,
            w_local_act=0.5,
            w_gate_reg=0.01,
            erasure_prob=0.10,
            lambda_d=0.015,
            lambda_s=0.01,
            sigreg_num_proj=128 if smoke else 256,
        )
    if suite_name == "pushcube_state_multievent":
        return SuiteRecipe(
            balanced_base=balanced_base,
            suite_name=suite_name,
            obs_mode="state",
            obs_protocol="partial_state",
            mode="memory_v4",
            obs_dim=16,
            proprio_dim=4,
            action_dim=2,
            enc_dim=32,
            latent_dim=16,
            hidden_dim=64,
            mem_dim=16,
            ring_dim=16,
            ring_hidden_dim=20,
            n_train_p1=32 if smoke else 112,
            n_eval_old=8 if smoke else 24,
            n_adapt_p2=16 if smoke else 32,
            n_eval_new=8 if smoke else 24,
            event_window=18,
            delay=16,
            p1_task_id=0,
            p2_task_id=0,
            memory_rule="key_indexed_query",
            p1_shift="nominal",
            p2_shift="heavy_rubber",
            p1_steps=40 if smoke else 220,
            p1_batch_size=16 if smoke else 32,
            p1_grad_accum=1,
            p1_lr=3.0e-3,
            p1_weight_decay=1e-4,
            p1_grad_clip=2.0,
            max_env_steps=65,
            p2_window_size=8,
            p2_steps_per_window=4 if smoke else 8,
            p2_unprot_lr=2.0e-3,
            p2_ogd_lr=1.2e-2,
            p2_backbone_lr_ratio=0.02,
            w_pred=1.5,
            w_goal_act=1.0,
            w_local_act=0.5,
            w_gate_reg=0.01,
            erasure_prob=0.0,
            lambda_d=0.015,
            lambda_s=0.01,
            sigreg_num_proj=128 if smoke else 256,
        )
    if suite_name == "pushcube_rgb_multievent":
        return SuiteRecipe(
            balanced_base=balanced_base,
            suite_name=suite_name,
            obs_mode="visual",
            obs_protocol="rgb_proprio",
            mode="memory_v4",
            obs_dim=4,
            proprio_dim=4,
            action_dim=2,
            enc_dim=64,
            latent_dim=32,
            hidden_dim=128,
            mem_dim=24,
            ring_dim=24,
            ring_hidden_dim=32,
            n_train_p1=16 if smoke else 72,
            n_eval_old=8 if smoke else 24,
            n_adapt_p2=8 if smoke else 20,
            n_eval_new=8 if smoke else 24,
            event_window=14,
            delay=16,
            p1_task_id=0,
            p2_task_id=0,
            memory_rule="key_indexed_query",
            p1_shift="nominal",
            p2_shift="heavy_rubber",
            p1_steps=20 if smoke else 150,
            p1_batch_size=4,
            p1_grad_accum=2,
            p1_lr=2.0e-3,
            p1_weight_decay=1e-4,
            p1_grad_clip=2.0,
            max_env_steps=55,
            p2_window_size=4,
            p2_steps_per_window=3 if smoke else 6,
            p2_unprot_lr=1.2e-3,
            p2_ogd_lr=1.0e-2,
            p2_backbone_lr_ratio=0.015,
            w_pred=1.5,
            w_goal_act=1.0,
            w_local_act=0.5,
            w_gate_reg=0.01,
            erasure_prob=0.0,
            lambda_d=0.015,
            lambda_s=0.01,
            sigreg_num_proj=128 if smoke else 256,
        )
    raise ValueError(f"Unknown suite_name: {suite_name!r}")


# ---------------------------------------------------------------------------
# Strict-Parity GRU/LSTM Wrapper Sharing Exact MQRJEPAGrowWorldModel Core
# ---------------------------------------------------------------------------


def _count_ring_bank_params(model: MQRJEPAGrowWorldModel) -> int:
    total = 0
    for mod in (model.rings, model.ring_projections, model.ring_gates):
        total += sum(p.numel() for p in mod.parameters())
    return int(total)


def _match_recurrent_hidden_dim(
    kind: str,
    *,
    latent_dim: int,
    mem_dim: int,
    action_dim: int,
    target_params: int,
) -> int:
    """Find smallest hidden_dim >= mem_dim such that GRU/LSTM memory params >= MQR ring bank params."""
    cls = MatchedGRUMemory if kind == "gru" else MatchedLSTMMemory
    for h_dim in range(int(mem_dim), 257, 2):
        cand = cls(latent_dim, mem_dim, action_dim, hidden_dim=h_dim)
        p_cnt = sum(p.numel() for p in cand.parameters())
        if p_cnt >= int(target_params):
            return h_dim
    return 256


class _ZeroParamDeviceAnchor(nn.Module):
    """Zero-parameter device/dtype anchor satisfying ``self.rings[0].h0.{device,dtype}`` lookups."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("h0", torch.empty(0, dtype=torch.float32))


class Exp1RecurrentParityWorldModel(MQRJEPAGrowWorldModel):
    """Exact-parity ``MQRJEPAGrowWorldModel`` replacing ONLY the ring memory with GRU/LSTM.

    Shares the EXACT same ``encoder``, ``projector``, ``predictor``, ``action_operator``,
    ``OfficialSADLLoss``, ``compute_online_window_loss``, and ``make_live_closed_loop_policy``
    as Arms A..F and G3..G4, with ``h_dyn == 0`` (``use_surprise_ring=False``), isolating
    ONLY the recurrent memory architecture (GRU or LSTM vs MQR Orthogonal Ring)!
    """

    def __init__(
        self,
        cfg: MQRJEPAGrowConfig,
        *,
        recurrent_kind: str,
        recurrent_hidden_dim: int,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
    ) -> None:
        super().__init__(cfg, encoder=encoder, projector=projector)
        if recurrent_kind not in ("gru", "lstm"):
            raise ValueError(f"recurrent_kind must be 'gru' or 'lstm', got {recurrent_kind!r}")
        self.recurrent_kind = str(recurrent_kind)
        self.recurrent_hidden_dim = int(recurrent_hidden_dim)

        # Remove unused ring modules so parameter counts reflect ONLY shared core + GRU/LSTM!
        self.rings = nn.ModuleList([_ZeroParamDeviceAnchor()])
        self.ring_projections = nn.ModuleList()
        self.ring_gates = nn.ModuleList()
        self._ring_active_mask = []
        self._ring_names = []

        if self.recurrent_kind == "gru":
            self.ext_memory: ParityMemoryBase = MatchedGRUMemory(
                cfg.latent_dim, cfg.mem_dim, cfg.action_dim, hidden_dim=self.recurrent_hidden_dim
            )
        else:
            self.ext_memory = MatchedLSTMMemory(
                cfg.latent_dim, cfg.mem_dim, cfg.action_dim, hidden_dim=self.recurrent_hidden_dim
            )
        self._base_param_count = self.parameter_count()
        self._base_runtime_bytes = self.resident_bytes()

    def _dev_dt(self) -> Tuple[torch.device, torch.dtype]:
        p = next(self.ext_memory.parameters())
        return p.device, p.dtype

    @property
    def n_rings(self) -> int:
        return 0

    @property
    def n_active_rings(self) -> int:
        return 0

    def _extract_raw_h(self, mem_state: Any) -> torch.Tensor:
        if isinstance(mem_state, tuple):
            return mem_state[0]
        return mem_state

    def reset_episode_memory(
        self,
        batch_size: int = 1,
        *,
        active_readout_idx: int = 0,
        active_dynamics_slot: int = 0,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> GrowOnlineState:
        dev_d, dt_d = self._dev_dt()
        dev = device if device is not None else dev_d
        dt = dtype if dtype is not None else dt_d
        st = self.ext_memory.init_state(batch_size, dev, dt)
        h_list = list(st) if isinstance(st, tuple) else [st]
        return GrowOnlineState(
            h_rings=h_list,
            h_dyn=torch.zeros(batch_size, self.cfg.dyn_dim, device=dev, dtype=dt),
            m_t=torch.zeros(batch_size, self.cfg.mem_dim, device=dev, dtype=dt),
            alpha_rings=torch.ones(batch_size, 1, device=dev, dtype=dt),
            prev_z=None,
            prev_a=torch.zeros(batch_size, self.cfg.action_dim, device=dev, dtype=dt),
            step=0,
            active_readout_idx=int(active_readout_idx),
            active_dynamics_slot=int(active_dynamics_slot),
        )

    reset_online_state = reset_episode_memory

    def step_online_rings(
        self,
        obs_t: torch.Tensor | np.ndarray,
        prev_action: torch.Tensor,
        state: GrowOnlineState,
        *,
        proprio_t: Optional[torch.Tensor | np.ndarray] = None,
        active_ring_mask: Optional[Sequence[bool]] = None,
        dynamics_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, GrowOnlineState, Dict[str, Any]]:
        del active_ring_mask
        d_slot = state.active_dynamics_slot if dynamics_slot is None else int(dynamics_slot)
        h_enc, z_t = self.encode(obs_t, proprio_t, update_bn=False)
        if state.prev_z is None:
            delta_jepa = torch.zeros_like(z_t)
        else:
            z_hat = self.predict_next(state.prev_z, state.m_t, prev_action, h_dyn=None, dynamics_slot=d_slot)
            delta_jepa = z_t - z_hat.detach()

        mem_prev: Any = tuple(state.h_rings) if self.recurrent_kind == "lstm" else state.h_rings[0]
        mem_next, m_next, info_m = self.ext_memory.step(mem_prev, z_t, delta_jepa, prev_action)
        h_next_list = list(mem_next) if isinstance(mem_next, tuple) else [mem_next]
        zeros_g = torch.zeros(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)

        next_state = GrowOnlineState(
            h_rings=h_next_list,
            h_dyn=torch.zeros_like(state.h_dyn),
            m_t=m_next,
            alpha_rings=torch.ones(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype),
            prev_z=z_t,
            prev_a=prev_action,
            step=state.step + 1,
            active_readout_idx=state.active_readout_idx,
            active_dynamics_slot=d_slot,
        )
        diag: Dict[str, Any] = {
            "h_enc": h_enc,
            "z_t": z_t,
            "m_t": m_next,
            "alpha_rings": next_state.alpha_rings,
            "ring_readouts": [m_next],
            "delta_jepa": delta_jepa,
            "jepa_surprise_sq": delta_jepa.pow(2).sum(dim=-1),
            "g_rot": zeros_g,
            "g_write": info_m.get("g_mean", zeros_g),
            "g_dyn": zeros_g,
            "ring_diags": [],
        }
        return h_enc, z_t, next_state, diag

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        *,
        proprio_seq: Optional[torch.Tensor] = None,
        prev_act_init: Optional[torch.Tensor] = None,
        erasure_mask: Optional[torch.Tensor] = None,
        active_ring_mask: Optional[Sequence[bool]] = None,
        dynamics_slot: int = 0,
        detach_encoder_to_rings: bool = False,
    ) -> Dict[str, Any]:
        del active_ring_mask
        dev, dt = self._dev_dt()
        h_enc_all, z_all = self.encode(obs_seq, proprio_seq)
        bsz, steps, _ = z_all.shape

        mem_state = self.ext_memory.init_state(bsz, dev, dt)
        h_dyn = torch.zeros(bsz, self.cfg.dyn_dim, device=dev, dtype=dt)
        pa0 = prev_act_init if prev_act_init is not None else torch.zeros(bsz, self.cfg.action_dim, device=dev, dtype=dt)

        h_raw_hist: List[torch.Tensor] = []
        m_list, alpha_list, h_dyn_list, z_hat_list, g_list = [], [], [], [], []
        prev_z: Optional[torch.Tensor] = None
        prev_m: Optional[torch.Tensor] = None

        for t in range(steps):
            z_t_raw = z_all[:, t]
            z_t_in = z_t_raw.detach() if detach_encoder_to_rings else z_t_raw
            if erasure_mask is not None:
                z_t_mem = torch.where(erasure_mask[:, t].unsqueeze(-1), torch.zeros_like(z_t_in), z_t_in)
            else:
                z_t_mem = z_t_in

            pa = pa0 if t == 0 else act_seq[:, t - 1]
            if prev_z is None or prev_m is None:
                delta_jepa = torch.zeros_like(z_t_mem)
            else:
                z_hat_prev = self.predict_next(prev_z, prev_m, pa, h_dyn=None, dynamics_slot=dynamics_slot)
                z_hat_list.append(z_hat_prev)
                delta_jepa = z_t_mem - z_hat_prev.detach()

            mem_state, m_t, _ = self.ext_memory.step(mem_state, z_t_mem, delta_jepa, pa)
            h_raw = self._extract_raw_h(mem_state)
            h_raw_hist.append(h_raw)
            m_list.append(m_t)
            alpha_list.append(torch.ones(bsz, 1, device=dev, dtype=dt))
            h_dyn_list.append(h_dyn)
            g_list.append(torch.zeros(bsz, 1, device=dev, dtype=dt))
            prev_z = z_t_in
            prev_m = m_t

        h_raw_seq = torch.stack(h_raw_hist, dim=1)
        m_seq = torch.stack(m_list, dim=1)
        g_seq = torch.stack(g_list, dim=1)
        return {
            "h_enc_seq": h_enc_all,
            "z_seq": z_all,
            "m_seq": m_seq,
            "alpha_seq": torch.stack(alpha_list, dim=1),
            "h_rings_seq": [h_raw_seq],
            "ring_readouts_seq": [m_seq],
            "g_wr_rings_seq": [torch.ones_like(h_raw_seq)],
            "g_rot_rings_seq": [torch.ones_like(h_raw_seq)],
            "keep_rings_seq": [torch.zeros_like(h_raw_seq)],
            "h_dyn_seq": torch.stack(h_dyn_list, dim=1),
            "z_hat_seq": torch.stack(z_hat_list, dim=1) if z_hat_list else z_all[:, :0],
            "g_mean_seq": g_seq,
            "u_mean_seq": g_seq,
        }

    def compute_online_window_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        goal_obs: torch.Tensor,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Temporarily point rings[0] lookup via override — delegate cleanly without touching self.rings
        dev, dt = self._dev_dt()
        c = self.cfg
        bsz = int(obs_seq.shape[0])
        t_len = int(obs_seq.shape[1])
        t_act = max(0, t_len - 1)
        proprio_seq = kwargs.get("proprio_seq")
        goal_proprio = kwargs.get("goal_proprio")
        target_act_seq = kwargs.get("target_act_seq")
        valid_mask = kwargs.get("valid_mask")
        control_mask = kwargs.get("control_mask")
        erasure_mask = kwargs.get("erasure_mask")
        w_pred = kwargs.get("w_pred")
        w_sadl = float(kwargs.get("w_sadl", 1.0))
        w_beh = kwargs.get("w_beh")
        w_local_act = kwargs.get("w_local_act")
        detach_encoder_to_rings = bool(kwargs.get("detach_encoder_to_rings", False))

        act_pad = act_seq
        if act_pad.shape[1] == t_act:
            act_pad = torch.cat([act_pad, torch.zeros(bsz, 1, c.action_dim, device=dev, dtype=dt)], dim=1)
        pa_seq = torch.cat([torch.zeros(bsz, 1, c.action_dim, device=dev, dtype=dt), act_pad[:, :-1]], dim=1)

        roll = self.forward_sequence(
            obs_seq,
            act_pad,
            proprio_seq=proprio_seq,
            erasure_mask=erasure_mask,
            detach_encoder_to_rings=detach_encoder_to_rings,
        )
        h_enc_seq = roll["h_enc_seq"]
        z_seq = roll["z_seq"]
        m_seq = roll["m_seq"]
        h_dyn_seq = roll["h_dyn_seq"]
        h_goal, z_goal = self.encode(goal_obs, goal_proprio, update_bn=False)

        vm = valid_mask.to(device=dev, dtype=dt) if valid_mask is not None else torch.ones(bsz, t_act, device=dev, dtype=dt)
        cm = control_mask.to(device=dev, dtype=dt) * vm if control_mask is not None else vm
        balance = (control_feature_balance(h_enc_seq[:, :-1], z_seq[:, :-1], cm)
                   if c.w_feature_balance > 0 else z_seq.new_zeros(()))
        actor_prev, cm = actor_training_inputs(pa_seq[:, :-1], cm, c, self.training)

        if t_act > 0 and vm.sum() > 0:
            z_pred = self.predict_next(
                z_seq[:, :-1].reshape(bsz * t_act, -1),
                m_seq[:, :-1].reshape(bsz * t_act, -1),
                act_pad[:, :-1].reshape(bsz * t_act, -1),
                h_dyn=None,
            ).view(bsz, t_act, -1)
            pred_err = (z_pred - z_seq[:, 1:].detach()).pow(2).mean(dim=-1)
            loss_pred = (pred_err * vm).sum() / vm.sum().clamp_min(1.0)
        else:
            loss_pred = z_seq.new_zeros(())

        if c.use_sadl and w_sadl > 0.0:
            if isinstance(self.sadl, OfficialSADLLoss) and bsz >= 2:
                h_3d = torch.cat([h_enc_seq, h_goal.unsqueeze(1)], dim=1)
                z_3d = torch.cat([z_seq, z_goal.unsqueeze(1)], dim=1)
                loss_sadl, sadl_info = self.sadl(h_3d, z_3d)
            else:
                h_pool = torch.cat([h_enc_seq.reshape(-1, c.enc_dim), h_goal.reshape(-1, c.enc_dim)], dim=0)
                z_pool = torch.cat([z_seq.reshape(-1, c.latent_dim), z_goal.reshape(-1, c.latent_dim)], dim=0)
                loss_sadl, sadl_info = self.sadl(h_pool, z_pool)
        else:
            loss_sadl = z_seq.new_zeros(())
            sadl_info = {
                "eff_rank_h": effective_rank(h_enc_seq.reshape(-1, c.enc_dim).detach()),
                "eff_rank_z": effective_rank(z_seq.reshape(-1, c.latent_dim).detach()),
            }

        tgt_act = target_act_seq if target_act_seq is not None else act_pad[:, :-1]
        if t_act > 0 and cm.sum() > 0:
            z_cur = z_seq[:, :-1].reshape(bsz * t_act, -1)
            z_nxt = z_seq[:, 1:].reshape(bsz * t_act, -1)
            m_cur = m_seq[:, :-1].reshape(bsz * t_act, -1)
            hd_cur = h_dyn_seq[:, :-1].reshape(bsz * t_act, -1)
            pa_cur = actor_prev.reshape(bsz * t_act, -1)
            zg_rep = z_goal.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)
            a_goal = self.act_direct(z_cur, m_cur, hd_cur, zg_rep, pa_cur).view(bsz, t_act, -1)
            a_local = self._apply_action_head(z_cur, m_cur, hd_cur, z_nxt - z_cur, pa_cur).view(bsz, t_act, -1)
            loss_beh = ((a_goal - tgt_act).pow(2).mean(dim=-1) * cm).sum() / cm.sum().clamp_min(1.0)
            loss_loc = ((a_local - tgt_act).pow(2).mean(dim=-1) * cm).sum() / cm.sum().clamp_min(1.0)
        else:
            loss_beh = z_seq.new_zeros(())
            loss_loc = z_seq.new_zeros(())

        wp = float(c.w_pred if w_pred is None else w_pred)
        wb = float(c.w_goal_act if w_beh is None else w_beh)
        wl = float(c.w_local_act if w_local_act is None else w_local_act)
        total = wp * loss_pred + w_sadl * loss_sadl + wb * loss_beh + wl * loss_loc + c.w_feature_balance * balance
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_pred": float(loss_pred.detach().item()),
            "loss_sadl": float(loss_sadl.detach().item()),
            "loss_beh": float(loss_beh.detach().item()),
            "loss_loc": float(loss_loc.detach().item()),
            "eff_rank_h": float(sadl_info.get("eff_rank_h", 0.0)),
            "eff_rank_z": float(sadl_info.get("eff_rank_z", 0.0)),
        }

    @torch.no_grad()
    def orthogonality_error(self) -> Dict[str, Any]:
        return {
            "per_ring_ortho_err": [],
            "mem_ortho_err": float(self.ext_memory.orthogonality_error()),
            "dyn_ortho_err": 0.0,
            "max_ortho_err": float(self.ext_memory.orthogonality_error()),
        }

    @torch.no_grad()
    def measure_full_representation_health(
        self,
        obs_seq: torch.Tensor | np.ndarray,
        act_seq: torch.Tensor | np.ndarray,
        *,
        proprio_seq: Optional[torch.Tensor | np.ndarray] = None,
        history_targets: Optional[torch.Tensor | np.ndarray] = None,
        n_shuffles: int = 64,
        seed: int = 0,
        active_ring_mask: Optional[Sequence[bool]] = None,
    ) -> Dict[str, Any]:
        del active_ring_mask
        was_training = self.training
        self.eval()
        dev, dt = self._dev_dt()
        obs_t = torch.as_tensor(obs_seq, device=dev, dtype=dt) if self.cfg.obs_mode == "state" else obs_seq
        act_t = torch.as_tensor(act_seq, device=dev, dtype=dt)
        t_obs = int(obs_t.shape[1]) if hasattr(obs_t, "shape") else len(obs_t[0])
        bsz = int(act_t.shape[0])
        if act_t.shape[1] == t_obs - 1:
            act_t = torch.cat([act_t, torch.zeros(bsz, 1, self.cfg.action_dim, device=dev, dtype=dt)], dim=1)

        roll = self.forward_sequence(obs_t, act_t, proprio_seq=proprio_seq)
        h_flat = roll["h_enc_seq"].reshape(-1, self.cfg.enc_dim).detach().cpu()
        z_flat = roll["z_seq"].reshape(-1, self.cfg.latent_dim).detach().cpu()
        m_flat = roll["m_seq"].reshape(-1, self.cfg.mem_dim).detach().cpu()
        hr_flat = roll["h_rings_seq"][0].reshape(-1, self.recurrent_hidden_dim).detach().cpu()

        null_stats = shuffled_transmission_null(
            h_flat, z_flat, n_shuffles=int(n_shuffles), seed=int(seed),
            gamma=self.cfg.sadl_gamma, rho=self.cfg.sadl_rho,
        )
        eff_r_h = float(effective_rank(hr_flat))
        probe_res: Optional[Dict[str, float]] = None
        if history_targets is not None:
            y_raw = torch.as_tensor(history_targets, dtype=torch.float64)
            if y_raw.ndim == 1 and y_raw.shape[0] == bsz:
                feat_m = roll["m_seq"][:, -1].detach().cpu().double()
                feat_all = roll["h_rings_seq"][0][:, -1].detach().cpu().double()
                y_mat = y_raw.unsqueeze(-1)
            elif y_raw.ndim == 2 and y_raw.shape[0] == bsz:
                feat_m = roll["m_seq"][:, -1].detach().cpu().double()
                feat_all = roll["h_rings_seq"][0][:, -1].detach().cpu().double()
                y_mat = y_raw
            else:
                feat_m = m_flat.double()
                feat_all = hr_flat.double()
                y_mat = y_raw.reshape(feat_m.shape[0], -1)
            probe_res = {
                "m_t_score": _ridge_cv_decodability(feat_m, y_mat, seed=seed),
                "rings_concat_score": _ridge_cv_decodability(feat_all, y_mat, seed=seed),
            }

        if was_training:
            self.train()
        cap = self.capacity_summary()
        return {
            "eff_rank_H": float(null_stats["eff_rank_h"]),
            "eff_rank_Z": float(null_stats["eff_rank_z"]),
            "exc_H": float(null_stats["exc_h"]),
            "exc_Z": float(null_stats["exc_z"]),
            "transmission_HZ": float(null_stats["tr"]),
            "tr_shuffled_mean": float(null_stats["shuffled_mean"]),
            "tr_excess": float(null_stats["tr_excess"]),
            "tr_p_value": float(null_stats["p_value"]),
            "saturated_null": bool(null_stats["saturated_null"]),
            "eff_rank_m": float(effective_rank(m_flat)),
            "eff_rank_h_dyn": 0.0,
            "eff_rank_rings": [eff_r_h],
            "eff_rank_ring_mean": eff_r_h,
            "eff_rank_rings_concat": eff_r_h,
            "cross_ring_mean_cos": 0.0,
            "cross_ring_max_cos": 0.0,
            "ring_ortho_errors": [],
            "dyn_ortho_err": 0.0,
            "max_ortho_err": 0.0,
            "gate_stats": [],
            "linear_history_decodability": probe_res,
            "n_active_rings": 0,
            "n_total_rings": 0,
            "n_readout_slots": 1,
            "n_dynamics_slots": 1,
            "total_params": cap["total_params"],
            "total_runtime_bytes": cap["total_runtime_bytes"],
        }


# ---------------------------------------------------------------------------
# Helpers: Seeding, Data Collation, History Targets, Shared Init & Diagnostics
# ---------------------------------------------------------------------------


def _seed_everything(seed: int, device: torch.device) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _make_base_cfg(
    recipe: SuiteRecipe,
    *,
    use_ring: bool,
    use_sadl: bool,
    non_orthogonal: bool = False,
    initial_rings: int = 1,
    init_extra_rings_nonzero: bool = False,
) -> MQRJEPAGrowConfig:
    if recipe.obs_mode == "visual":
        return MQRJEPAGrowConfig.for_visual(
            backbone="cnn",
            proprio_dim=recipe.proprio_dim,
            action_dim=recipe.action_dim,
            enc_dim=recipe.enc_dim,
            latent_dim=recipe.latent_dim,
            hidden_dim=recipe.hidden_dim,
            mem_dim=recipe.mem_dim,
            ring_dim=recipe.ring_dim,
            ring_hidden_dim=recipe.ring_hidden_dim,
            projector_norm="hidden_batch",
            use_ring=use_ring,
            use_surprise_ring=False,
            non_orthogonal=non_orthogonal,
            initial_rings=initial_rings,
            init_extra_rings_nonzero=init_extra_rings_nonzero,
            use_sadl=use_sadl,
            sadl_mode="official",
            sadl_demand_type="sigreg",
            lambda_d=recipe.lambda_d,
            lambda_s=recipe.lambda_s,
            sigreg_num_proj=recipe.sigreg_num_proj,
            w_pred=recipe.w_pred,
            w_goal_act=recipe.w_goal_act,
            w_local_act=recipe.w_local_act,
            w_gate_reg=recipe.w_gate_reg,
            erasure_prob=recipe.erasure_prob,
            use_mem_bottleneck=False,
        )
    return MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=recipe.obs_dim,
        action_dim=recipe.action_dim,
        enc_dim=recipe.enc_dim,
        latent_dim=recipe.latent_dim,
        hidden_dim=recipe.hidden_dim,
        mem_dim=recipe.mem_dim,
        ring_dim=recipe.ring_dim,
        ring_hidden_dim=recipe.ring_hidden_dim,
        projector_norm="hidden_batch",
        use_ring=use_ring,
        use_surprise_ring=False,
        non_orthogonal=non_orthogonal,
        initial_rings=initial_rings,
        init_extra_rings_nonzero=init_extra_rings_nonzero,
        use_sadl=use_sadl,
        sadl_mode="official",
        sadl_demand_type="sigreg",
        lambda_d=recipe.lambda_d,
        lambda_s=recipe.lambda_s,
        sigreg_num_proj=recipe.sigreg_num_proj,
        w_pred=recipe.w_pred,
        w_goal_act=recipe.w_goal_act,
        w_local_act=recipe.w_local_act,
        w_gate_reg=recipe.w_gate_reg,
        erasure_prob=recipe.erasure_prob,
        use_mem_bottleneck=False,
    )


def _copy_shared_core_weights(src: MQRJEPAGrowWorldModel, dst: MQRJEPAGrowWorldModel) -> float:
    """Copy EXACT initial weights of (encoder, projector, predictor, action_operator) & verify 0.0 diff."""
    max_diff = 0.0
    for attr in ("encoder", "projector", "predictor", "action_operator"):
        sd = copy.deepcopy(getattr(src, attr).state_dict())
        getattr(dst, attr).load_state_dict(sd)
        for k, v in sd.items():
            v2 = getattr(dst, attr).state_dict()[k]
            if torch.is_floating_point(v):
                max_diff = max(max_diff, float((v - v2).abs().max().item()))
    return max_diff


def _collate_suite_episodes(
    episodes: Sequence[ContactEpisodeV4],
    recipe: SuiteRecipe,
    device: torch.device,
) -> Dict[str, Any]:
    """Collate state or visual episodes (keeping full uint8 RGB on CPU RAM to protect VRAM)."""
    if recipe.obs_mode == "visual":
        data = collate_visual_trajectories(
            episodes, action_dim=recipe.action_dim, proprio_dim=recipe.proprio_dim
        )
        return {
            "obs_all": data["rgb_seq"],            # uint8 [N, T, H, W, 3] on CPU
            "prop_all": data["proprio_seq"],       # float32 [N, T, P] on CPU
            "act_all": data["act_seq"],            # float32 [N, T, A] on CPU
            "goal_all": data["goal_rgb"],          # uint8 [N, H, W, 3] on CPU
            "goal_prop_all": data["goal_proprio"], # float32 [N, P] on CPU
            "vm_all": data["valid_mask"],
            "cm_all": data["control_mask"],
            "cs_all": data["ctrl_starts"],
            "is_visual": True,
        }
    data = collate_full_trajectories(episodes, action_dim=recipe.action_dim, device=device)
    return {
        "obs_all": data["obs_seq"],
        "prop_all": None,
        "act_all": data["act_seq"],
        "goal_all": data["goal_obs"],
        "goal_prop_all": None,
        "vm_all": data["valid_mask"],
        "cm_all": data["control_mask"],
        "cs_all": data["ctrl_starts"],
        "is_visual": False,
    }


def _episodes_to_online_window(
    episodes: Sequence[ContactEpisodeV4],
    recipe: SuiteRecipe,
    device: torch.device,
    *,
    include_behavior_targets: bool = True,
) -> OnlineWindowBatch:
    """Build an ``OnlineWindowBatch`` for BOTH state and visual RGB episodes."""
    if recipe.obs_mode == "visual":
        data = collate_visual_trajectories(
            episodes, action_dim=recipe.action_dim, proprio_dim=recipe.proprio_dim
        )
        obs = data["rgb_seq"].to(device=device)
        prop = data["proprio_seq"].to(device=device)
        t_trans = max(0, int(obs.shape[1]) - 1)
        act = data["act_seq"][:, :t_trans].to(device=device)
        goal = data["goal_rgb"].to(device=device)
        g_prop = data["goal_proprio"].to(device=device)
        vm = data["valid_mask"].to(device=device)
        cm = data["control_mask"].to(device=device)
        return OnlineWindowBatch(
            obs_seq=obs,
            act_seq=act,
            goal_obs=goal,
            proprio_seq=prop,
            goal_proprio=g_prop,
            target_act_seq=act.clone() if include_behavior_targets else None,
            valid_mask=vm,
            control_mask=cm,
        )
    return OnlineWindowBatch.from_episodes(
        episodes,
        action_dim=recipe.action_dim,
        include_behavior_targets=include_behavior_targets,
        device=device,
    )


def _extract_probe_features_and_targets(
    model: MQRJEPAGrowWorldModel,
    episodes: Sequence[ContactEpisodeV4],
    recipe: SuiteRecipe,
    device: torch.device,
    *,
    regime_labels: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen model on episodes in eval mode and collect (H, Z, m_seq, h_ring_seq, m_probe, h_probe, y)."""
    was_training = model.training
    model.eval()
    batch = _collate_suite_episodes(episodes, recipe, device)
    obs_all = batch["obs_all"]
    prop_all = batch["prop_all"]
    act_all = batch["act_all"]
    cs_all = batch["cs_all"]
    n_eps = int(obs_all.shape[0])

    # Chunked forward pass so visual RGB eval never spikes VRAM (< 200 MB!)
    chunk = 8 if recipe.obs_mode == "visual" else n_eps
    h_chunks, z_chunks, m_chunks, hr_chunks = [], [], [], []
    m_dec_list, hr_dec_list = [], []

    with torch.no_grad():
        for start in range(0, n_eps, chunk):
            end = min(n_eps, start + chunk)
            obs_c = obs_all[start:end].to(device=device) if batch["is_visual"] else obs_all[start:end]
            prop_c = prop_all[start:end].to(device=device) if prop_all is not None else None
            act_c = act_all[start:end].to(device=device) if batch["is_visual"] else act_all[start:end]
            roll = model.forward_sequence(obs_c, act_c, proprio_seq=prop_c)

            h_chunks.append(roll["h_enc_seq"].detach().cpu())
            z_chunks.append(roll["z_seq"].detach().cpu())
            m_seq_c = roll["m_seq"].detach().cpu()
            m_chunks.append(m_seq_c)

            if len(roll["h_rings_seq"]) > 0:
                hr_seq_c = torch.cat([hs.detach().cpu() for hs in roll["h_rings_seq"]], dim=-1)
            else:
                hr_seq_c = torch.zeros_like(m_seq_c)
            hr_chunks.append(hr_seq_c)

            # Extract probe states at decision step (memory_v4: ctrl_start) or late contact step (markov)
            for local_i, global_i in enumerate(range(start, end)):
                t_len = int(m_seq_c.shape[1])
                if recipe.mode == "memory_v4":
                    t_idx = min(max(0, int(cs_all[global_i].item())), t_len - 1)
                else:
                    # Partial-state contact: probe late trajectory step after contact/dynamics reveal
                    valid_steps = int(batch["vm_all"][global_i].sum().item())
                    t_idx = min(max(0, valid_steps - 1), t_len - 1)
                m_dec_list.append(m_seq_c[local_i, t_idx])
                hr_dec_list.append(hr_seq_c[local_i, t_idx])

    if was_training:
        model.train()

    h_cat = torch.cat(h_chunks, dim=0)     # [N, T, enc_dim]
    z_cat = torch.cat(z_chunks, dim=0)     # [N, T, latent_dim]
    m_cat = torch.cat(m_chunks, dim=0)     # [N, T, mem_dim]
    hr_cat = torch.cat(hr_chunks, dim=0)   # [N, T, sum_d_ring]
    m_dec = torch.stack(m_dec_list, dim=0)   # [N, mem_dim]
    hr_dec = torch.stack(hr_dec_list, dim=0) # [N, sum_d_ring]

    # Build linear history decodability target y:
    # - memory_v4: binary regime (+1/-1) requiring multi-event memory + delayed query
    # - markov (partial_state): if mixed regimes provided, binary hidden shift regime (0 vs 1);
    #   else continuous hidden cube orientation [cos(2*yaw), sin(2*yaw)] (absent from 12d partial_state!)
    if regime_labels is not None:
        y_t = torch.tensor(list(regime_labels), dtype=torch.float64).unsqueeze(-1)
    elif recipe.mode == "memory_v4":
        y_t = torch.tensor([1.0 if int(ep.regime) > 0 else 0.0 for ep in episodes], dtype=torch.float64).unsqueeze(-1)
    else:
        rows = []
        for ep in episodes:
            # Extract hidden cube quaternion from init_qpos[5:9] -> cos(2*yaw), sin(2*yaw)
            q = ep.init_qpos
            if len(q) >= 9:
                qw, qx, qy, qz = float(q[5]), float(q[6]), float(q[7]), float(q[8])
                yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            else:
                yaw = 0.0
            rows.append([math.cos(2.0 * yaw), math.sin(2.0 * yaw)])
        y_t = torch.tensor(rows, dtype=torch.float64)

    return h_cat, z_cat, m_cat, hr_cat, m_dec, hr_dec, y_t


@torch.no_grad()
def _measure_exp1_health(
    model: MQRJEPAGrowWorldModel,
    episodes: Sequence[ContactEpisodeV4],
    recipe: SuiteRecipe,
    device: torch.device,
    *,
    seed: int,
    regime_labels: Optional[Sequence[int]] = None,
    n_shuffles: int = 64,
) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
    """Compute all representation health metrics + cached (H, Z, m) tensors for drift measurement."""
    h_seq, z_seq, m_seq, hr_seq, m_dec, hr_dec, y_t = _extract_probe_features_and_targets(
        model, episodes, recipe, device, regime_labels=regime_labels
    )
    h_flat = h_seq.reshape(-1, recipe.enc_dim)
    z_flat = z_seq.reshape(-1, recipe.latent_dim)
    m_flat = m_seq.reshape(-1, recipe.mem_dim)
    hr_flat = hr_seq.reshape(-1, hr_seq.shape[-1])

    # Cap rows for shuffled_transmission_null to 512 evenly strided samples for fast deterministic exact stats
    n_rows = int(h_flat.shape[0])
    if n_rows > 512:
        stride_idx = torch.linspace(0, n_rows - 1, steps=512).long()
        h_null = h_flat[stride_idx]
        z_null = z_flat[stride_idx]
    else:
        h_null = h_flat
        z_null = z_flat

    null_stats = shuffled_transmission_null(
        h_null,
        z_null,
        n_shuffles=int(n_shuffles),
        seed=int(seed),
        gamma=model.cfg.sadl_gamma,
        rho=model.cfg.sadl_rho,
    )

    eff_r_H = float(effective_rank(h_flat))
    eff_r_Z = float(effective_rank(z_flat))
    eff_r_m = float(effective_rank(m_flat))
    eff_r_hr = float(effective_rank(hr_flat)) if float(hr_flat.abs().max().item()) > 1e-10 else 0.0

    # Linear history decodability on frozen memory states (m_t and h_ring)
    if float(m_dec.abs().max().item()) <= 1e-10:
        # Pure memoryless JEPA (A / B): exact chance baseline (0.50 for binary, 0.0 for continuous R^2)
        uniq = torch.unique(y_t)
        is_binary = y_t.shape[1] == 1 and uniq.numel() <= 2
        probe_m = 0.5 if is_binary else 0.0
    else:
        probe_m = float(_ridge_cv_decodability(m_dec.double(), y_t, seed=seed))

    if float(hr_dec.abs().max().item()) <= 1e-10:
        uniq = torch.unique(y_t)
        is_binary = y_t.shape[1] == 1 and uniq.numel() <= 2
        probe_hr = 0.5 if is_binary else 0.0
    else:
        probe_hr = float(_ridge_cv_decodability(hr_dec.double(), y_t, seed=seed))

    # Pre-registered objective collapse criteria:
    # Primary: absolute low-rank collapse (< 2.5D on Z or H) OR broken H->Z transmission (tr_excess < 0.15).
    # Secondary sensitivity check: relative 25% of latent_dim (stored alongside primary per_seed!).
    tr_excess = float(null_stats["tr_excess"])
    c_z = eff_r_Z < COLLAPSE_ABS_RANK_THRESH
    c_h = eff_r_H < COLLAPSE_ABS_RANK_THRESH
    c_tr = tr_excess < COLLAPSE_TR_EXCESS_THRESH
    collapsed = bool(c_z or c_h or c_tr)
    collapsed_ratio25 = bool(
        (eff_r_Z < COLLAPSE_Z_RATIO_THRESH * float(recipe.latent_dim))
        or (eff_r_H < COLLAPSE_H_RATIO_THRESH * float(recipe.enc_dim))
        or c_tr
    )

    ortho_err = float(model.orthogonality_error()["max_ortho_err"]) if model.cfg.use_ring else 0.0
    metrics = {
        "eff_rank_H": eff_r_H,
        "eff_rank_Z": eff_r_Z,
        "eff_rank_H_norm": eff_r_H / float(recipe.enc_dim),
        "eff_rank_Z_norm": eff_r_Z / float(recipe.latent_dim),
        "exc_H": float(null_stats["exc_h"]),
        "exc_Z": float(null_stats["exc_z"]),
        "transmission_HZ": float(null_stats["tr"]),
        "tr_shuffled_mean": float(null_stats["shuffled_mean"]),
        "tr_excess": tr_excess,
        "tr_p_value": float(null_stats["p_value"]),
        "eff_rank_h_ring": eff_r_hr,
        "eff_rank_m_t": eff_r_m,
        "linear_history_decodability_m_t": probe_m,
        "linear_history_decodability_h_ring": probe_hr,
        "linear_history_decodability": max(probe_m, probe_hr),
        "collapse_seed": 1.0 if collapsed else 0.0,
        "collapse_strict_seed": 1.0 if collapsed_ratio25 else 0.0,
        "collapse_z_low_rank": 1.0 if c_z else 0.0,
        "collapse_h_low_rank": 1.0 if c_h else 0.0,
        "collapse_tr_broken": 1.0 if c_tr else 0.0,
        "max_ortho_err": ortho_err,
        "n_active_rings": float(model.n_active_rings),
        "n_total_rings": float(model.n_rings),
        "total_params": float(model.parameter_count()),
        "total_runtime_bytes": float(model.resident_bytes()),
    }
    cache = {
        "H": h_flat.double(),
        "Z": z_flat.double(),
        "M": m_flat.double(),
    }
    return metrics, cache


def _compute_representation_drift(
    before: Mapping[str, torch.Tensor],
    after: Mapping[str, torch.Tensor],
) -> Dict[str, float]:
    """Compute relative L2 & cosine continual representation drift on identical held-out Phase-1 data."""
    def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
        na = float(a.norm().item())
        nb = float(b.norm().item())
        if na <= 1e-10 and nb <= 1e-10:
            return 0.0
        return float((b - a).norm().item() / max(na, 1e-8))

    def _cos_drift(a: torch.Tensor, b: torch.Tensor) -> float:
        na = a.norm(dim=-1)
        nb = b.norm(dim=-1)
        valid = (na > 1e-8) & (nb > 1e-8)
        if not bool(valid.any().item()):
            return 0.0
        cos = (a[valid] * b[valid]).sum(dim=-1) / (na[valid] * nb[valid])
        return float((1.0 - cos.clamp(-1.0, 1.0)).mean().item())

    return {
        "drift_Z_rel_l2": _rel_l2(before["Z"], after["Z"]),
        "drift_H_rel_l2": _rel_l2(before["H"], after["H"]),
        "drift_m_rel_l2": _rel_l2(before["M"], after["M"]),
        "drift_Z_cosine": _cos_drift(before["Z"], after["Z"]),
    }


# ---------------------------------------------------------------------------
# Strict Shared Phase-1 Trainer (IDENTICAL Minibatch & Erasure Schedule!)
# ---------------------------------------------------------------------------


def _build_shared_train_schedule(
    n_eps: int,
    t_len: int,
    recipe: SuiteRecipe,
    seed: int,
) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]:
    """Pre-generate IDENTICAL minibatch indices and erasure masks shared across all Phase-1 arms."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed) + 137)
    mb = min(max(1, int(recipe.p1_batch_size)), int(n_eps))
    n_micro = int(recipe.p1_steps) * max(1, int(recipe.p1_grad_accum))
    idx_list: List[torch.Tensor] = []
    erasure_list: List[Optional[torch.Tensor]] = []
    for _ in range(n_micro):
        idx = (
            torch.randint(0, int(n_eps), (mb,), generator=rng)
            if mb < int(n_eps)
            else torch.arange(int(n_eps))
        )
        idx_list.append(idx)
        if recipe.erasure_prob > 0.0 and t_len > 2:
            em = torch.rand((int(idx.numel()), int(t_len)), generator=rng) < float(recipe.erasure_prob)
            em[:, 0] = False
            em[:, -1] = False
            erasure_list.append(em)
        else:
            erasure_list.append(None)
    return idx_list, erasure_list


def _train_phase1_shared(
    model: MQRJEPAGrowWorldModel,
    batch_data: Mapping[str, Any],
    idx_schedule: Sequence[torch.Tensor],
    erasure_schedule: Sequence[Optional[torch.Tensor]],
    recipe: SuiteRecipe,
    device: torch.device,
) -> Dict[str, float]:
    """Train ANY arm under the EXACT same optimizer, LR schedule, batch order, and erasure masks."""
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(recipe.p1_lr), weight_decay=float(recipe.p1_weight_decay)
    )
    grad_accum = max(1, int(recipe.p1_grad_accum))
    n_steps = max(1, len(idx_schedule) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_steps, eta_min=float(recipe.p1_lr) * 0.05
    )

    is_vis = bool(batch_data["is_visual"])
    obs_all = batch_data["obs_all"]
    prop_all = batch_data["prop_all"]
    act_all = batch_data["act_all"]
    goal_all = batch_data["goal_all"]
    goal_prop_all = batch_data["goal_prop_all"]
    vm_all = batch_data["vm_all"]
    cm_all = batch_data["cm_all"]
    nb = device.type == "cuda"

    last_metrics: Dict[str, float] = {}
    t0 = time.perf_counter()
    for step_i in range(n_steps):
        opt.zero_grad()
        for acc_i in range(grad_accum):
            micro_i = step_i * grad_accum + acc_i
            idx_cpu = idx_schedule[micro_i]
            em_cpu = erasure_schedule[micro_i]

            if is_vis:
                obs_b = obs_all[idx_cpu].to(device=device, non_blocking=nb)
                prop_b = prop_all[idx_cpu].to(device=device, non_blocking=nb) if prop_all is not None else None
                act_b = act_all[idx_cpu].to(device=device, non_blocking=nb)
                goal_b = goal_all[idx_cpu].to(device=device, non_blocking=nb)
                gprop_b = goal_prop_all[idx_cpu].to(device=device, non_blocking=nb) if goal_prop_all is not None else None
                vm_b = vm_all[idx_cpu].to(device=device, non_blocking=nb)
                cm_b = cm_all[idx_cpu].to(device=device, non_blocking=nb)
            else:
                idx_dev = idx_cpu.to(device=device)
                obs_b = obs_all[idx_dev]
                prop_b = None
                act_b = act_all[idx_dev]
                goal_b = goal_all[idx_dev]
                gprop_b = None
                vm_b = vm_all[idx_dev]
                cm_b = cm_all[idx_dev]
            em_b = em_cpu.to(device=device, non_blocking=nb) if em_cpu is not None else None

            # Keep detach_encoder_to_rings=False across ALL recurrent arms so recurrent memory
            # actively participates in representation learning on both Partial-State & Memory-V4!
            loss, metrics = model.compute_online_window_loss(
                obs_b,
                act_b,
                goal_b,
                proprio_seq=prop_b,
                goal_proprio=gprop_b,
                valid_mask=vm_b,
                control_mask=cm_b,
                erasure_mask=em_b,
                detach_encoder_to_rings=False,
            )
            (loss / float(grad_accum)).backward()
            last_metrics = metrics
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe.p1_grad_clip))
        opt.step()
        sched.step()

    model.eval()
    return {
        "train_wall_s": float(time.perf_counter() - t0),
        "final_loss_total": float(last_metrics.get("loss_total", 0.0)),
        "final_loss_pred": float(last_metrics.get("loss_pred", 0.0)),
        "final_loss_beh": float(last_metrics.get("loss_beh", 0.0)),
    }


# ---------------------------------------------------------------------------
# Phase-2 Continual Adaptation: Unprotected vs Arm E (+OGD) vs Arm F (+Grow-Ring)
# ---------------------------------------------------------------------------


def _adapt_phase2_unprotected(
    model: MQRJEPAGrowWorldModel,
    p2_windows: Sequence[OnlineWindowBatch],
    recipe: SuiteRecipe,
    device: torch.device,
) -> Dict[str, float]:
    """Standard unprotected continual online updates (NO OGD, NO anchors, NO dynamic growth)."""
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(recipe.p2_unprot_lr), weight_decay=float(recipe.p1_weight_decay)
    )
    t0 = time.perf_counter()
    total_steps = 0
    last_loss = 0.0
    for win in p2_windows:
        w = win.to(device, torch.float32, obs_mode=recipe.obs_mode)
        for _ in range(int(recipe.p2_steps_per_window)):
            opt.zero_grad()
            loss, _ = model.compute_online_window_loss(
                w.obs_seq,
                w.act_seq,
                w.goal_obs,
                proprio_seq=w.proprio_seq,
                goal_proprio=w.goal_proprio,
                target_act_seq=w.target_act_seq,
                valid_mask=w.valid_mask,
                control_mask=w.control_mask,
                detach_encoder_to_rings=False,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe.p1_grad_clip))
            opt.step()
            last_loss = float(loss.detach().item())
            total_steps += 1
    model.eval()
    return {
        "adapt_wall_ms": float((time.perf_counter() - t0) * 1000.0),
        "adapt_steps": float(total_steps),
        "adapt_final_loss": last_loss,
        "ogd_max_abs_inner_product": 0.0,
        "zero_disruption_max_diff": 0.0,
        "growth_admitted": 0.0,
        "candidate_utility": 0.0,
    }


def _make_old_anchor_score_fn(
    anchor_win: OnlineWindowBatch,
    device: torch.device,
    obs_mode: str = "state",
) -> Callable[[MQRJEPAGrowWorldModel], float]:
    """Fast differentiable-free proxy behavioral retention score in (0, 1] on Phase-1 anchor batch."""
    w = anchor_win.to(device, torch.float32, obs_mode=obs_mode)

    @torch.no_grad()
    def _score(m: MQRJEPAGrowWorldModel) -> float:
        was_tr = m.training
        m.eval()
        loss, metrics = m.compute_online_window_loss(
            w.obs_seq,
            w.act_seq,
            w.goal_obs,
            proprio_seq=w.proprio_seq,
            goal_proprio=w.goal_proprio,
            target_act_seq=w.target_act_seq,
            valid_mask=w.valid_mask,
            control_mask=w.control_mask,
            w_sadl=0.0,
            detach_encoder_to_rings=False,
        )
        if was_tr:
            m.train()
        beh = float(metrics.get("loss_beh", float(loss.item())))
        return float(math.exp(-beh))

    return _score


def _adapt_phase2_online_ogd(
    model: MQRJEPAGrowWorldModel,
    p1_anchor_windows: Sequence[OnlineWindowBatch],
    p2_windows: Sequence[OnlineWindowBatch],
    recipe: SuiteRecipe,
    device: torch.device,
) -> Tuple[Dict[str, float], OnlineJEPAWindowLearner]:
    """Shared E/F/G4 update. Topology is the only difference in the optimization recipe."""
    model.to(device)
    t0 = time.perf_counter()
    ogd_cfg = OnlineLearnerConfig(
        lr=float(recipe.p2_ogd_lr),
        ring_proj_lr_ratio=1.2,
        ring_gate_lr_ratio=0.6,
        ring_write_lr_ratio=0.5,
        ring_rot_lr_ratio=0.25,
        predictor_lr_ratio=0.4,
        action_lr_ratio=0.4,
        backbone_lr_ratio=float(recipe.p2_backbone_lr_ratio),
        l_pred=float(recipe.w_pred),
        l_sadl=0.40,
        l_old=0.75,
        l_beh=float(recipe.w_goal_act),
        l_local_act=float(recipe.w_local_act),
        l_gate=float(recipe.w_gate_reg),
        n_steps=int(recipe.p2_steps_per_window),
        ogd_mode="per_group",
        use_ogd=True,
        use_halfspaces=True,
        use_trust_region=True,
        old_score_tolerance=0.02,
        max_update_norm=0.15,
        ogd_max_rank=16,
    )
    learner = OnlineJEPAWindowLearner(model, ogd_cfg)
    old_eval_fn = _make_old_anchor_score_fn(p1_anchor_windows[0], device, obs_mode=recipe.obs_mode)
    learner.consolidate_anchors(
        list(p1_anchor_windows),
        old_eval_fn=old_eval_fn,
        scope="full_with_backbone",
        record_ogd=True,
        separate_pred_beh_ogd=True,
    )

    max_ip = 0.0
    total_accepted = 0
    total_rollbacks = 0
    for win in p2_windows:
        res = learner.update_window(
            win.to(device, torch.float32, obs_mode=recipe.obs_mode),
            scope="full_with_backbone",
            old_eval_fn=old_eval_fn,
            n_steps=int(recipe.p2_steps_per_window),
            remember_gradient=False,
        )
        max_ip = max(max_ip, float(res.get("ogd_max_abs_inner_product", 0.0)))
        total_accepted += int(res.get("steps_accepted", 0))
        if bool(res.get("rolled_back", False)):
            total_rollbacks += 1

    model.eval()
    return {
        "adapt_wall_ms": float((time.perf_counter() - t0) * 1000.0),
        "adapt_steps": float(total_accepted),
        "requested_steps": float(len(p2_windows) * recipe.p2_steps_per_window),
        "adapt_rollbacks": float(total_rollbacks),
        "ogd_max_abs_inner_product": max_ip,
        "ogd_basis_ortho_err": float(learner.ogd.basis_orthogonality_error()),
        "zero_disruption_max_diff": 0.0,
        "growth_admitted": 0.0,
        "candidate_utility": 0.0,
    }, learner


@torch.no_grad()
def _verify_zero_disruption_growth(
    model: MQRJEPAGrowWorldModel,
    probe_win: OnlineWindowBatch,
    device: torch.device,
    *,
    seed: int,
) -> Tuple[int, float]:
    """Call ``model.grow_ring(init_b_scale=0.0)`` and certify bit-exact 0.0 disruption on (m_t, P_phi, act)."""
    was_tr = model.training
    model.eval()
    w = probe_win.to(device, torch.float32, obs_mode=model.cfg.obs_mode)
    obs = w.obs_seq[:4]
    act = w.act_seq[:4]
    prop = w.proprio_seq[:4] if w.proprio_seq is not None else None
    goal = w.goal_obs[:4]
    gprop = w.goal_proprio[:4] if w.goal_proprio is not None else None
    t_act = int(act.shape[1])

    roll_before = model.forward_sequence(obs, act, proprio_seq=prop)
    _, zg_before = model.encode(goal, gprop, update_bn=False)
    z0_b = roll_before["z_seq"][:, 0]
    m0_b = roll_before["m_seq"][:, 0]
    hd0_b = roll_before["h_dyn_seq"][:, 0]
    a0_b = act[:, 0] if t_act > 0 else torch.zeros(obs.shape[0], model.cfg.action_dim, device=device)
    pred_before = model.predict_next(z0_b, m0_b, a0_b)
    act_before = model.act_direct(z0_b, m0_b, hd0_b, zg_before, torch.zeros_like(a0_b))

    new_idx = model.grow_ring(init_b_scale=0.0, name=f"ring_{model.n_rings}_grown", seed=int(seed) + 909)

    roll_after = model.forward_sequence(obs, act, proprio_seq=prop)
    _, zg_after = model.encode(goal, gprop, update_bn=False)
    z0_a = roll_after["z_seq"][:, 0]
    m0_a = roll_after["m_seq"][:, 0]
    hd0_a = roll_after["h_dyn_seq"][:, 0]
    pred_after = model.predict_next(z0_a, m0_a, a0_b)
    act_after = model.act_direct(z0_a, m0_a, hd0_a, zg_after, torch.zeros_like(a0_b))

    max_diff = max(
        float((roll_after["m_seq"] - roll_before["m_seq"]).abs().max().item()),
        float((pred_after - pred_before).abs().max().item()),
        float((act_after - act_before).abs().max().item()),
    )
    if was_tr:
        model.train()
    return int(new_idx), max_diff


def _adapt_phase2_dynamic_grow_ring(
    model: MQRJEPAGrowWorldModel,
    p1_anchor_windows: Sequence[OnlineWindowBatch],
    p2_windows: Sequence[OnlineWindowBatch],
    recipe: SuiteRecipe,
    device: torch.device,
    *,
    seed: int,
    validation: OnlineWindowBatch,
    reference: Dict[str, Any],
    ref_e_new_score: float,
    ref_e_adapt_ms: float,
) -> Dict[str, float]:
    """Trial a new ring with the E recipe. Reject to E, preserving its online learning."""
    t0 = time.perf_counter()
    old_eval = _make_old_anchor_score_fn(p1_anchor_windows[0], device, obs_mode=recipe.obs_mode)
    new_eval = _make_old_anchor_score_fn(validation, device, obs_mode=recipe.obs_mode)
    old_ref = old_eval(model)
    base_bytes, base_params = model.resident_bytes(), model.parameter_count()
    new_idx, diff = _verify_zero_disruption_growth(model, p1_anchor_windows[0], device, seed=seed)
    if diff != 0.0:
        raise RuntimeError(f"Ring insertion changed predictions by {diff}")
    _seed_everything(seed + 715, device)
    info, learner = _adapt_phase2_online_ogd(model, p1_anchor_windows, p2_windows, recipe, device)
    added = model.resident_bytes() - base_bytes
    new_after, old_after = new_eval(model), old_eval(model)
    gain = new_after - ref_e_new_score
    weights = AdmissionUtilityWeights(old_tolerance=learner.cfg.old_score_tolerance)
    utility, feasible = compute_candidate_utility(
        operation="grow_ring", d_r_new=gain, r_old=old_after, r_old_ref=old_ref,
        feasible=info["adapt_steps"] > 0, c_compute=max(0.0, info["adapt_wall_ms"] - ref_e_adapt_ms) / 1000.0,
        c_memory=added / 1024.0, c_feedback=0.0, weights=weights,
    )
    admitted = feasible and math.isfinite(utility) and utility > 0 and gain >= weights.min_new_gain
    # Check whether the new ring contributes beyond changes in the shared backbone.
    model.sleep_ring(new_idx)
    try:
        disabled_score = new_eval(model)
    finally:
        model.wake_ring(new_idx)
    restored = new_eval(model)
    admitted = admitted and new_after > disabled_score
    if restored != new_after:
        raise RuntimeError("Reactivating the candidate did not restore its validation score")
    info.update({
        "zero_disruption_max_diff": diff, "growth_admitted": float(admitted),
        "reverted_to_e": float(not admitted),
        "candidate_utility": utility, "candidate_added_params": float(model.parameter_count() - base_params),
        "candidate_added_bytes": float(added), "proxy_old_before": old_ref,
        "proxy_old_after": old_after, "proxy_new_after": new_after, "proxy_new_vs_e": gain,
        "proxy_new_ring_off": disabled_score, "proxy_new_restored": restored,
        "proxy_ring_contribution": new_after - disabled_score,
        "projection_norm": float(model.ring_projections[new_idx].weight.detach().norm()),
    })
    if not admitted:
        model.restore_state(reference)
        model.eval()
    info.update({
        "added_params": float(model.parameter_count() - base_params),
        "added_runtime_bytes": float(model.resident_bytes() - base_bytes),
        "adapt_wall_ms": (time.perf_counter() - t0) * 1000.0,
    })
    return info


# ---------------------------------------------------------------------------
# Per-Seed Full 10-Arm Execution on One Suite
# ---------------------------------------------------------------------------


def _eval_closed_loop(
    model: MQRJEPAGrowWorldModel,
    env: PushCubeV4Env,
    episodes: Sequence[ContactEpisodeV4],
    *,
    seed: int,
) -> Dict[str, float]:
    """Live MuJoCo 3.3.7 closed-loop evaluation returning collision-free success & collision rate."""
    model.eval()
    succs, raw_r, colls, first_ok, dists = [], [], [], [], []
    is_vis = model.cfg.obs_mode == "visual"
    for i, ep in enumerate(episodes):
        if is_vis:
            goal_obs = ep.goal_rgb
            goal_prop = ep.proprio_seq[-1] if ep.proprio_seq is not None else None
            pre_obs = ep.rgb_seq if (ep.rgb_seq is not None and len(ep.rgb_seq) > 1) else None
            pre_prop = ep.proprio_seq if pre_obs is not None else None
            pre_act = ep.hist_actions if pre_obs is not None else None
        else:
            goal_obs = ep.goal_obs
            goal_prop = None
            pre_obs = ep.obs_seq if (ep.obs_seq is not None and len(ep.obs_seq) > 1) else None
            pre_prop = None
            pre_act = ep.hist_actions if pre_obs is not None else None

        pol = model.make_live_closed_loop_policy(
            goal_obs,
            goal_proprio=goal_prop,
            mode="direct",
            seed=int(seed) + i * 31,
            pre_obs_seq=pre_obs,
            pre_proprio_seq=pre_prop,
            pre_act_seq=pre_act,
        )
        roll = env.rollout_policy(ep, pol)
        succs.append(float(bool(roll.get("success", False))))
        raw_r.append(float(bool(roll.get("raw_reached", False))))
        colls.append(float(bool(roll.get("collided", False))))
        first_ok.append(float(bool(roll.get("first_action_correct", False))))
        dists.append(float(roll.get("final_dist", 0.0)))

    return {
        "cf_success": float(np.mean(succs)) if succs else 0.0,
        "raw_reached": float(np.mean(raw_r)) if raw_r else 0.0,
        "collision_rate": float(np.mean(colls)) if colls else 0.0,
        "first_action_acc": float(np.mean(first_ok)) if first_ok else 0.0,
        "mean_final_dist": float(np.mean(dists)) if dists else 0.0,
    }


def run_suite_seed(
    suite_name: str,
    seed: int,
    *,
    smoke: bool = False,
    device_str: str = "cpu",
    balanced_base: bool = False,
) -> Dict[str, Any]:
    """Run ALL 10 causal ablation arms for a single (suite, seed) with bit-exact shared init & data."""
    t_seed0 = time.perf_counter()
    recipe = get_suite_recipe(suite_name, smoke=smoke, balanced_base=balanced_base)
    device = torch.device(device_str)
    _seed_everything(seed, device)

    # 1) Generate strictly deduplicated Phase-1 (old) and Phase-2 (new/shifted) datasets
    p1_cfg = PushCubeV4Config(
        obs_protocol=recipe.obs_protocol,
        mode=recipe.mode,
        shift_name=recipe.p1_shift,
        event_window=recipe.event_window,
        delay=recipe.delay,
        task_id=recipe.p1_task_id,
        memory_rule=recipe.memory_rule,
        max_steps=recipe.max_env_steps,
    )
    p2_cfg = PushCubeV4Config(
        obs_protocol=recipe.obs_protocol,
        mode=recipe.mode,
        shift_name=recipe.p2_shift,
        event_window=recipe.event_window,
        delay=recipe.delay,
        task_id=recipe.p2_task_id,
        memory_rule=recipe.memory_rule,
        max_steps=recipe.max_env_steps,
    )

    p1_train = generate_pushcube_v4_dataset(seed * 100 + 1, recipe.n_train_p1, p1_cfg)
    p1_eval = generate_pushcube_v4_dataset(seed * 100 + 2, recipe.n_eval_old, p1_cfg)
    p2_adapt = generate_pushcube_v4_dataset(seed * 100 + 3, recipe.n_adapt_p2, p2_cfg)
    p2_eval = generate_pushcube_v4_dataset(seed * 100 + 4, recipe.n_eval_new, p2_cfg)

    p1_audit = audit_v4_dataset_integrity(p1_train, p1_eval)
    p2_audit = audit_v4_dataset_integrity(p2_adapt, p2_eval)
    assert p1_audit["exact_overlap"] == 0 and p2_audit["exact_overlap"] == 0, "Dataset overlap detected!"

    env_p1 = PushCubeV4Env(p1_cfg)
    env_p2 = PushCubeV4Env(p2_cfg)

    # Hand-coded causal Key-Indexed Latch diagnostic (reported openly per #287 / P0-3: certifies that
    # the memory suites test learnability of LEARNED memory, NOT unsaturable memory; ~1.0 by design).
    latch_diag: Dict[str, float] = {}
    if recipe.mode == "memory_v4":
        is_rgb_suite = recipe.obs_mode == "visual"
        l_old = eval_key_indexed_latch_baseline(p1_eval, is_rgb=is_rgb_suite)
        l_new = eval_key_indexed_latch_baseline(p2_eval, is_rgb=is_rgb_suite)
        latch_diag = {
            "key_indexed_latch_acc_old": float(l_old["key_indexed_latch_acc"]),
            "key_indexed_latch_acc_new": float(l_new["key_indexed_latch_acc"]),
            "key_indexed_all_keys_detected_old": float(l_old["all_keys_detected"]),
            "expert_reached_old": float(np.mean([float(e.meta.get("expert_reached", 0.0)) for e in p1_eval])),
            "expert_reached_new": float(np.mean([float(e.meta.get("expert_reached", 0.0)) for e in p2_eval])),
        }
    else:
        latch_diag = {
            "expert_reached_old": float(np.mean([float(e.meta.get("expert_reached", 0.0)) for e in p1_eval])),
            "expert_reached_new": float(np.mean([float(e.meta.get("expert_reached", 0.0)) for e in p2_eval])),
        }

    # Mixed (Phase-1 + Phase-2) probe episodes for hidden-regime linear history decodability
    # on PushCube-Partial; for memory_v4, probe directly decodes multi-event delayed-query regime!
    if recipe.mode == "markov":
        probe_eps = list(p1_eval) + list(p2_eval)
        probe_labels: Optional[List[int]] = [0] * len(p1_eval) + [1] * len(p2_eval)
    else:
        probe_eps = list(p1_eval) + list(p2_eval)
        probe_labels = None

    # Collate Phase-1 training batch & build ONE IDENTICAL minibatch/erasure schedule
    p1_batch = _collate_suite_episodes(p1_train, recipe, device)
    t_len_p1 = int(p1_batch["obs_all"].shape[1])
    idx_sched, er_sched = _build_shared_train_schedule(len(p1_train), t_len_p1, recipe, seed)

    # Build Phase-1 anchor windows (for OGD arms E & F) and Phase-2 online adaptation windows (shared by ALL 10!)
    n_anc = min(len(p1_train), max(recipe.p2_window_size, recipe.p2_window_size * 2))
    p1_anchor_wins = [
        _episodes_to_online_window(
            p1_train[i : i + recipe.p2_window_size], recipe, device, include_behavior_targets=True
        )
        for i in range(0, n_anc, recipe.p2_window_size)
    ]
    p2_windows = [
        _episodes_to_online_window(
            p2_adapt[i : i + recipe.p2_window_size], recipe, device, include_behavior_targets=True
        )
        for i in range(0, len(p2_adapt), recipe.p2_window_size)
    ]

    # 2) Build ONE IDENTICAL initial core template (encoder, projector, predictor, action_operator)
    _seed_everything(seed + 5000, device)
    template_cfg = _make_base_cfg(recipe, use_ring=True, use_sadl=True, initial_rings=1)
    template_model = MQRJEPAGrowWorldModel(template_cfg).to(device)
    ring_bank_params = _count_ring_bank_params(template_model)
    gru_hdim = _match_recurrent_hidden_dim(
        "gru", latent_dim=recipe.latent_dim, mem_dim=recipe.mem_dim,
        action_dim=recipe.action_dim, target_params=ring_bank_params,
    )
    lstm_hdim = _match_recurrent_hidden_dim(
        "lstm", latent_dim=recipe.latent_dim, mem_dim=recipe.mem_dim,
        action_dim=recipe.action_dim, target_params=ring_bank_params,
    )

    def _build_arm_model(arm: str) -> MQRJEPAGrowWorldModel:
        _seed_everything(seed + 7000, device)
        if arm == "A_pure_jepa":
            m = MQRJEPAGrowWorldModel(_make_base_cfg(recipe, use_ring=False, use_sadl=False))
        elif arm == "B_jepa_official_sadl":
            m = MQRJEPAGrowWorldModel(_make_base_cfg(recipe, use_ring=False, use_sadl=True))
        elif arm == "C_jepa_mqr":
            m = MQRJEPAGrowWorldModel(_make_base_cfg(recipe, use_ring=True, use_sadl=False, initial_rings=1))
        elif arm == "D_jepa_sadl_mqr":
            m = MQRJEPAGrowWorldModel(_make_base_cfg(recipe, use_ring=True, use_sadl=True, initial_rings=1))
        elif arm == "G1_matched_gru_sadl":
            m = Exp1RecurrentParityWorldModel(
                _make_base_cfg(recipe, use_ring=True, use_sadl=True, initial_rings=1),
                recurrent_kind="gru",
                recurrent_hidden_dim=gru_hdim,
            )
        elif arm == "G2_matched_lstm_sadl":
            m = Exp1RecurrentParityWorldModel(
                _make_base_cfg(recipe, use_ring=True, use_sadl=True, initial_rings=1),
                recurrent_kind="lstm",
                recurrent_hidden_dim=lstm_hdim,
            )
        elif arm == "G3_matched_non_ortho_sadl":
            m = MQRJEPAGrowWorldModel(
                _make_base_cfg(recipe, use_ring=True, use_sadl=True, non_orthogonal=True, initial_rings=1)
            )
        elif arm == "G4_fixed_multiring_sadl":
            m = MQRJEPAGrowWorldModel(
                _make_base_cfg(
                    recipe, use_ring=True, use_sadl=True, initial_rings=2, init_extra_rings_nonzero=True
                )
            )
        else:
            raise ValueError(f"Unexpected Phase-1 build arm: {arm}")
        m.to(device)
        init_diff = _copy_shared_core_weights(template_model, m)
        assert init_diff == 0.0, f"Shared core init mismatch on {arm}: {init_diff}"
        return m

    # Hold out the same last window for capacity selection. No update sees those episodes.
    if len(p2_windows) < 2:
        raise ValueError("Need separate update and validation windows")
    validation = p2_windows.pop()
    e_snapshot = None

    # 3) Run ALL 10 arms (E & F clone exact Phase-1 trained checkpoint of D!)
    arm_results: Dict[str, Dict[str, Any]] = {}
    d_p1_snapshot: Optional[Dict[str, Any]] = None
    d_p1_health: Optional[Dict[str, float]] = None
    d_p1_old_cache: Optional[Dict[str, torch.Tensor]] = None
    d_p1_eval_cl: Optional[Dict[str, float]] = None
    e_proxy_new_score = 0.0
    param_counts: Dict[str, int] = {}

    for arm in EXP1_ARMS:
        t_arm0 = time.perf_counter()

        if arm in ("E_plus_online_ogd", "F_plus_dynamic_grow_ring"):
            # Strictly inherit D's EXACT trained Phase-1 checkpoint (zero Phase-1 noise!)
            assert d_p1_snapshot is not None and d_p1_health is not None
            assert d_p1_old_cache is not None and d_p1_eval_cl is not None
            model = _build_arm_model("D_jepa_sadl_mqr")
            model.restore_state(d_p1_snapshot)
            model.to(device)
            p1_train_info = {"train_wall_s": 0.0, "inherited_from": "D_jepa_sadl_mqr"}
            p1_health = copy.deepcopy(d_p1_health)
            p1_old_cache = d_p1_old_cache
            p1_cl = copy.deepcopy(d_p1_eval_cl)
        else:
            model = _build_arm_model(arm)
            base_cfg = model.cfg
            if recipe.balanced_base:
                # Match actor masks across architectures despite different initialization costs.
                _seed_everything(seed + 7001, device)
                model.cfg = replace(base_cfg, **BALANCED_BASE_KWARGS)
            p1_train_info = _train_phase1_shared(model, p1_batch, idx_sched, er_sched, recipe, device)
            model.cfg = base_cfg
            p1_health, _ = _measure_exp1_health(
                model, probe_eps, recipe, device, seed=seed + 11, regime_labels=probe_labels
            )
            _, p1_old_cache = _measure_exp1_health(
                model, p1_eval, recipe, device, seed=seed + 13, n_shuffles=16
            )
            p1_cl = _eval_closed_loop(model, env_p1, p1_eval, seed=seed + 101)
            if arm == "D_jepa_sadl_mqr":
                d_p1_snapshot = model.snapshot_state()
                d_p1_health = copy.deepcopy(p1_health)
                d_p1_old_cache = {k: v.clone() for k, v in p1_old_cache.items()}
                d_p1_eval_cl = copy.deepcopy(p1_cl)

        # Phase 2: E, F and G4 share the identical loss, budget, seed and backbone scope.
        _seed_everything(seed + 715, device)
        if arm in ("E_plus_online_ogd", "G4_fixed_multiring_sadl"):
            p2_info, _ = _adapt_phase2_online_ogd(model, p1_anchor_wins, p2_windows, recipe, device)
            if arm == "E_plus_online_ogd":
                e_snapshot = model.snapshot_state()
                e_adapt_ms = p2_info["adapt_wall_ms"]
                e_proxy_new_score = _make_old_anchor_score_fn(validation, device, obs_mode=recipe.obs_mode)(model)
        elif arm == "F_plus_dynamic_grow_ring":
            assert e_snapshot is not None
            p2_info = _adapt_phase2_dynamic_grow_ring(
                model, p1_anchor_wins, p2_windows, recipe, device, seed=seed,
                validation=validation, reference=e_snapshot, ref_e_new_score=e_proxy_new_score,
                ref_e_adapt_ms=e_adapt_ms,
            )
        else:
            p2_info = _adapt_phase2_unprotected(model, p2_windows, recipe, device)

        # Post-Phase-2 Representation Health, Drift, and Closed-Loop Evaluation
        p2_health, _ = _measure_exp1_health(
            model, probe_eps, recipe, device, seed=seed + 23, regime_labels=probe_labels
        )
        _, p2_old_cache = _measure_exp1_health(
            model, p1_eval, recipe, device, seed=seed + 29, n_shuffles=16
        )
        drift = _compute_representation_drift(p1_old_cache, p2_old_cache)

        p2_old_cl = _eval_closed_loop(model, env_p1, p1_eval, seed=seed + 201)
        p2_new_cl = _eval_closed_loop(model, env_p2, p2_eval, seed=seed + 301)

        if arm == "F_plus_dynamic_grow_ring" and p2_info["growth_admitted"]:
            idx = model.n_rings - 1
            model.sleep_ring(idx)
            try:
                off = _eval_closed_loop(model, env_p2, p2_eval, seed=seed + 301)
            finally:
                model.wake_ring(idx)
            restored = _eval_closed_loop(model, env_p2, p2_eval, seed=seed + 301)
            p2_info["cf_new_ring_off"] = off["cf_success"]
            p2_info["cf_new_ring_restored"] = restored["cf_success"]
            p2_info["cf_ring_contribution"] = p2_new_cl["cf_success"] - off["cf_success"]
            if p2_new_cl["cf_success"] != restored["cf_success"]:
                raise RuntimeError("Closed-loop success did not recover after restoring the ring")

        raw_old_drop = float(p1_cl["cf_success"] - p2_old_cl["cf_success"])
        mean_post_cf = 0.5 * (float(p2_old_cl["cf_success"]) + float(p2_new_cl["cf_success"]))
        mean_post_coll = 0.5 * (float(p2_old_cl["collision_rate"]) + float(p2_new_cl["collision_rate"]))
        param_counts[arm] = int(model.parameter_count())

        # Flat scalar metrics dict (every scalar becomes a `per_seed` entry in final JSON!)
        metrics_flat: Dict[str, float] = {
            # 1) eff_rank(H, Z) + SADL supply/transmission
            "eff_rank_H_phase1": float(p1_health["eff_rank_H"]),
            "eff_rank_Z_phase1": float(p1_health["eff_rank_Z"]),
            "eff_rank_H": float(p2_health["eff_rank_H"]),
            "eff_rank_Z": float(p2_health["eff_rank_Z"]),
            "exc_H": float(p2_health["exc_H"]),
            "exc_Z": float(p2_health["exc_Z"]),
            "transmission_HZ": float(p2_health["transmission_HZ"]),
            "tr_excess": float(p2_health["tr_excess"]),
            "tr_excess_phase1": float(p1_health["tr_excess"]),
            # 2) eff_rank(h_ring, m_t)
            "eff_rank_h_ring_phase1": float(p1_health["eff_rank_h_ring"]),
            "eff_rank_m_t_phase1": float(p1_health["eff_rank_m_t"]),
            "eff_rank_h_ring": float(p2_health["eff_rank_h_ring"]),
            "eff_rank_m_t": float(p2_health["eff_rank_m_t"]),
            # 3) Linear history decodability
            "linear_history_decodability_phase1": float(p1_health["linear_history_decodability"]),
            "linear_history_decodability": float(p2_health["linear_history_decodability"]),
            "linear_history_decodability_m_t": float(p2_health["linear_history_decodability_m_t"]),
            "linear_history_decodability_h_ring": float(p2_health["linear_history_decodability_h_ring"]),
            # 4) Collapse seed indicator (mean over seeds = collapse_seed_fraction!)
            "collapse_seed_phase1": float(p1_health["collapse_seed"]),
            "collapse_seed": float(p2_health["collapse_seed"]),
            "collapse_strict_seed": float(p2_health["collapse_strict_seed"]),
            "collapse_z_low_rank": float(p2_health["collapse_z_low_rank"]),
            "collapse_h_low_rank": float(p2_health["collapse_h_low_rank"]),
            "collapse_tr_broken": float(p2_health["collapse_tr_broken"]),
            # 5) Continual representation drift (lower = better retention!)
            "continual_drift_Z_rel_l2": float(drift["drift_Z_rel_l2"]),
            "continual_drift_H_rel_l2": float(drift["drift_H_rel_l2"]),
            "continual_drift_m_rel_l2": float(drift["drift_m_rel_l2"]),
            "continual_drift_Z_cosine": float(drift["drift_Z_cosine"]),
            "raw_old_success_drop": raw_old_drop,
            # 6) Collision-free closed-loop success
            "phase1_cf_success": float(p1_cl["cf_success"]),
            "post_phase2_old_cf_success": float(p2_old_cl["cf_success"]),
            "post_phase2_new_cf_success": float(p2_new_cl["cf_success"]),
            "cf_closed_loop_success": mean_post_cf,
            "collision_rate": mean_post_coll,
            "phase1_first_action_acc": float(p1_cl["first_action_acc"]),
            "post_phase2_old_first_action_acc": float(p2_old_cl["first_action_acc"]),
            "post_phase2_new_first_action_acc": float(p2_new_cl["first_action_acc"]),
            # Structural & cost telemetry
            "max_ortho_err": float(p2_health["max_ortho_err"]),
            "n_active_rings": float(p2_health["n_active_rings"]),
            "total_params": float(p2_health["total_params"]),
            "total_runtime_bytes": float(p2_health["total_runtime_bytes"]),
            "adapt_wall_ms": float(p2_info.get("adapt_wall_ms", 0.0)),
            "ogd_max_abs_inner_product": float(p2_info.get("ogd_max_abs_inner_product", 0.0)),
            "zero_disruption_max_diff": float(p2_info.get("zero_disruption_max_diff", 0.0)),
            "growth_admitted": float(p2_info.get("growth_admitted", 0.0)),
            "candidate_utility": float(p2_info.get("candidate_utility", 0.0)),
            "proxy_ring_contribution": float(p2_info.get("proxy_ring_contribution", 0.0)),
            "cf_ring_measured": float("cf_ring_contribution" in p2_info),
            "cf_ring_contribution": float(p2_info.get("cf_ring_contribution", 0.0)),
            "arm_wall_s": float(time.perf_counter() - t_arm0),
        }

        arm_results[arm] = {
            "metrics": metrics_flat,
            "phase1_train": p1_train_info,
            "phase2_adapt": p2_info,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Verify strict parameter-budget parity: GRU, LSTM, Non-Ortho, and Fixed-Multi-Ring >= D!
    d_params = param_counts["D_jepa_sadl_mqr"]
    param_parity_checks = {
        k: {
            "params": int(param_counts[k]),
            "mqr_1ring_params": int(d_params),
            "ge_mqr": bool(param_counts[k] >= d_params),
        }
        for k in (
            "G1_matched_gru_sadl",
            "G2_matched_lstm_sadl",
            "G3_matched_non_ortho_sadl",
            "G4_fixed_multiring_sadl",
        )
    }
    for k, chk in param_parity_checks.items():
        assert chk["ge_mqr"], f"Param budget mismatch on {k}: {chk}"

    if device.type == "cuda":
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    else:
        peak_vram_mb = 0.0

    return {
        "suite": suite_name,
        "seed": int(seed),
        "device": str(device),
        "smoke": bool(smoke),
        "recipe_hash": recipe.recipe_hash(),
        "n_update_windows": len(p2_windows),
        "n_validation_episodes": validation.batch_size,
        "dataset_audit": {"phase1": p1_audit, "phase2": p2_audit},
        "memory_rule": recipe.memory_rule,
        "suite_diagnostics": latch_diag,
        "param_parity": param_parity_checks,
        "gru_hidden_dim": int(gru_hdim),
        "lstm_hidden_dim": int(lstm_hdim),
        "init_backbone_max_diff": 0.0,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": float(time.perf_counter() - t_seed0),
        "arms": arm_results,
    }


# ---------------------------------------------------------------------------
# Aggregation: Exact Per-Seed Persistence, 2^N Sign-Flip & Holm-Bonferroni
# ---------------------------------------------------------------------------


def _scalar_per_seed_summary(vals_by_seed: Mapping[int, float], *, boot_seed: int = 2026) -> Dict[str, Any]:
    seeds = sorted(int(s) for s in vals_by_seed.keys())
    per_seed = {str(s): float(vals_by_seed[s]) for s in seeds}
    arr = np.asarray([float(vals_by_seed[s]) for s in seeds], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_seeds": 0, "per_seed": {}}
    if n > 1:
        rng = np.random.default_rng(int(boot_seed))
        idx = rng.integers(0, n, size=(10000, n))
        bm = arr[idx].mean(axis=1)
        lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
        sd = float(np.std(arr, ddof=1))
    else:
        lo = hi = float(arr[0])
        sd = 0.0
    return {
        "mean": float(np.mean(arr)),
        "std": sd,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_seeds": n,
        "per_seed": per_seed,
    }


KEY_METRICS_FOR_PAIRWISE: Tuple[str, ...] = (
    "eff_rank_H",
    "eff_rank_Z",
    "eff_rank_h_ring",
    "eff_rank_m_t",
    "linear_history_decodability",
    "collapse_seed",
    "continual_drift_Z_rel_l2",
    "raw_old_success_drop",
    "phase1_cf_success",
    "post_phase2_old_cf_success",
    "post_phase2_new_cf_success",
    "cf_closed_loop_success",
    "collision_rate",
)


def aggregate_suite_results(seed_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-seed dicts into exact per-seed summaries + 2^N sign-flip + Holm-Bonferroni."""
    if not seed_records:
        return {}
    sorted_recs = sorted(seed_records, key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in sorted_recs]
    suite_name = str(sorted_recs[0]["suite"])

    # Collect metric -> arm -> seed -> float
    all_metric_names = sorted(sorted_recs[0]["arms"][EXP1_ARMS[0]]["metrics"].keys())
    per_arm_summary: Dict[str, Dict[str, Any]] = {}
    arm_metric_by_seed: Dict[str, Dict[str, Dict[int, float]]] = {a: {} for a in EXP1_ARMS}

    for arm in EXP1_ARMS:
        per_arm_summary[arm] = {
            "label": EXP1_ARM_LABELS[arm],
            "metrics": {},
        }
        for mname in all_metric_names:
            by_seed = {int(r["seed"]): float(r["arms"][arm]["metrics"][mname]) for r in sorted_recs}
            arm_metric_by_seed[arm][mname] = by_seed
            per_arm_summary[arm]["metrics"][mname] = _scalar_per_seed_summary(by_seed)

    # Exact 2^N paired sign-flip + step-down Holm-Bonferroni across all pre-registered causal pairs
    pairwise_stats: Dict[str, Dict[str, Any]] = {}
    for mname in KEY_METRICS_FOR_PAIRWISE:
        comp_block: Dict[str, Any] = {}
        p1_map: Dict[str, float] = {}
        p2_map: Dict[str, float] = {}
        for comp_key, arm_a, arm_b in CAUSAL_COMPARISON_PAIRS:
            va = [arm_metric_by_seed[arm_a][mname][s] for s in seeds]
            vb = [arm_metric_by_seed[arm_b][mname][s] for s in seeds]
            diffs = [a - b for a, b in zip(va, vb)]
            st = exact_seed_clustered_stats(diffs, boot_seed=2026)
            st["arm_a"] = arm_a
            st["arm_b"] = arm_b
            st["mean_a"] = float(np.mean(va))
            st["mean_b"] = float(np.mean(vb))
            st["per_seed_diff"] = {str(s): float(d) for s, d in zip(seeds, diffs)}
            comp_block[comp_key] = st
            p1_map[comp_key] = float(st["p_one_sided"])
            p2_map[comp_key] = float(st["p_two_sided"])

        ph1 = holm_bonferroni_adjust(p1_map)
        ph2 = holm_bonferroni_adjust(p2_map)
        for comp_key in comp_block:
            comp_block[comp_key]["p_holm_one_sided"] = float(ph1[comp_key])
            comp_block[comp_key]["p_holm_two_sided"] = float(ph2[comp_key])
        pairwise_stats[mname] = comp_block

    # Global invariance & audit summary
    max_init_diff = max(float(r.get("init_backbone_max_diff", 0.0)) for r in sorted_recs)
    max_zd_diff = max(
        float(r["arms"]["F_plus_dynamic_grow_ring"]["metrics"]["zero_disruption_max_diff"])
        for r in sorted_recs
    )
    max_vram = max(float(r.get("peak_vram_mb", 0.0)) for r in sorted_recs)
    all_param_parity_ok = all(
        all(bool(v["ge_mqr"]) for v in r["param_parity"].values())
        for r in sorted_recs
    )

    diag_keys = sorted(sorted_recs[0].get("suite_diagnostics", {}).keys())
    suite_diag_summary = {
        k: _scalar_per_seed_summary({int(r["seed"]): float(r["suite_diagnostics"][k]) for r in sorted_recs})
        for k in diag_keys
    }

    return {
        "suite": suite_name,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "recipe_hash": str(sorted_recs[0]["recipe_hash"]),
        "init_backbone_max_diff": max_init_diff,
        "grow_ring_zero_disruption_max_diff": max_zd_diff,
        "all_param_parity_ge_mqr": bool(all_param_parity_ok),
        "peak_vram_mb": max_vram,
        "memory_rule": str(sorted_recs[0].get("memory_rule", "")),
        "suite_diagnostics": suite_diag_summary,
        "arms": per_arm_summary,
        "pairwise_comparisons": pairwise_stats,
    }


# ---------------------------------------------------------------------------
# Atomic Checkpointing & Isolated Subprocess Orchestration
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _run_isolated_job_subprocess(
    suite_name: str,
    seed: int,
    ckpt_file: Path,
    *,
    smoke: bool,
    physical_gpu: Optional[str],
    balanced_base: bool = False,
) -> Dict[str, Any]:
    """Run a single (suite, seed) inside an isolated child process (pinned GPU or CPU-only)."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["LP_NUM_THREADS"] = "8"
    env["MUJOCO_GL"] = "egl"
    env.setdefault("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
    if physical_gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu).replace("cuda:", "").strip()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        dev_arg = "cuda:0"
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        dev_arg = "cpu"

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single-job",
        "--suite",
        suite_name,
        "--seed",
        str(seed),
        "--device",
        dev_arg,
        "--ckpt-file",
        str(ckpt_file),
    ]
    if balanced_base:
        cmd.append("--balanced-base")
    if smoke:
        cmd.append("--smoke")

    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Isolated job failed ({suite_name} seed={seed} dev={dev_arg} gpu={physical_gpu}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    with ckpt_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def _print_compact_summary(report: Mapping[str, Any]) -> None:
    print("\n" + "=" * 100)
    print("EXPERIMENT 1: CAUSAL ANTI-COLLAPSE & REPRESENTATION HEALTH ABLATION (PHASE 4)")
    print("=" * 100)
    for suite_name, sdata in report.get("suites", {}).items():
        print(f"\n--- Suite: {suite_name} (N={sdata['n_seeds']} seeds, recipe={sdata['recipe_hash']}, "
              f"init_diff={sdata['init_backbone_max_diff']:.1e}, zd_diff={sdata['grow_ring_zero_disruption_max_diff']:.1e}) ---")
        hdr = (
            f"{'Arm':<27} | {'rH':>5} {'rZ':>5} | {'rRing':>5} {'rM':>5} | "
            f"{'HistD':>5} | {'Coll':>4} | {'DriftZ':>6} {'DropO':>6} | "
            f"{'P1':>5} {'Old':>5} {'New':>5} {'Mean':>5}"
        )
        print(hdr)
        print("-" * len(hdr))
        for arm in EXP1_ARMS:
            m = sdata["arms"][arm]["metrics"]
            print(
                f"{arm:<27} | "
                f"{m['eff_rank_H']['mean']:5.2f} {m['eff_rank_Z']['mean']:5.2f} | "
                f"{m['eff_rank_h_ring']['mean']:5.2f} {m['eff_rank_m_t']['mean']:5.2f} | "
                f"{m['linear_history_decodability']['mean']:5.3f} | "
                f"{m['collapse_seed']['mean']:4.2f} | "
                f"{m['continual_drift_Z_rel_l2']['mean']:6.3f} {m['raw_old_success_drop']['mean']:+6.3f} | "
                f"{m['phase1_cf_success']['mean']:5.3f} {m['post_phase2_old_cf_success']['mean']:5.3f} "
                f"{m['post_phase2_new_cf_success']['mean']:5.3f} {m['cf_closed_loop_success']['mean']:5.3f}"
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 1: Causal Anti-Collapse & Representation Health Ablation")
    parser.add_argument(
        "--suites",
        type=str,
        default=",".join(EXP1_SUITES),
        help="Comma-separated suites to run",
    )
    parser.add_argument("--seeds", type=str, default="", help="Optional explicit comma-separated seed list")
    parser.add_argument("--n-seeds", type=int, default=16, help="Number of independent seeds for state suites")
    parser.add_argument("--n-rgb-seeds", type=int, default=12, help="Number of independent seeds for RGB suite")
    parser.add_argument("--workers", type=int, default=12, help="Parallel CPU worker subprocesses for state suites")
    parser.add_argument("--rgb-gpu", type=str, default="0", help="Physical GPU id for isolated RGB subprocesses (empty=CPU)")
    parser.add_argument("--smoke", action="store_true", help="Fast 1-seed smoke verification across all 10 arms")
    parser.add_argument("--skip-gate", action="store_true", help="Skip repeating anti-shortcut gate (for fast smoke only)")
    parser.add_argument("--balanced-base", action="store_true", help="Apply the shared control-state recipe during source training only")
    parser.add_argument("--resume", action="store_true", help="Reuse completed atomic per-seed checkpoints")
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default="analysis/results/mqr_jepa_v4/exp1_anticollapse_ckpt",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="analysis/results/mqr_jepa_v4/exp1_anticollapse.json",
    )
    # Internal single-job mode
    parser.add_argument("--single-job", action="store_true")
    parser.add_argument("--suite", type=str, default="")
    parser.add_argument("--seed", type=int, default=7101)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--ckpt-file", type=str, default="")

    args = parser.parse_args(argv)

    if args.single_job:
        res = run_suite_seed(
            args.suite,
            int(args.seed),
            smoke=bool(args.smoke),
            device_str=str(args.device),
            balanced_base=args.balanced_base,
        )
        _atomic_write_json(Path(args.ckpt_file), res)
        print(f"[DONE] {args.suite} seed={args.seed} dev={args.device} elapsed={res['elapsed_s']:.1f}s "
              f"vram={res['peak_vram_mb']:.1f}MB", flush=True)
        return 0

    t_all0 = time.perf_counter()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s not in EXP1_SUITES:
            raise ValueError(f"Unknown suite {s!r}; expected subset of {EXP1_SUITES}")

    if args.seeds.strip():
        base_seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    elif args.smoke:
        base_seeds = [SMOKE_EXP1_SEED]
    else:
        base_seeds = [7201 + 2 * i for i in range(int(args.n_seeds))]

    rgb_seeds = base_seeds[:1] if args.smoke else base_seeds[: min(len(base_seeds), int(args.n_rgb_seeds))]
    ckpt_dir = Path(args.ckpt_dir)
    if args.smoke and args.ckpt_dir == "analysis/results/mqr_jepa_v4/exp1_anticollapse_ckpt":
        ckpt_dir = Path("analysis/results/mqr_jepa_v4/exp1_anticollapse_smoke_ckpt")
    out_path = Path(args.out)
    if args.smoke and args.out == "analysis/results/mqr_jepa_v4/exp1_anticollapse.json":
        out_path = Path("analysis/results/mqr_jepa_v4/exp1_anticollapse_smoke.json")
    if args.balanced_base:
        if args.ckpt_dir == "analysis/results/mqr_jepa_v4/exp1_anticollapse_ckpt":
            ckpt_dir = ckpt_dir.with_name(ckpt_dir.name + "_balanced")
        if args.out == "analysis/results/mqr_jepa_v4/exp1_anticollapse.json":
            out_path = out_path.with_name(out_path.stem + "_balanced.json")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Preserve the canonical gate even when a larger-sample diagnostic is available.
    if args.skip_gate and args.smoke:
        antishortcut_gate: Dict[str, Any] = {"skipped_for_smoke": True, "all_passed": None}
    else:
        print("[Exp1] Running canonical programmatic verify_v4_antishortcut_gate()...", flush=True)
        antishortcut_gate = verify_v4_antishortcut_gate(
            seeds=(9401, 9403, 9405, 9407),
            n_train=64,
            n_eval=64,
            max_shortcut_acc=0.55,
            check_rgb=("pushcube_rgb_multievent" in suites),
            check_arm3d=False,
            check_shifts=False,
        )
        if not antishortcut_gate["all_passed"]:
            raise RuntimeError(f"Anti-shortcut gate FAILED: {antishortcut_gate}")
        print(f"[Exp1] Anti-shortcut gate PASS (all_passed={antishortcut_gate['all_passed']})", flush=True)

    # 2) Dispatch State jobs (parallel CPU workers) and RGB jobs (1 isolated GPU subprocess at a time)
    state_suites = [s for s in suites if s != "pushcube_rgb_multievent"]
    rgb_enabled = "pushcube_rgb_multievent" in suites
    collected: Dict[str, List[Dict[str, Any]]] = {s: [] for s in suites}

    def _resume_record(cf: Path, suite: str, seed: int) -> Dict[str, Any]:
        rec = json.loads(cf.read_text(encoding="utf-8"))
        expected = get_suite_recipe(suite, smoke=args.smoke, balanced_base=args.balanced_base).recipe_hash()
        if (rec.get("recipe_hash"), rec.get("seed"), rec.get("suite")) != (expected, seed, suite):
            raise ValueError(f"Incompatible Exp1 checkpoint {cf}. Use a separate checkpoint directory.")
        return rec

    def _run_state_job(s_name: str, seed_i: int) -> Dict[str, Any]:
        cf = ckpt_dir / f"{s_name}_seed{seed_i}.json"
        if args.resume and cf.is_file():
            return _resume_record(cf, s_name, seed_i)
        return _run_isolated_job_subprocess(s_name, seed_i, cf, smoke=bool(args.smoke), balanced_base=args.balanced_base, physical_gpu=None)

    def _run_rgb_loop() -> List[Dict[str, Any]]:
        out_recs: List[Dict[str, Any]] = []
        gpu_id = args.rgb_gpu.strip() if args.rgb_gpu.strip() else None
        for seed_i in rgb_seeds:
            cf = ckpt_dir / f"pushcube_rgb_multievent_seed{seed_i}.json"
            if args.resume and cf.is_file():
                rec = _resume_record(cf, "pushcube_rgb_multievent", seed_i)
                print(f"[RESUME] pushcube_rgb_multievent seed={seed_i}", flush=True)
            else:
                rec = _run_isolated_job_subprocess(
                    "pushcube_rgb_multievent", seed_i, cf, smoke=bool(args.smoke), balanced_base=args.balanced_base, physical_gpu=gpu_id
                )
                print(
                    f"[DONE] pushcube_rgb_multievent seed={seed_i} "
                    f"elapsed={rec['elapsed_s']:.1f}s vram={rec['peak_vram_mb']:.1f}MB",
                    flush=True,
                )
            out_recs.append(rec)
        return out_recs

    # Launch state CPU pool AND single-GPU RGB worker concurrently!
    rgb_future: Optional[concurrent.futures.Future[List[Dict[str, Any]]]] = None
    rgb_exec: Optional[concurrent.futures.ThreadPoolExecutor] = None
    if rgb_enabled:
        rgb_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        rgb_future = rgb_exec.submit(_run_rgb_loop)

    if state_suites:
        state_jobs = [(s_name, sd) for s_name in state_suites for sd in base_seeds]
        max_w = max(1, min(int(args.workers), len(state_jobs)))
        print(f"[Exp1] Launching {len(state_jobs)} CPU state jobs across {max_w} workers...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
            fmap = {ex.submit(_run_state_job, s_name, sd): (s_name, sd) for s_name, sd in state_jobs}
            for fut in concurrent.futures.as_completed(fmap):
                s_name, sd = fmap[fut]
                rec = fut.result()
                collected[s_name].append(rec)
                print(f"[DONE] {s_name} seed={sd} elapsed={rec['elapsed_s']:.1f}s", flush=True)

    if rgb_future is not None:
        collected["pushcube_rgb_multievent"] = rgb_future.result()
    if rgb_exec is not None:
        rgb_exec.shutdown(wait=True)

    # 3) Aggregate exact per_seed summaries + 2^N sign-flip + Holm-Bonferroni stats
    suites_report: Dict[str, Any] = {}
    for s_name in suites:
        suites_report[s_name] = aggregate_suite_results(collected[s_name])

    report = {
        "experiment": "exp1_anticollapse_representation_health",
        "phase": "Phase 4 (MQR-JEPA-Grow)",
        "smoke": bool(args.smoke),
        "arms": list(EXP1_ARMS),
        "source_training_overrides": BALANCED_BASE_KWARGS if args.balanced_base else {},
        "arm_labels": dict(EXP1_ARM_LABELS),
        "collapse_criteria": {
            "primary_eff_rank_lt": COLLAPSE_ABS_RANK_THRESH,
            "primary_tr_excess_lt": COLLAPSE_TR_EXCESS_THRESH,
            "secondary_eff_rank_Z_ratio_lt": COLLAPSE_Z_RATIO_THRESH,
            "secondary_eff_rank_H_ratio_lt": COLLAPSE_H_RATIO_THRESH,
        },
        "antishortcut_gate": antishortcut_gate,
        "recipes": {s: asdict(get_suite_recipe(s, smoke=bool(args.smoke), balanced_base=args.balanced_base)) for s in suites},
        "suites": suites_report,
        "total_wall_s": float(time.perf_counter() - t_all0),
    }

    _atomic_write_json(out_path, report)
    _print_compact_summary(report)
    print(f"\n[Exp1] Saved strict RFC-8259 JSON -> {out_path} ({report['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
