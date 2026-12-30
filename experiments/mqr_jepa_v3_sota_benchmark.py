"""Phase 3 (Route 1) Strict-Parity Head-to-Head SOTA Embodied Robotics Benchmark v3.

Rigorous, un-handicapped, 100% strict-parity head-to-head comparison of Phase 3 Route 1
``MQR-JEPA-Zero-v3`` (``visual_zero.py`` + ``zero_fusion_v3.py`` + ``zero_adapt_v3.py`` +
``contact_lora.py`` + ``zero_continual.py``) against ALL state-of-the-art visual and
proprioceptive JEPA baselines across 4 comprehensive MuJoCo 3.3.7 robotics showdown suites:

- **Suite V1 — Direct ``64x64x3`` RGB Occluded Manipulation & Pixel-Space SADL Ablation**:
  - Domains: ``pushcube_rgb`` (``L=16`` & zero-shot ``16->48``), ``arm3d_reach_rgb``
    (``L=16`` & zero-shot ``16->48``), and ``arm3d_pickplace_rgb`` (``L=16``, real 3D RGB
    bilateral grasp + gravity lift + place).
  - 11 Methods (exact shared visual backbone, proprio fusion, loss recipe & param parity
    ``param_count(sota) >= param_count(VisualMQR-CNN)``):
    1. ``visual_mqr_cnn_sadl``         (Visual MQR-JEPA-Zero CNN + Pixel SADL)
    2. ``visual_mqr_vit_sadl``         (Visual MQR-JEPA-Zero Tiny-ViT + Pixel SADL)
    3. ``pixel_peak_1nn``              (Non-parametric Pixel Peak + 1-NN)
    4. ``pixel_ema_1nn``               (Non-parametric Pixel EMA Latch + 1-NN)
    5. ``visual_intact_nosadl``        (Direct Pixel-Space SADL collapse ablation: No SADL!)
    6. ``visual_intact_sadl``          (Markovian Visual INTACT + SADL)
    7. ``visual_lewm_cem``             (Visual LeWM / V-JEPA Pure-CEM + SADL)
    8. ``visual_memjepa_gru``          (Visual MemJEPA-GRU + INTACT + SADL)
    9. ``visual_memjepa_lstm``         (Visual MemJEPA-LSTM + INTACT + SADL)
    10. ``visual_causal_transformer``  (Visual Causal Transformer + INTACT + SADL)
    11. ``visual_jepa_ttt_selfsup``    (True Self-Sup Visual JEPA-TTT: ``adapt_actor=False``,
                                        ``K_expert=0`` on disjoint unlabeled visual rollouts!)
  - Reports closed-loop ``success_rate``, ``lifted_rate``, ``eff_rank_h``, ``eff_rank_z``,
    ``transmission``, ``shuffled_null_gap``, ``saturated_null``, ``param_count``,
    ``peak_vram_mb``, GPU policy latency/Hz, AND full MuJoCo EGL render+physics+policy Hz!

- **Suite V2 — 3D Articulated Gripper Arm (``Arm3D-Reach``, ``Arm3D-Push``, ``Arm3D-PickPlace``)**:
  - Nominal 4-DoF/5-DoF closed-loop control + real physical shifts (``mass_4x``,
    ``friction_2.5x``, ``slippery_ice``, ``heavy_rubber``, ``heavy_cube_3x``,
    ``slippery_grip``, ``actuator_drift``).
  - Exact shared exploratory transitions & parameter parity (``sota >= mqr``) vs
    ``INTACT+SADL``, ``MemJEPA-GRU``, ``LeWM-CEM``, ``True Self-Sup JEPA-TTT``
    (EXACT same NaN-scrubbed ``UnlabeledRolloutBatch``!), ``Supervised JEPA-TTT (K=4)``,
    and ``Base+LoRA (K=4)``. Audits ``exact_overlap == 0``, ``max_backbone_diff == 0.0``,
    and real ``lifted_rate`` on ``Arm3D-PickPlace``.

- **Suite V3 — Strong Non-Affine Contact Manipulation + Continual ``F_old < 2%`` + ``< 500 ms`` Gate**:
  - Domains: ``PushCube-v2`` (``heavy_rubber``, ``slippery_ice``, ``biased_asymmetric``,
    ``mass_4x``) AND ``Arm3D-Push`` (``heavy_rubber``, ``mass_4x``, ``actuator_drift``).
  - Part 3A: Standalone ``AnchorProtectedContactLoRA`` (``K=4`` & ``K=0``) vs unconstrained
    ``Base+LoRA``, ``INTACT-FT / Supervised JEPA-TTT``, ``Self-Sup JEPA-TTT (K=0)``,
    ``zero_adapt_v3``, and ``v2 zero_adapt`` on BOTH target success AND standalone zero-task-ID
    ``F_old`` + ``anchor_max_dev``.
  - Part 3B: Task-ID-Free ``SurpriseRoutedContinualBank`` (strictly ``<= 128p``/regime) vs
    ``Base+LoRA Unrouted``, ``Base+LoRA Oracle ID``, and ``Continual Supervised FT``.
  - Part 3C: Uncontended single-thread (``OMP_NUM_THREADS=1``) CPU wall-clock ``adapt_ms``
    curve across ``K in {0, 1, 4, 8, 16}`` proving ``< 500 ms`` speedup vs v2!

- **Suite V4 — Fixed ``Reacher-v2`` Base Verification & Downstream Transfer/Continual**:
  - Directly verifies ``MQR-JEPA-Zero-v3`` (``zero_fusion_v3.py``) vs ``MQR-JEPA-Zero-v2``
    (``zero_fusion.py``), ``INTACT+SADL``, ``MemJEPA-GRU``, and ``LeWM-CEM`` on nominal
    ``Reacher-v2`` Markov control (dual timing), plus downstream ``K=0``/``K=4`` shift
    transfer (``coupled_drift``, ``heavy_damped``, ``polar_invert``) and task-ID-free
    mixed continual retention!

- **Governance & Statistical Rigor**:
  - Zero-TOCTOU ``--code-dir`` binding across main + ``spawn`` workers.
  - Ironclad ``--split fresh`` (``9301..9315``) guard requiring ``--allow-oneshot-fresh``.
  - Exact ``2^N`` seed-clustered paired sign-flip permutation p-values, Holm-Bonferroni
    family-wise adjustments, 95% paired bootstrap CIs, and complete ``per_seed`` persistence.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import itertools
import json
import math
import multiprocessing
import os
import pickle
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Code-Directory Binding (Zero-TOCTOU Cryptographic Code Loading)
# ---------------------------------------------------------------------------

_BOUND_CODE_DIR: Optional[str] = None


def bind_jepa_code_dir(code_dir: Optional[str]) -> Optional[str]:
    """Bind ``mqr.jepa`` package imports strictly to ``code_dir`` before importing submodules."""
    global _BOUND_CODE_DIR
    if not code_dir:
        return None
    resolved = str(Path(code_dir).resolve())
    if _BOUND_CODE_DIR == resolved and "mqr.jepa" in sys.modules:
        return resolved

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    for mod_name in list(sys.modules.keys()):
        if mod_name == "mqr.jepa" or mod_name.startswith("mqr.jepa."):
            del sys.modules[mod_name]

    import mqr  # noqa: E402

    init_file = Path(resolved) / "__init__.py"
    if not init_file.is_file():
        raise FileNotFoundError(f"--code-dir must contain __init__.py (missing in {resolved})")

    spec = importlib.util.spec_from_file_location(
        "mqr.jepa",
        str(init_file),
        submodule_search_locations=[resolved],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to construct import spec for mqr.jepa at {resolved}")
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["mqr.jepa"] = pkg
    setattr(mqr, "jepa", pkg)
    spec.loader.exec_module(pkg)
    _BOUND_CODE_DIR = resolved
    return resolved


_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _worker_init(code_dir: Optional[str]) -> None:
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    torch.set_num_threads(1)
    if code_dir:
        bind_jepa_code_dir(code_dir)


# ---------------------------------------------------------------------------
# Split Registry & Benchmark Spec Constants (Aligned with v3 RSI Evaluator!)
# ---------------------------------------------------------------------------

SPLIT_SEEDS: Dict[str, List[int]] = {
    "dev": [9101, 9103, 9105, 9107],
    "holdout": [9201, 9203, 9205, 9207, 9209, 9211],
    "fresh": [9301, 9303, 9305, 9307, 9309, 9311, 9313, 9315],
}

SUITE_V1_DOMAINS: Tuple[Dict[str, Any], ...] = (
    {"domain": "pushcube_rgb", "include_L48": True, "steps_full": 140},
    {"domain": "arm3d_reach_rgb", "include_L48": True, "steps_full": 140},
    {"domain": "arm3d_pickplace_rgb", "include_L48": False, "steps_full": 160},
)

SUITE_V1_METHODS: Tuple[str, ...] = (
    "visual_mqr_cnn_sadl",
    "visual_mqr_vit_sadl",
    "pixel_peak_1nn",
    "pixel_ema_1nn",
    "visual_intact_nosadl",
    "visual_intact_sadl",
    "visual_lewm_cem",
    "visual_memjepa_gru",
    "visual_memjepa_lstm",
    "visual_causal_transformer",
    "visual_jepa_ttt_selfsup",
)

SUITE_V2_SHIFTS: Dict[str, Tuple[str, ...]] = {
    "reach": ("actuator_drift",),
    "push": ("mass_4x", "friction_2.5x", "slippery_ice", "heavy_rubber", "actuator_drift"),
    "pick_place": ("heavy_cube_3x", "slippery_grip", "actuator_drift"),
}

SUITE_V2_SMOKE_SHIFTS: Dict[str, Tuple[str, ...]] = {
    "reach": ("actuator_drift",),
    "push": ("heavy_rubber", "mass_4x", "actuator_drift"),
    "pick_place": ("heavy_cube_3x", "slippery_grip"),
}

SUITE_V3_SHIFTS: Dict[str, Tuple[str, ...]] = {
    "pushcube_v2": ("heavy_rubber", "slippery_ice", "biased_asymmetric", "mass_4x"),
    "arm3d_push": ("heavy_rubber", "mass_4x", "actuator_drift"),
}

SUITE_V3_SMOKE_SHIFTS: Dict[str, Tuple[str, ...]] = {
    "pushcube_v2": ("heavy_rubber", "slippery_ice", "biased_asymmetric"),
    "arm3d_push": ("heavy_rubber", "actuator_drift"),
}

SUITE_V4_SHIFTS: Tuple[str, ...] = ("coupled_drift", "heavy_damped", "polar_invert")
SUITE_V4_SMOKE_SHIFTS: Tuple[str, ...] = ("coupled_drift", "polar_invert")

ADAPT_K_GRID: Tuple[int, ...] = (0, 1, 4, 8, 16)


# ---------------------------------------------------------------------------
# Exact Seed-Clustered Statistics (Sign-Flip Permutation + Holm-Bonferroni + CI)
# ---------------------------------------------------------------------------


def exact_sign_flip_pvalue(diffs: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip permutation p-value over seed-level differences."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(arr)))
    if obs <= 1e-12:
        return 1.0
    if n <= 16:
        count = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = abs(float(np.dot(arr, signs) / n))
            if val >= obs - 1e-12:
                count += 1
        return float(count / total)
    rng = np.random.default_rng(20261227)
    n_mc = 65536
    flips = rng.choice((-1.0, 1.0), size=(n_mc, n))
    vals = np.abs((flips @ arr) / n)
    return float((np.sum(vals >= obs - 1e-12) + 1) / (n_mc + 1))


def paired_seed_summary(
    a_by_seed: Dict[int, float],
    b_by_seed: Dict[int, float],
    *,
    n_boot: int = 10000,
    boot_seed: int = 2026,
) -> Dict[str, Any]:
    """Compute paired seed-clustered mean/std, exact sign-flip p-value, and 95% bootstrap CI."""
    common = sorted(set(a_by_seed.keys()) & set(b_by_seed.keys()))
    if not common:
        return {
            "n_seeds": 0,
            "seeds": [],
            "mean_a": 0.0,
            "std_a": 0.0,
            "mean_b": 0.0,
            "std_b": 0.0,
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_exact_signflip": 1.0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
        }
    va = np.asarray([float(a_by_seed[s]) for s in common], dtype=np.float64)
    vb = np.asarray([float(b_by_seed[s]) for s in common], dtype=np.float64)
    diffs = va - vb
    n = len(common)
    if n > 1:
        rng = np.random.default_rng(int(boot_seed))
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = diffs[idx].mean(axis=1)
        ci_lo = float(np.percentile(boot_means, 2.5))
        ci_hi = float(np.percentile(boot_means, 97.5))
    else:
        ci_lo = ci_hi = float(diffs[0])

    return {
        "n_seeds": n,
        "seeds": common,
        "mean_a": float(np.mean(va)),
        "std_a": float(np.std(va, ddof=1)) if n > 1 else 0.0,
        "mean_b": float(np.mean(vb)),
        "std_b": float(np.std(vb, ddof=1)) if n > 1 else 0.0,
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)) if n > 1 else 0.0,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "p_exact_signflip": exact_sign_flip_pvalue(diffs),
        "wins": int(np.sum(diffs > 1e-9)),
        "ties": int(np.sum(np.abs(diffs) <= 1e-9)),
        "losses": int(np.sum(diffs < -1e-9)),
    }


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error correction preserving key mapping."""
    if not pvals:
        return {}
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, adj)
        adjusted[k] = running_max
    return adjusted


def scalar_seed_stats(vals_by_seed: Dict[int, float], *, boot_seed: int = 2026) -> Dict[str, Any]:
    """Mean, sample std, 95% bootstrap CI, and exact ``per_seed`` values for independent re-verification."""
    keys = sorted(vals_by_seed.keys())
    per_seed = {str(k): float(vals_by_seed[k]) for k in keys}
    arr = np.asarray([float(vals_by_seed[k]) for k in keys], dtype=np.float64)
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


# ---------------------------------------------------------------------------
# Shared Helpers: Label Scrubbing, Parity Builders, Exploratory Samplers, Eval
# ---------------------------------------------------------------------------


def _scrub_expert_labels(episodes: Sequence[Any]) -> List[Any]:
    """Overwrite ALL expert action/next-obs labels with ``NaN`` (structural ``K_expert=0`` proof)."""
    scrubbed: List[Any] = []
    for ep in episodes:
        c = copy.deepcopy(ep)
        for attr in ("first_action_target", "next_obs_target", "nav_actions", "nav_obs"):
            val = getattr(c, attr, None)
            if isinstance(val, np.ndarray):
                setattr(c, attr, np.full_like(val, np.nan, dtype=np.float32))
        scrubbed.append(c)
    return scrubbed


def _seed_everything(seed: int, device: Optional[torch.device | str] = None) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))
    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _unlabeled_batch_to_np(unlab: Any) -> Dict[str, np.ndarray]:
    return {
        "obs": unlab.o.detach().cpu().numpy().astype(np.float32),
        "action": unlab.a.detach().cpu().numpy().astype(np.float32),
        "next_obs": unlab.on.detach().cpu().numpy().astype(np.float32),
        "ep_idx": unlab.ep_idx.detach().cpu().numpy().astype(np.int64),
    }


def _collect_exploratory_2d(domain: str, seed: int, n_resets: int = 28, horizon: int = 16) -> Dict[str, np.ndarray]:
    from mqr.jepa.benchmark_v2 import (
        PushCubeV2Config,
        PushCubeV2Env,
        ReacherV2Config,
        ReacherV2Env,
    )

    rng = np.random.default_rng(int(seed))
    obs_l, act_l, next_l = [], [], []
    if domain == "reacher":
        env: Any = ReacherV2Env(ReacherV2Config(mode="markov"))
        for _ in range(n_resets):
            q0 = float(rng.uniform(-math.pi, math.pi))
            q1 = float(rng.uniform(-1.5, 1.5))
            rg = float(rng.uniform(0.16, 0.43))
            th = float(rng.uniform(-math.pi, math.pi))
            gxy = np.array([rg * math.cos(th), rg * math.sin(th)], dtype=np.float32)
            o = env.reset(qpos=(q0, q1), qvel=(0.0, 0.0), goal_xy=gxy, regime=0)
            for _ in range(horizon):
                a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                on, _ = env.step_physics(a)
                obs_l.append(o.copy())
                act_l.append(a.copy())
                next_l.append(on.copy())
                o = on
    elif domain == "pushcube":
        env = PushCubeV2Env(PushCubeV2Config(mode="markov"))
        for _ in range(n_resets):
            cx, cy = float(rng.uniform(-0.10, 0.10)), float(rng.uniform(-0.10, 0.10))
            ang = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(0.30, 0.46))
            gx, gy = cx + dist * math.cos(ang), cy + dist * math.sin(ang)
            px = cx - float(rng.uniform(0.16, 0.25)) * math.cos(ang)
            py = cy - float(rng.uniform(0.16, 0.25)) * math.sin(ang)
            gxy = np.array([gx, gy], dtype=np.float32)
            o = env.reset(pusher_xy=(px, py), cube_xy=(cx, cy), goal_xy=gxy, obs_goal_xy=gxy, regime=0)
            for _ in range(horizon):
                a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                on, _ = env.step_physics(a)
                obs_l.append(o.copy())
                act_l.append(a.copy())
                next_l.append(on.copy())
                o = on
    else:
        raise ValueError(f"Unknown 2D domain: {domain}")
    return {
        "obs": np.stack(obs_l, axis=0).astype(np.float32),
        "action": np.stack(act_l, axis=0).astype(np.float32),
        "next_obs": np.stack(next_l, axis=0).astype(np.float32),
    }


def _collect_exploratory_arm3d(
    task: str,
    seed: int,
    *,
    n_resets: int = 24,
    horizon: int = 16,
    hold_steps: int = 1,
) -> Dict[str, np.ndarray]:
    from mqr.jepa.mujoco_arm3d import Arm3DConfig, Arm3DEnv, arm3d_analytical_ik

    cfg = Arm3DConfig(task=task)
    env = Arm3DEnv(cfg)
    rng = np.random.default_rng(int(seed))
    obs_l, act_l, next_l = [], [], []
    hs = max(1, int(hold_steps))
    for _ in range(n_resets):
        s_xyz = (
            float(rng.uniform(-0.12, 0.12)),
            float(rng.uniform(0.00, 0.10)),
            float(rng.uniform(0.06, 0.16)),
        )
        g_xyz = np.array(
            [float(rng.uniform(-0.16, 0.16)), float(rng.uniform(0.00, 0.14)), 0.08],
            dtype=np.float32,
        )
        c_xy = (float(rng.uniform(-0.08, 0.08)), float(rng.uniform(0.00, 0.08)))
        o = env.reset(arm_qpos=arm3d_analytical_ik(s_xyz), cube_xy=c_xy, goal_xyz=g_xyz)
        for _ in range(horizon):
            a = rng.uniform(-0.85, 0.85, size=cfg.action_dim).astype(np.float32)
            on = o
            for _ in range(hs):
                on, _ = env.step_physics(a)
            obs_l.append(o.copy())
            act_l.append(a.copy())
            next_l.append(on.copy())
            o = on
    return {
        "obs": np.stack(obs_l, axis=0).astype(np.float32),
        "action": np.stack(act_l, axis=0).astype(np.float32),
        "next_obs": np.stack(next_l, axis=0).astype(np.float32),
    }


def _build_strict_parity_v3_kwargs(
    obs_dim: int,
    action_dim: int,
    *,
    seed: int,
) -> Tuple[Any, Any, torch.nn.Module, torch.nn.Module, int]:
    """Return ``(recipe, mqr_v3_cfg, encoder, projector, mqr_param_count)`` with Lesson #68 deterministic seeding."""
    from mqr.jepa.sota_baselines_v2 import SharedBackboneConfig, build_shared_encoder_projector
    from mqr.jepa.zero_fusion_v3 import MQRJEPAZeroV3Config, MQRJEPAZeroV3WorldModel

    recipe = SharedBackboneConfig(obs_dim=int(obs_dim), action_dim=int(action_dim))
    mcfg = MQRJEPAZeroV3Config.from_shared_recipe(recipe)
    mcfg.w_counterfactual = 0.0
    probe_enc, probe_proj = build_shared_encoder_projector(recipe)
    mqr_params = int(MQRJEPAZeroV3WorldModel(mcfg, encoder=probe_enc, projector=probe_proj).parameter_count())
    _seed_everything(seed)
    enc, proj = build_shared_encoder_projector(recipe)
    return recipe, mcfg, enc, proj, mqr_params


def _matched_lora_rank(action_dim: int, max_params: int = 128) -> int:
    """Largest ``BasePlusLoRAAdapter`` rank staying strictly within ``<= max_params``."""
    in_dim = 16 + 16 + int(action_dim)
    best = 1
    for r in range(1, 6):
        p = in_dim * r + r * int(action_dim) + int(action_dim)
        if p <= int(max_params):
            best = r
    return best


def _as_v2_compat(episodes: Sequence[Any]) -> List[Any]:
    """Attach ``goal_xy = goal_xyz[:2]`` on shallow copies of ``Arm3DEpisode`` for ``episodes_v2_to_tensors``."""
    out: List[Any] = []
    for ep in episodes:
        if hasattr(ep, "goal_xy"):
            out.append(ep)
        else:
            c = copy.copy(ep)
            gxyz = getattr(ep, "goal_xyz", np.zeros(3, dtype=np.float32))
            setattr(c, "goal_xy", np.asarray(gxyz[:2], dtype=np.float32))
            out.append(c)
    return out


def _train_sota_v2_with_expl(
    train_episodes: Sequence[Any],
    cfg: Any,
    *,
    expl_np: Optional[Dict[str, np.ndarray]] = None,
    seed: int = 0,
    steps: int = 300,
    batch_nav: int = 256,
    device: str = "cpu",
) -> Any:
    """Exact strict-parity trainer for ``SOTABaselineV2Model`` supporting BOTH 2D v2 and 3D Arm3D episodes.

    Uses the exact same recipe, losses, optimizer, cosine schedule, and shared exploratory transitions
    as ``train_sota_v2_baseline`` without modifying locked ``sota_baselines_v2.py``.
    """
    from mqr.jepa.benchmark_v2 import build_dense_v2_tensors, episodes_v2_to_tensors
    from mqr.jepa.sota_baselines_v2 import SOTABaselineV2Model, _build_full_episode_tensors

    train_episodes = _as_v2_compat(train_episodes)

    _seed_everything(seed, device)
    dev = torch.device(device)
    r = cfg.recipe
    model = SOTABaselineV2Model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=r.lr, weight_decay=r.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=r.lr * 0.05)

    n_ep = len(train_episodes)
    ep_t = episodes_v2_to_tensors(train_episodes, device=dev)
    stride = cfg.macro_stride if model.use_macro_pred else 1
    dense = build_dense_v2_tensors(train_episodes, macro_horizon=stride, device=dev)
    n_dense = int(dense["obs"].shape[0])
    full_t = _build_full_episode_tensors(train_episodes, macro_horizon=stride, device=dev) if model.has_memory else None

    expl_t = None
    if expl_np is not None and len(expl_np.get("obs", [])) > 0:
        expl_t = {
            "obs": torch.as_tensor(expl_np["obs"], dtype=torch.float32, device=dev),
            "action": torch.as_tensor(expl_np["action"], dtype=torch.float32, device=dev),
            "next_obs": torch.as_tensor(expl_np["next_obs"], dtype=torch.float32, device=dev),
        }

    rng = torch.Generator(device=dev).manual_seed(int(seed) + 17)
    model.train()
    for _ in range(int(steps)):
        opt.zero_grad()
        _, z_goal = model.encode_obs(ep_t["goal_obs"])

        if model.has_memory and full_t is not None:
            roll = model.rollout_history(full_t["full_obs"], hist_actions=full_t["full_act"])
            t_dec = int(full_t["t_dec"])
            r_full = roll["r_seq"]
            r_dec = r_full[:, t_dec]
            z_dec = roll["z_seq"][:, t_dec]
            _, z_nxt0 = model.encode_obs(ep_t["next_obs"])

            r_list, z_list, pa_list, a_list, zn_list, zg_list = [], [], [], [], [], []
            for i in range(n_ep):
                t_idx = full_t["ep_tidx"][i]
                r_list.append(r_full[i, t_idx])
                z_list.append(roll["z_seq"][i, t_idx])
                pa_list.append(full_t["ep_pa"][i])
                a_list.append(full_t["ep_act"][i])
                zn_list.append(full_t["ep_mac"][i] if model.use_macro_pred else full_t["ep_nxt"][i])
                zg_list.append(z_goal[i : i + 1].expand(t_idx.shape[0], -1))

            r_cat = torch.cat(r_list, dim=0)
            z_cat = torch.cat(z_list, dim=0)
            pa_cat = torch.cat(pa_list, dim=0)
            a_cat = torch.cat(a_list, dim=0)
            o_nxt_cat = torch.cat(zn_list, dim=0)
            zg_cat = torch.cat(zg_list, dim=0)

            mb = min(int(batch_nav), int(z_cat.shape[0]))
            pick = torch.randint(0, int(z_cat.shape[0]), (mb,), generator=rng, device=dev)
            h_o_mb, z_o_mb = model.encode_obs(dense["obs"][pick])
            h_n_mb, z_n_mb = model.encode_obs(o_nxt_cat[pick])
            r_sub = r_cat[pick]
            zg_sub = zg_cat[pick]
            a_sub = a_cat[pick]
            pa_sub = pa_cat[pick]
            h_g = model.encoder(ep_t["goal_obs"])
            h_pool = torch.cat([h_o_mb, h_n_mb, h_g], dim=0)
            z_pool = torch.cat([z_o_mb, z_n_mb, z_goal], dim=0)

            loss_pred = F.mse_loss(model.predict_next(z_dec, r_dec, ep_t["first_action"]), z_nxt0.detach())
            loss_pred = loss_pred + 0.5 * F.mse_loss(model.predict_next(z_o_mb, r_sub, a_sub), z_n_mb.detach())
            if expl_t is not None:
                mbe = min(128, int(expl_t["obs"].shape[0]))
                idxe = torch.randint(0, int(expl_t["obs"].shape[0]), (mbe,), generator=rng, device=dev)
                _, ze0 = model.encode_obs(expl_t["obs"][idxe])
                _, ze1 = model.encode_obs(expl_t["next_obs"][idxe])
                re_zero = torch.zeros(mbe, r.state_dim, device=dev)
                loss_pred = loss_pred + 0.75 * F.mse_loss(
                    model.predict_next(ze0, re_zero, expl_t["action"][idxe]), ze1.detach()
                )
        else:
            _, z_dec = model.encode_obs(ep_t["obs_seq"][:, -1])
            _, z_nxt0 = model.encode_obs(ep_t["next_obs"])
            r_dec = z_dec.new_zeros(n_ep, r.state_dim)

            mb = min(int(batch_nav), n_dense)
            pick = torch.randint(0, n_dense, (mb,), generator=rng, device=dev)
            h_o_mb, z_o_mb = model.encode_obs(dense["obs"][pick])
            o_tgt = dense["macro_obs"][pick] if model.use_macro_pred else dense["next_obs"][pick]
            h_n_mb, z_n_mb = model.encode_obs(o_tgt)
            r_sub = z_o_mb.new_zeros(mb, r.state_dim)
            zg_sub = z_goal[dense["ep_idx"][pick]]
            a_sub = dense["action"][pick]
            pa_sub = dense["prev_action"][pick]
            h_g = model.encoder(ep_t["goal_obs"])
            h_pool = torch.cat([h_o_mb, h_n_mb, h_g], dim=0)
            z_pool = torch.cat([z_o_mb, z_n_mb, z_goal], dim=0)

            loss_pred = F.mse_loss(model.predict_next(z_dec, r_dec, ep_t["first_action"]), z_nxt0.detach())
            loss_pred = loss_pred + 0.5 * F.mse_loss(model.predict_next(z_o_mb, r_sub, a_sub), z_n_mb.detach())
            if expl_t is not None:
                mbe = min(128, int(expl_t["obs"].shape[0]))
                idxe = torch.randint(0, int(expl_t["obs"].shape[0]), (mbe,), generator=rng, device=dev)
                _, ze0 = model.encode_obs(expl_t["obs"][idxe])
                _, ze1 = model.encode_obs(expl_t["next_obs"][idxe])
                re_zero = ze0.new_zeros(mbe, r.state_dim)
                loss_pred = loss_pred + 0.75 * F.mse_loss(
                    model.predict_next(ze0, re_zero, expl_t["action"][idxe]), ze1.detach()
                )

        if not model.is_pure_cem:
            if r.prev_action_dropout > 0.0:
                kd = (torch.rand(n_ep, 1, generator=rng, device=dev) >= r.prev_action_dropout).float()
                ks = (torch.rand(mb, 1, generator=rng, device=dev) >= r.prev_action_dropout).float()
                pa0_in = kd * ep_t["prev_action"]
                pa_sub_in = ks * pa_sub
            else:
                pa0_in = ep_t["prev_action"]
                pa_sub_in = pa_sub
            loss_ag = 0.5 * F.mse_loss(model.act_direct(z_dec, r_dec, z_goal, pa0_in), ep_t["first_action"])
            loss_ag = loss_ag + F.mse_loss(model.act_direct(z_o_mb, r_sub, zg_sub, pa_sub_in), a_sub)
            loss_al = 0.5 * (
                F.mse_loss(model.apply_action_head(z_dec, r_dec, z_nxt0 - z_dec, pa0_in), ep_t["first_action"])
                + F.mse_loss(model.apply_action_head(z_o_mb, r_sub, z_n_mb - z_o_mb, pa_sub_in), a_sub)
            )
        else:
            loss_ag = z_o_mb.new_zeros(())
            loss_al = z_o_mb.new_zeros(())
            if model.aux_state_head is not None and cfg.w_state_preserve > 0.0:
                loss_pred = loss_pred + cfg.w_state_preserve * F.mse_loss(
                    model.aux_state_head(z_o_mb), dense["obs"][pick]
                )

        loss_sadl, _ = model.sadl(h_pool, z_pool)
        total = r.w_pred * loss_pred + r.w_goal_act * loss_ag + r.w_local_act * loss_al + loss_sadl
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), r.grad_clip)
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def _eval_zero_any(
    model: Any,
    env: Any,
    eval_episodes: Sequence[Any],
    *,
    mode: str = "direct",
    adapter: Optional[Any] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate any ``MQRJEPAZeroWorldModel`` / ``MQRJEPAZeroV3WorldModel`` with dual timing (2D & Arm3D)."""
    from mqr.jepa.benchmark_v2 import rollout_v2_episode

    model_cpu = copy.deepcopy(model).cpu().eval()
    successes, colls, lifts, grasps, final_dists, policy_ms = [], [], [], [], [], []
    total_ep_ms = 0.0
    total_steps = 0

    for i, ep in enumerate(eval_episodes):
        obs_seq = getattr(ep, "obs_seq", None)
        hist_a = getattr(ep, "hist_actions", None)
        pre_obs = obs_seq if (obs_seq is not None and len(obs_seq) > 1) else None
        pre_act = hist_a if (pre_obs is not None and hist_a is not None and len(hist_a) > 0) else None

        if adapter is not None and hasattr(adapter, "make_closed_loop_policy"):
            pol = adapter.make_closed_loop_policy(ep.goal_obs, pre_obs_seq=pre_obs, pre_act_seq=pre_act)
        else:
            pol = model_cpu.make_live_closed_loop_policy(
                ep.goal_obs,
                mode=mode,
                adapter=adapter,
                seed=seed + i * 97,
                pre_obs_seq=pre_obs,
                pre_act_seq=pre_act,
            )

        def _timed_pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray, _p=pol) -> np.ndarray:
            t0 = time.perf_counter()
            act = _p(obs_np, step_idx, prev_a_np)
            policy_ms.append((time.perf_counter() - t0) * 1000.0)
            return act

        t_ep0 = time.perf_counter()
        if hasattr(env, "rollout_policy"):
            res = env.rollout_policy(ep, _timed_pol)
        else:
            res = rollout_v2_episode(env, ep, _timed_pol)
        total_ep_ms += (time.perf_counter() - t_ep0) * 1000.0
        total_steps += max(1, int(res.get("steps", 1)))

        coll = bool(res.get("contact_violation", res.get("collided", res.get("hit_barrier", False))))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        successes.append(float(ok))
        colls.append(float(coll))
        lifts.append(float(res.get("lifted", False)))
        grasps.append(float(res.get("grasped", False)))
        final_dists.append(float(res.get("final_dist", 0.0)))

    pol_ms = float(np.mean(policy_ms)) if policy_ms else 0.0
    loop_ms = float(total_ep_ms / max(total_steps, 1))
    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "collision_rate": float(np.mean(colls)) if colls else 0.0,
        "lifted_rate": float(np.mean(lifts)) if lifts else 0.0,
        "grasped_rate": float(np.mean(grasps)) if grasps else 0.0,
        "final_dist": float(np.mean(final_dists)) if final_dists else 0.0,
        "policy_latency_ms": pol_ms,
        "policy_hz": float(1000.0 / max(pol_ms, 1e-6)),
        "closed_loop_step_ms": loop_ms,
        "closed_loop_hz": float(1000.0 / max(loop_ms, 1e-6)),
        "param_count": float(model_cpu.parameter_count()),
    }


@torch.no_grad()
def _eval_sota_v2_any(
    model: Any,
    env: Any,
    eval_episodes: Sequence[Any],
    *,
    inference_mode: Optional[str] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate any ``SOTABaselineV2Model`` or ``BasePlusLoRAAdapter`` on 2D v2 OR 3D Arm3D with dual timing."""
    from mqr.jepa.benchmark_v2 import episodes_v2_to_tensors, rollout_v2_episode
    from mqr.jepa.sota_baselines_v2 import BasePlusLoRAAdapter, count_parameters

    is_lora = isinstance(model, BasePlusLoRAAdapter)
    base_cpu = copy.deepcopy(model.base_model if is_lora else model).cpu().eval()
    lora_cpu = copy.deepcopy(model).cpu().eval() if is_lora else None
    inf_mode = ("pure_cem" if base_cpu.is_pure_cem else "direct") if inference_mode is None else inference_mode

    ep_t = episodes_v2_to_tensors(_as_v2_compat(eval_episodes), device="cpu")
    roll = base_cpu.rollout_history(ep_t["obs_seq"], hist_actions=ep_t["hist_actions"])
    _, z_goal = base_cpu.encode_obs(ep_t["goal_obs"])

    successes, colls, lifts, grasps, final_dists, policy_ms = [], [], [], [], [], []
    total_ep_ms = 0.0
    total_steps = 0

    for i, ep in enumerate(eval_episodes):
        zg_i = z_goal[i : i + 1]
        r_init = roll["r_last"][i : i + 1]
        sc = roll["state_carry"]
        carry_init: Any = (sc[0][i : i + 1], sc[1][i : i + 1]) if base_cpu.is_lstm else sc[i : i + 1]
        live_state: Dict[str, Any] = {"r": r_init, "carry": carry_init, "cem_mean": None}

        k = base_cpu.cfg.window_k
        hist_buf: deque[np.ndarray] = deque(maxlen=k)
        tail = ep.obs_seq[-k:]
        for _ in range(max(0, k - len(tail))):
            hist_buf.append(tail[0].copy())
        for row in tail:
            hist_buf.append(row.copy())

        def _pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            t0 = time.perf_counter()
            if base_cpu.is_window:
                if step_idx > 0:
                    hist_buf.append(obs_np.copy())
                stacked = np.concatenate(list(hist_buf), axis=-1).astype(np.float32)
                _, z_c = base_cpu.encode_raw(torch.from_numpy(stacked).unsqueeze(0))
            else:
                _, z_c = base_cpu.encode_obs(torch.from_numpy(obs_np).unsqueeze(0))
            pa_t = torch.from_numpy(prev_a_np).unsqueeze(0)
            if base_cpu.has_memory and step_idx > 0:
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
            policy_ms.append((time.perf_counter() - t0) * 1000.0)
            return act

        t_ep0 = time.perf_counter()
        if hasattr(env, "rollout_policy"):
            res = env.rollout_policy(ep, _pol)
        else:
            res = rollout_v2_episode(env, ep, _pol)
        total_ep_ms += (time.perf_counter() - t_ep0) * 1000.0
        total_steps += max(1, int(res.get("steps", 1)))

        coll = bool(res.get("contact_violation", res.get("collided", res.get("hit_barrier", False))))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        successes.append(float(ok))
        colls.append(float(coll))
        lifts.append(float(res.get("lifted", False)))
        grasps.append(float(res.get("grasped", False)))
        final_dists.append(float(res.get("final_dist", 0.0)))

    pol_ms = float(np.mean(policy_ms)) if policy_ms else 0.0
    loop_ms = float(total_ep_ms / max(total_steps, 1))
    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "collision_rate": float(np.mean(colls)) if colls else 0.0,
        "lifted_rate": float(np.mean(lifts)) if lifts else 0.0,
        "grasped_rate": float(np.mean(grasps)) if grasps else 0.0,
        "final_dist": float(np.mean(final_dists)) if final_dists else 0.0,
        "policy_latency_ms": pol_ms,
        "policy_hz": float(1000.0 / max(pol_ms, 1e-6)),
        "closed_loop_step_ms": loop_ms,
        "closed_loop_hz": float(1000.0 / max(loop_ms, 1e-6)),
        "param_count": float(count_parameters(base_cpu)),
        "adapter_param_count": float(lora_cpu.adapter_param_count() if lora_cpu is not None else 0),
    }


# ---------------------------------------------------------------------------
# Suite V1 Helpers: Visual Dataset Cache, Dual Timing Proxy, Unlabeled Visual TTT
# ---------------------------------------------------------------------------


def _visual_cache_digest(code_dir: Optional[str]) -> str:
    base = Path(code_dir) if code_dir else (Path(__file__).resolve().parent.parent / "mqr" / "jepa")
    h = hashlib.sha256()
    for fn in ("mujoco_arm3d.py", "visual_benchmark_v3.py"):
        p = base / fn
        if p.is_file():
            h.update(fn.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _load_or_generate_visual_bundle(
    cache_dir: Optional[str],
    digest: str,
    domain: str,
    seed: int,
    n_train: int,
    n_eval: int,
    include_L48: bool,
) -> Dict[str, Any]:
    """Generate/cache real-RGB visual dataset bundle once per ``(domain, seed)`` with dedup audit."""
    from mqr.jepa.visual_benchmark_v3 import (
        VisualBenchmarkV3Config,
        audit_visual_integrity,
        generate_visual_v3_dataset,
    )

    key = f"sota_v3_{digest}_{domain}_s{seed}_tr{n_train}_ev{n_eval}_L48{int(include_L48)}.pkl"
    cpath = (Path(cache_dir) / key) if cache_dir else None
    if cpath is not None and cpath.is_file():
        with cpath.open("rb") as f:
            bundle = pickle.load(f)
        audit_visual_integrity(bundle["tr"], bundle["ev16"], require_unique_paths=True)
        if include_L48:
            audit_visual_integrity(bundle["tr"], bundle["ev48"], require_unique_paths=True)
        return bundle

    dom_off = {"pushcube_rgb": 100, "arm3d_reach_rgb": 200, "arm3d_pickplace_rgb": 300}[domain]
    cfg16 = VisualBenchmarkV3Config(domain=domain, delay=16, t_vis=4, task_id=0)

    # Reuse byte-identical RSI v3 cached (tr, ev16, ev48) bundle if present (same digest & seeds!)
    rsi_cache_path = (
        Path(".rsi_workspace_v3/_visual_dataset_cache")
        / f"{digest}_{domain}_s{seed}_tr{n_train}_ev{n_eval}_L48{int(include_L48)}.pkl"
    )
    if rsi_cache_path.is_file():
        with rsi_cache_path.open("rb") as f:
            rsi_b = pickle.load(f)
        tr = rsi_b["tr"]
        ev16 = rsi_b["ev16"]
        ev48 = rsi_b.get("ev48") if include_L48 else None
    else:
        tr = generate_visual_v3_dataset(seed * 1000 + dom_off + 1, n_train, cfg16)
        ev16 = generate_visual_v3_dataset(seed * 1000 + dom_off + 2, n_eval, cfg16)
        ev48 = None

    # Disjoint unlabeled reset specs strictly for Self-Sup Visual JEPA-TTT (never overlaps ev16/ev48!)
    ttt16 = generate_visual_v3_dataset(seed * 1000 + dom_off + 4, 4, cfg16)
    audit_visual_integrity(tr, ev16, require_unique_paths=True)
    audit_visual_integrity(ttt16, ev16, require_unique_paths=True)
    bundle: Dict[str, Any] = {"tr": tr, "ev16": ev16, "ttt16": _scrub_expert_labels(ttt16)}
    if include_L48:
        cfg48 = VisualBenchmarkV3Config(domain=domain, delay=48, t_vis=4, task_id=0)
        if ev48 is None:
            ev48 = generate_visual_v3_dataset(seed * 1000 + dom_off + 3, n_eval, cfg48)
        ttt48 = generate_visual_v3_dataset(seed * 1000 + dom_off + 5, 4, cfg48)
        audit_visual_integrity(tr, ev48, require_unique_paths=True)
        audit_visual_integrity(ttt48, ev48, require_unique_paths=True)
        bundle["ev48"] = ev48
        bundle["ttt48"] = _scrub_expert_labels(ttt48)

    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(f".tmp.{os.getpid()}")
        with tmp.open("wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, cpath)
    return bundle


def _prebuild_visual_cache_worker(args: Tuple[Optional[str], str, str, int, int, int, bool]) -> str:
    cache_dir, digest, domain, seed, n_train, n_eval, inc48 = args
    _load_or_generate_visual_bundle(cache_dir, digest, domain, seed, n_train, n_eval, inc48)
    return f"{domain}@{seed}"


class _TimedVisualEnvProxy:
    """Thin proxy measuring exact full MuJoCo EGL render + physics + policy step ms/Hz."""

    def __init__(self, env: Any) -> None:
        self._env = env
        self.total_ep_ms: float = 0.0
        self.total_steps: int = 0

    def reset_timing(self) -> None:
        self.total_ep_ms = 0.0
        self.total_steps = 0

    def rollout_visual_policy(self, ep: Any, pol: Callable[..., np.ndarray], **kw: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        res = self._env.rollout_visual_policy(ep, pol, **kw)
        self.total_ep_ms += (time.perf_counter() - t0) * 1000.0
        self.total_steps += max(1, int(res.get("steps", 1)))
        return res

    def closed_loop_timing(self) -> Tuple[float, float]:
        ms = float(self.total_ep_ms / max(self.total_steps, 1))
        return ms, float(1000.0 / max(ms, 1e-6))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


@torch.no_grad()
def _collect_unlabeled_visual_transitions(
    model: Any,
    env: Any,
    scrubbed_eps: Sequence[Any],
    *,
    seed: int = 0,
    noise_std: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Collect autonomous unlabeled visual transitions ``(rgb, prop, a, next_rgb, next_prop)`` (ZERO expert labels!)."""
    rng = np.random.default_rng(int(seed))
    rgb_l, prop_l, act_l, nrgb_l, nprop_l = [], [], [], [], []
    a_dim = int(model.cfg.action_dim)

    for i, ep in enumerate(scrubbed_eps):
        pol = model.make_live_visual_policy(
            ep.goal_rgb,
            goal_proprio=getattr(ep, "goal_proprio", None),
            mode="direct",
            seed=seed + i * 31,
            pre_rgb_seq=ep.rgb_seq if len(ep.rgb_seq) > 1 else None,
            pre_proprio_seq=ep.proprio_seq if len(ep.rgb_seq) > 1 else None,
            pre_act_seq=ep.hist_actions if len(ep.hist_actions) > 0 else None,
        )
        prev_obs: Dict[str, Any] = {"rgb": None, "prop": None, "act": None}

        def _explore_pol(rgb_u8: np.ndarray, prop_f32: np.ndarray, step_idx: int, prev_a_f32: np.ndarray) -> np.ndarray:
            if prev_obs["rgb"] is not None:
                rgb_l.append(prev_obs["rgb"])
                prop_l.append(prev_obs["prop"])
                act_l.append(prev_obs["act"])
                nrgb_l.append(rgb_u8.copy())
                nprop_l.append(prop_f32.copy())
            a_base = pol(rgb_u8, prop_f32, step_idx, prev_a_f32)
            a_exec = np.clip(a_base + rng.normal(0.0, noise_std, size=a_dim), -1.0, 1.0).astype(np.float32)
            prev_obs["rgb"] = rgb_u8.copy()
            prev_obs["prop"] = prop_f32.copy()
            prev_obs["act"] = a_exec.copy()
            return a_exec

        env.rollout_visual_policy(ep, _explore_pol, render_steps=True)

    return {
        "rgb": np.stack(rgb_l, axis=0),
        "proprio": np.stack(prop_l, axis=0).astype(np.float32),
        "action": np.stack(act_l, axis=0).astype(np.float32),
        "next_rgb": np.stack(nrgb_l, axis=0),
        "next_proprio": np.stack(nprop_l, axis=0).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Suite V1 Runner (GPU Visual RGB Occlusion & Pixel-Space SADL Showdown)
# ---------------------------------------------------------------------------


def _run_suite_v1_domain_seed(
    domain_spec: Dict[str, Any],
    seed: int,
    *,
    device_str: str,
    cache_dir: Optional[str],
    cache_digest: str,
    n_train: int,
    n_eval: int,
    steps_override: Optional[int],
    batch_size: int,
    n_shuffles: int,
) -> Dict[str, Any]:
    """Run ALL 11 strict-parity visual methods on one ``(domain, seed)`` on GPU ``device_str``."""
    from mqr.jepa.visual_baselines import (
        VISUAL_BASELINE_KINDS,
        adapt_visual_jepa_ttt_selfsup,
        evaluate_visual_sota_baseline,
        match_visual_hidden_dim,
        train_visual_sota_baseline,
    )
    from mqr.jepa.visual_benchmark_v3 import (
        VisualBenchmarkV3Config,
        eval_pixel_lookup_baseline,
        make_visual_v3_env,
    )
    from mqr.jepa.visual_zero import (
        VisualMQRJEPAZeroWorldModel,
        VisualSharedConfig,
        build_visual_encoder_projector,
        evaluate_visual_zero_model,
        train_visual_zero_model,
    )

    domain = str(domain_spec["domain"])
    include_L48 = bool(domain_spec["include_L48"])
    steps = int(steps_override if steps_override is not None else domain_spec["steps_full"])
    dev = device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    if dev.startswith("cuda"):
        torch.cuda.set_device(torch.device(dev))
    t0 = time.perf_counter()
    print(f"[Suite V1] START {domain}@seed={seed} on {dev} (n_train={n_train}, n_eval={n_eval}, steps={steps})", flush=True)

    bundle = _load_or_generate_visual_bundle(cache_dir, cache_digest, domain, seed, n_train, n_eval, include_L48)
    cfg16 = VisualBenchmarkV3Config(domain=domain, delay=16, t_vis=4, task_id=0)
    env16 = make_visual_v3_env(cfg16)
    proxy16 = _TimedVisualEnvProxy(env16)
    env48 = make_visual_v3_env(VisualBenchmarkV3Config(domain=domain, delay=48, t_vis=4, task_id=0)) if include_L48 else None
    proxy48 = _TimedVisualEnvProxy(env48) if env48 is not None else None

    results_by_delay: Dict[str, Dict[str, Dict[str, Any]]] = {"L16": {}}
    if include_L48:
        results_by_delay["L48"] = {}
    param_audit: Dict[str, int] = {}
    max_vram_mb = 0.0

    try:
        # 1) Non-parametric Pixel Lookup Baselines (Peak+1NN & EMA+1NN)
        for fk, mname in (("peak", "pixel_peak_1nn"), ("ema_latch", "pixel_ema_1nn")):
            r16 = eval_pixel_lookup_baseline(env16, bundle["tr"], bundle["ev16"], feature_kind=fk, run_closed_loop=True)
            results_by_delay["L16"][mname] = {
                "success_rate": float(r16["success_rate"]),
                "regime_acc": float(r16["regime_match_rate"]),
                "lifted_rate": 0.0,
                "param_count": 0.0,
                "policy_latency_ms": 0.0,
                "policy_hz": 0.0,
                "closed_loop_step_ms": 0.0,
                "closed_loop_hz": 0.0,
            }
            if include_L48 and env48 is not None:
                r48 = eval_pixel_lookup_baseline(env48, bundle["tr"], bundle["ev48"], feature_kind=fk, run_closed_loop=True)
                results_by_delay["L48"][mname] = {
                    "success_rate": float(r48["success_rate"]),
                    "regime_acc": float(r48["regime_match_rate"]),
                    "lifted_rate": 0.0,
                    "param_count": 0.0,
                    "policy_latency_ms": 0.0,
                    "policy_hz": 0.0,
                    "closed_loop_step_ms": 0.0,
                    "closed_loop_hz": 0.0,
                }

        # 2) Visual MQR-JEPA-Zero (CNN + SADL) & (Tiny-ViT + SADL)
        base_cnn_cfg = VisualSharedConfig(
            backbone="cnn", proprio_dim=cfg16.proprio_dim, action_dim=cfg16.action_dim, use_sadl=True
        )
        base_vit_cfg = VisualSharedConfig(
            backbone="vit", proprio_dim=cfg16.proprio_dim, action_dim=cfg16.action_dim, use_sadl=True
        )
        mqr_cnn_params = 0

        for idx_m, (mname, vcfg) in enumerate(
            (("visual_mqr_cnn_sadl", base_cnn_cfg), ("visual_mqr_vit_sadl", base_vit_cfg))
        ):
            m_seed = seed * 100 + 10 + idx_m
            _seed_everything(m_seed, dev)
            enc, proj = build_visual_encoder_projector(vcfg, seed=m_seed)
            model = train_visual_zero_model(
                bundle["tr"], vcfg, seed=m_seed, steps=steps, batch_size=batch_size, device=dev, encoder=enc, projector=proj
            )
            p_cnt = int(model.parameter_count())
            param_audit[mname] = p_cnt
            if mname == "visual_mqr_cnn_sadl":
                mqr_cnn_params = p_cnt

            proxy16.reset_timing()
            ev16 = evaluate_visual_zero_model(
                model, proxy16, bundle["ev16"], mode="direct", device=dev, seed=seed + 101 + idx_m, n_shuffles=n_shuffles
            )
            cl_ms16, cl_hz16 = proxy16.closed_loop_timing()
            ev16["policy_latency_ms"] = float(ev16["latency_ms"])
            ev16["policy_hz"] = float(ev16["control_hz"])
            ev16["closed_loop_step_ms"] = cl_ms16
            ev16["closed_loop_hz"] = cl_hz16
            results_by_delay["L16"][mname] = ev16
            max_vram_mb = max(max_vram_mb, float(ev16.get("peak_vram_mb", 0.0)))

            if include_L48 and proxy48 is not None:
                proxy48.reset_timing()
                ev48 = evaluate_visual_zero_model(
                    model, proxy48, bundle["ev48"], mode="direct", device=dev, seed=seed + 201 + idx_m, n_shuffles=n_shuffles
                )
                cl_ms48, cl_hz48 = proxy48.closed_loop_timing()
                ev48["policy_latency_ms"] = float(ev48["latency_ms"])
                ev48["policy_hz"] = float(ev48["control_hz"])
                ev48["closed_loop_step_ms"] = cl_ms48
                ev48["closed_loop_hz"] = cl_hz48
                results_by_delay["L48"][mname] = ev48
                max_vram_mb = max(max_vram_mb, float(ev48.get("peak_vram_mb", 0.0)))

            del model
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()

        # 3) All 7 Strict-Parity Visual SOTA Baselines (param_count >= mqr_cnn_params!)
        for idx_b, kind in enumerate(VISUAL_BASELINE_KINDS):
            b_seed = seed * 100 + 30 + idx_b
            bcfg = match_visual_hidden_dim(kind, mqr_cnn_params, base_cnn_cfg)
            _seed_everything(b_seed, dev)
            enc_b, proj_b = build_visual_encoder_projector(bcfg.shared, seed=b_seed)
            bmodel = train_visual_sota_baseline(
                bundle["tr"], bcfg, seed=b_seed, steps=steps, batch_size=batch_size, device=dev, encoder=enc_b, projector=proj_b
            )
            p_cnt = int(bmodel.parameter_count())
            assert p_cnt >= mqr_cnn_params, (
                f"Suite V1 parity violation on {domain}: {kind} has {p_cnt} < VisualMQR-CNN {mqr_cnn_params}"
            )
            param_audit[kind] = p_cnt

            if kind == "visual_jepa_ttt_selfsup":
                # True Self-Sup Visual JEPA-TTT (adapt_actor=False, K_expert=0) on disjoint unlabeled rollouts!
                unlab16 = _collect_unlabeled_visual_transitions(bmodel, env16, bundle["ttt16"], seed=seed * 100 + 71)
                ad16, ttt_info16 = adapt_visual_jepa_ttt_selfsup(
                    bmodel, unlab16, steps=80, lr=3e-3, seed=seed * 100 + 72, device=dev
                )
                assert ttt_info16["adapt_actor"] is False and ttt_info16["k_expert"] == 0
                proxy16.reset_timing()
                ev16 = evaluate_visual_sota_baseline(
                    ad16, proxy16, bundle["ev16"], mode="guarded", device=dev, seed=seed + 301 + idx_b, n_shuffles=n_shuffles
                )
                cl_ms16, cl_hz16 = proxy16.closed_loop_timing()
                ev16["policy_latency_ms"] = float(ev16["latency_ms"])
                ev16["policy_hz"] = float(ev16["control_hz"])
                ev16["closed_loop_step_ms"] = cl_ms16
                ev16["closed_loop_hz"] = cl_hz16
                ev16["ttt_adapt_ms"] = float(ttt_info16["adapt_time_s"] * 1000.0)
                results_by_delay["L16"][kind] = ev16
                max_vram_mb = max(max_vram_mb, float(ev16.get("peak_vram_mb", 0.0)))
                del ad16

                if include_L48 and env48 is not None and proxy48 is not None:
                    unlab48 = _collect_unlabeled_visual_transitions(bmodel, env48, bundle["ttt48"], seed=seed * 100 + 81)
                    ad48, ttt_info48 = adapt_visual_jepa_ttt_selfsup(
                        bmodel, unlab48, steps=80, lr=3e-3, seed=seed * 100 + 82, device=dev
                    )
                    assert ttt_info48["adapt_actor"] is False and ttt_info48["k_expert"] == 0
                    proxy48.reset_timing()
                    ev48 = evaluate_visual_sota_baseline(
                        ad48, proxy48, bundle["ev48"], mode="guarded", device=dev, seed=seed + 401 + idx_b, n_shuffles=n_shuffles
                    )
                    cl_ms48, cl_hz48 = proxy48.closed_loop_timing()
                    ev48["policy_latency_ms"] = float(ev48["latency_ms"])
                    ev48["policy_hz"] = float(ev48["control_hz"])
                    ev48["closed_loop_step_ms"] = cl_ms48
                    ev48["closed_loop_hz"] = cl_hz48
                    ev48["ttt_adapt_ms"] = float(ttt_info48["adapt_time_s"] * 1000.0)
                    results_by_delay["L48"][kind] = ev48
                    max_vram_mb = max(max_vram_mb, float(ev48.get("peak_vram_mb", 0.0)))
                    del ad48
            else:
                proxy16.reset_timing()
                ev16 = evaluate_visual_sota_baseline(
                    bmodel, proxy16, bundle["ev16"], device=dev, seed=seed + 301 + idx_b, n_shuffles=n_shuffles
                )
                cl_ms16, cl_hz16 = proxy16.closed_loop_timing()
                ev16["policy_latency_ms"] = float(ev16["latency_ms"])
                ev16["policy_hz"] = float(ev16["control_hz"])
                ev16["closed_loop_step_ms"] = cl_ms16
                ev16["closed_loop_hz"] = cl_hz16
                results_by_delay["L16"][kind] = ev16
                max_vram_mb = max(max_vram_mb, float(ev16.get("peak_vram_mb", 0.0)))

                if include_L48 and proxy48 is not None:
                    proxy48.reset_timing()
                    ev48 = evaluate_visual_sota_baseline(
                        bmodel, proxy48, bundle["ev48"], device=dev, seed=seed + 401 + idx_b, n_shuffles=n_shuffles
                    )
                    cl_ms48, cl_hz48 = proxy48.closed_loop_timing()
                    ev48["policy_latency_ms"] = float(ev48["latency_ms"])
                    ev48["policy_hz"] = float(ev48["control_hz"])
                    ev48["closed_loop_step_ms"] = cl_ms48
                    ev48["closed_loop_hz"] = cl_hz48
                    results_by_delay["L48"][kind] = ev48
                    max_vram_mb = max(max_vram_mb, float(ev48.get("peak_vram_mb", 0.0)))

            del bmodel
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
    finally:
        env16._close_renderer()
        if env48 is not None:
            env48._close_renderer()

    assert max_vram_mb < 2500.0, f"Suite V1 VRAM safety breach on {domain}: {max_vram_mb:.1f} MB >= 2500 MB"
    elapsed_s = float(time.perf_counter() - t0)
    print(
        f"[Suite V1] DONE  {domain}@seed={seed} in {elapsed_s:.1f}s (peak_vram={max_vram_mb:.1f} MB, "
        f"MQR-CNN L16={results_by_delay['L16']['visual_mqr_cnn_sadl']['success_rate']:.3f})",
        flush=True,
    )
    return {
        "domain": domain,
        "seed": int(seed),
        "include_L48": include_L48,
        "param_audit": param_audit,
        "max_vram_mb": float(max_vram_mb),
        "delays": results_by_delay,
        "elapsed_s": elapsed_s,
    }


def _atomic_save_ckpt(ckpt_dir: Optional[str], key: str, obj: Any) -> None:
    if not ckpt_dir:
        return
    p = Path(ckpt_dir) / f"{key}.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p)


def _load_ckpt(ckpt_dir: Optional[str], key: str) -> Optional[Any]:
    if not ckpt_dir:
        return None
    p = Path(ckpt_dir) / f"{key}.pkl"
    if p.is_file():
        with p.open("rb") as f:
            return pickle.load(f)
    return None


def _run_v1_isolated_subprocess(
    job: Dict[str, Any],
    *,
    phys_gpu: str,
    code_dir: Optional[str],
    ckpt_dir: str,
    job_key: str,
) -> Dict[str, Any]:
    """Run one Suite V1 ``(domain, seed)`` job in an isolated ``CUDA_VISIBLE_DEVICES`` subprocess.

    Guarantees: (1) logical ``cuda:0`` inside the worker -> zero empty-CUDA-Graph warnings on
    locked ``visual_baselines.py``; (2) strictly 1 CUDA context per worker -> zero cross-GPU
    OOM; (3) full VRAM reclamation when each job exits; (4) atomic per-job checkpointing.
    """
    cached = _load_ckpt(ckpt_dir, job_key)
    if cached is not None:
        print(f"[Suite V1] CACHED {job_key}", flush=True)
        return cached

    jdir = Path(ckpt_dir)
    jdir.mkdir(parents=True, exist_ok=True)
    spec_path = jdir / f"{job_key}.job.json"
    out_pkl = jdir / f"{job_key}.pkl"
    job_payload = dict(job)
    job_payload["device_str"] = "cuda:0" if phys_gpu != "cpu" else "cpu"
    job_payload["code_dir"] = code_dir
    job_payload["out_pkl"] = str(out_pkl)
    spec_path.write_text(json.dumps(job_payload), encoding="utf-8")

    env = dict(os.environ)
    if phys_gpu != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_v1-worker-spec",
        str(spec_path),
    ]
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Isolated Suite V1 worker failed for {job_key} on GPU {phys_gpu} (rc={res.returncode})")
    loaded = _load_ckpt(ckpt_dir, job_key)
    if loaded is None:
        raise RuntimeError(f"Isolated Suite V1 worker exited 0 but did not write {out_pkl}")
    spec_path.unlink(missing_ok=True)
    return loaded


def _worker_suite_v1_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Spawn-safe worker wrapper for parallel Suite V1 GPU/EGL execution."""
    return _run_suite_v1_domain_seed(
        job["domain_spec"],
        int(job["seed"]),
        device_str=str(job["device_str"]),
        cache_dir=job["cache_dir"],
        cache_digest=str(job["cache_digest"]),
        n_train=int(job["n_train"]),
        n_eval=int(job["n_eval"]),
        steps_override=job["steps_override"],
        batch_size=int(job["batch_size"]),
        n_shuffles=int(job["n_shuffles"]),
    )


# ---------------------------------------------------------------------------
# Suite V2 Worker (3D Articulated Gripper Arm: Reach, Push, PickPlace + Shifts)
# ---------------------------------------------------------------------------


def _worker_suite_v2_task_seed(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run one ``(Arm3D task, seed)`` head-to-head nominal + shift adaptation showdown."""
    from mqr.jepa.contact_lora import adapt_contact_lora, adapt_contact_zero_expert, extract_nominal_anchors
    from mqr.jepa.mujoco_arm3d import (
        ARM3D_SHIFTS,
        Arm3DConfig,
        Arm3DEnv,
        audit_arm3d_integrity,
        generate_arm3d_dataset,
    )
    from mqr.jepa.sota_baselines_v2 import (
        adapt_base_lora,
        adapt_jepa_ttt_selfsup,
        adapt_jepa_ttt_supervised,
        count_parameters,
        match_hidden_dim_v2,
    )
    from mqr.jepa.zero_adapt_v3 import (
        adapt_fewshot_v3,
        adapt_zero_expert_v3,
        collect_unlabeled_target_rollouts_v3,
    )
    from mqr.jepa.zero_fusion_v3 import train_zero_v3_world_model

    task = str(job["task"])
    seed = int(job["seed"])
    shifts = tuple(job["shifts"])
    n_train = int(job["n_train"])
    n_eval = int(job["n_eval"])
    n_sup_k0 = int(job["n_sup_k0"])
    n_sup_k4 = int(job["n_sup_k4"])
    steps = int(job["steps"])
    t0 = time.perf_counter()

    task_off = {"reach": 100, "push": 200, "pick_place": 300}[task]
    nom_cfg = Arm3DConfig(task=task)
    nom_env = Arm3DEnv(nom_cfg)

    tr_nom = generate_arm3d_dataset(seed * 1000 + task_off + 1, n_train, nom_cfg)
    ev_nom = generate_arm3d_dataset(seed * 1000 + task_off + 2, n_eval, nom_cfg)
    audit_arm3d_integrity(tr_nom, ev_nom, require_unique_paths=True)
    expl_1 = _collect_exploratory_arm3d(task, seed * 1000 + task_off + 3, n_resets=22, horizon=14, hold_steps=1)
    expl_3 = _collect_exploratory_arm3d(task, seed * 1000 + task_off + 4, n_resets=22, horizon=10, hold_steps=3)

    # 1) Train MQR-JEPA-Zero-v3 + strict-parity SOTA base models on EXACT same train + exploratory data
    recipe, mcfg, enc, proj, mqr_params = _build_strict_parity_v3_kwargs(
        nom_cfg.obs_dim, nom_cfg.action_dim, seed=seed * 100 + task_off + 1
    )
    mqr_model = train_zero_v3_world_model(
        tr_nom,
        mcfg,
        seed=seed * 100 + task_off + 1,
        steps=steps,
        batch_size=24,
        lr=recipe.lr,
        weight_decay=recipe.weight_decay,
        exploratory_transitions=expl_1,
        encoder=enc,
        projector=proj,
    )
    snap_mqr = [p.detach().clone() for p in mqr_model.parameters()]

    param_audit: Dict[str, int] = {"mqr_jepa_zero_v3": mqr_params}
    base_models: Dict[str, Any] = {}
    nominal_res: Dict[str, Dict[str, float]] = {
        "mqr_jepa_zero_v3": _eval_zero_any(mqr_model, nom_env, ev_nom, mode="direct", seed=seed + 10)
    }

    for idx_b, kind in enumerate(("intact_sadl_direct", "memjepa_gru", "lewm_cem")):
        bcfg = match_hidden_dim_v2(kind, mqr_params, recipe)
        b_expl = expl_3 if kind == "lewm_cem" else expl_1
        bm = _train_sota_v2_with_expl(
            tr_nom, bcfg, expl_np=b_expl, seed=seed * 100 + task_off + 10 + idx_b, steps=steps
        )
        p_b = int(count_parameters(bm))
        assert p_b >= mqr_params, f"Suite V2 parity breach on {task}: {kind} {p_b} < {mqr_params}"
        param_audit[kind] = p_b
        base_models[kind] = bm
        nominal_res[kind] = _eval_sota_v2_any(bm, nom_env, ev_nom, seed=seed + 20 + idx_b)

    anchors = extract_nominal_anchors(mqr_model, tr_nom[:24], seed=seed * 100 + task_off + 50)
    intact_base = base_models["intact_sadl_direct"]
    nom_mqr_succ = float(nominal_res["mqr_jepa_zero_v3"]["success_rate"])
    nom_intact_succ = float(nominal_res["intact_sadl_direct"]["success_rate"])
    lora_rank = _matched_lora_rank(nom_cfg.action_dim, max_params=128)

    # 2) Shift Adaptation Showdown (shared NaN-scrubbed UnlabeledRolloutBatch for K=0!)
    shift_res: Dict[str, Dict[str, Any]] = {}
    for idx_s, sname in enumerate(shifts):
        scfg = Arm3DConfig(task=task, **ARM3D_SHIFTS[sname])
        senv = Arm3DEnv(scfg)
        sup_all = generate_arm3d_dataset(seed * 1000 + task_off + 20 + idx_s * 2, max(n_sup_k0, n_sup_k4), scfg)
        qry = generate_arm3d_dataset(seed * 1000 + task_off + 21 + idx_s * 2, n_eval, scfg)
        audit_arm3d_integrity(sup_all, qry, require_unique_paths=True)
        sup_k4 = sup_all[:n_sup_k4]
        sup_k0_scrub = _scrub_expert_labels(sup_all[:n_sup_k0])

        # Exact same unlabeled rollout batch for MQR K=0 AND True Self-Sup JEPA-TTT K=0!
        unlab = collect_unlabeled_target_rollouts_v3(
            mqr_model, senv, sup_k0_scrub, seed=seed * 100 + task_off + 60 + idx_s
        )
        unlab_np = _unlabeled_batch_to_np(unlab)

        ev_mqr_0 = _eval_zero_any(mqr_model, senv, qry, mode="direct", seed=seed + 100 + idx_s)
        ev_intact_0 = _eval_sota_v2_any(intact_base, senv, qry, inference_mode="direct", seed=seed + 110 + idx_s)

        # K=0: MQR zero_adapt_v3, MQR Contact-LoRA K=0, True Self-Sup JEPA-TTT
        ad_v3_k0 = adapt_zero_expert_v3(mqr_model, unlab, seed=seed * 100 + task_off + 70 + idx_s)
        ev_v3_k0 = _eval_zero_any(mqr_model, senv, qry, adapter=ad_v3_k0, seed=seed + 120 + idx_s)

        ad_cl_k0 = adapt_contact_zero_expert(mqr_model, unlab, anchors, seed=seed * 100 + task_off + 75 + idx_s)
        ev_cl_k0 = _eval_zero_any(mqr_model, senv, qry, adapter=ad_cl_k0, seed=seed + 125 + idx_s)

        _seed_everything(seed * 100 + task_off + 80 + idx_s)
        ttt_self, ttt_self_ms = adapt_jepa_ttt_selfsup(intact_base, unlab_np, steps=80, lr=5e-3)
        ev_ttt_self = _eval_sota_v2_any(ttt_self, senv, qry, inference_mode="guarded", seed=seed + 130 + idx_s)

        # K=4: MQR zero_adapt_v3, MQR AnchorProtectedContactLoRA, Supervised JEPA-TTT, Base+LoRA
        ad_v3_k4 = adapt_fewshot_v3(mqr_model, sup_k4, seed=seed * 100 + task_off + 85 + idx_s)
        ev_v3_k4 = _eval_zero_any(mqr_model, senv, qry, adapter=ad_v3_k4, seed=seed + 135 + idx_s)

        ad_cl_k4 = adapt_contact_lora(mqr_model, sup_k4, anchors, seed=seed * 100 + task_off + 90 + idx_s)
        ev_cl_k4 = _eval_zero_any(mqr_model, senv, qry, adapter=ad_cl_k4, seed=seed + 140 + idx_s)
        ev_cl_old = _eval_zero_any(mqr_model, Arm3DEnv(nom_cfg), ev_nom, adapter=ad_cl_k4, seed=seed + 145 + idx_s)
        cl_f_old = max(0.0, nom_mqr_succ - float(ev_cl_old["success_rate"]))

        _seed_everything(seed * 100 + task_off + 95 + idx_s)
        ttt_sup, ttt_sup_ms = adapt_jepa_ttt_supervised(intact_base, _as_v2_compat(sup_k4), steps=70, lr=5e-3)
        ev_ttt_sup = _eval_sota_v2_any(ttt_sup, senv, qry, inference_mode="direct", seed=seed + 150 + idx_s)
        ev_ttt_sup_old = _eval_sota_v2_any(ttt_sup, Arm3DEnv(nom_cfg), ev_nom, inference_mode="direct", seed=seed + 155 + idx_s)
        ttt_sup_f_old = max(0.0, nom_intact_succ - float(ev_ttt_sup_old["success_rate"]))

        _seed_everything(seed * 100 + task_off + 98 + idx_s)
        lora_ad, lora_ms = adapt_base_lora(intact_base, _as_v2_compat(sup_k4), rank=lora_rank, steps=80, lr=1e-2)
        ev_lora = _eval_sota_v2_any(lora_ad, senv, qry, seed=seed + 160 + idx_s)
        ev_lora_old = _eval_sota_v2_any(lora_ad, Arm3DEnv(nom_cfg), ev_nom, seed=seed + 165 + idx_s)
        lora_f_old = max(0.0, nom_intact_succ - float(ev_lora_old["success_rate"]))

        shift_res[sname] = {
            "mqr_v3_zeroshot": {"target": float(ev_mqr_0["success_rate"]), "lifted": float(ev_mqr_0["lifted_rate"])},
            "intact_zeroshot": {"target": float(ev_intact_0["success_rate"]), "lifted": float(ev_intact_0["lifted_rate"])},
            "mqr_v3_k0": {
                "target": float(ev_v3_k0["success_rate"]),
                "lifted": float(ev_v3_k0["lifted_rate"]),
                "adapt_ms": float(ad_v3_k0.diagnostics()["adapt_ms"]),
            },
            "mqr_contact_lora_k0": {
                "target": float(ev_cl_k0["success_rate"]),
                "lifted": float(ev_cl_k0["lifted_rate"]),
                "adapt_ms": float(ad_cl_k0.diagnostics()["adapt_ms"]),
            },
            "jepa_ttt_selfsup_k0": {
                "target": float(ev_ttt_self["success_rate"]),
                "lifted": float(ev_ttt_self["lifted_rate"]),
                "adapt_ms": float(ttt_self_ms),
            },
            "mqr_v3_k4": {
                "target": float(ev_v3_k4["success_rate"]),
                "lifted": float(ev_v3_k4["lifted_rate"]),
                "adapt_ms": float(ad_v3_k4.diagnostics()["adapt_ms"]),
            },
            "mqr_contact_lora_k4": {
                "target": float(ev_cl_k4["success_rate"]),
                "lifted": float(ev_cl_k4["lifted_rate"]),
                "old": float(ev_cl_old["success_rate"]),
                "f_old": float(cl_f_old),
                "anchor_max_dev": float(ad_cl_k4.diagnostics()["final_anchor_max_dev"]),
                "adapt_ms": float(ad_cl_k4.diagnostics()["adapt_ms"]),
            },
            "jepa_ttt_sup_k4": {
                "target": float(ev_ttt_sup["success_rate"]),
                "lifted": float(ev_ttt_sup["lifted_rate"]),
                "old": float(ev_ttt_sup_old["success_rate"]),
                "f_old": float(ttt_sup_f_old),
                "adapt_ms": float(ttt_sup_ms),
            },
            "base_lora_k4": {
                "target": float(ev_lora["success_rate"]),
                "lifted": float(ev_lora["lifted_rate"]),
                "old": float(ev_lora_old["success_rate"]),
                "f_old": float(lora_f_old),
                "adapt_ms": float(lora_ms),
                "adapter_params": int(lora_ad.adapter_param_count()),
            },
        }

    max_backbone_diff = max(
        float((p0 - p1).abs().max().item()) for p0, p1 in zip(snap_mqr, mqr_model.parameters())
    )
    assert max_backbone_diff < 1e-9, f"Frozen backbone mutation detected in Suite V2 ({task}): {max_backbone_diff}"
    return {
        "task": task,
        "seed": seed,
        "param_audit": param_audit,
        "max_backbone_diff": max_backbone_diff,
        "nominal": nominal_res,
        "shifts": shift_res,
        "elapsed_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Suite V3 Worker (Strong Non-Affine Contact Manipulation + Continual F_old)
# ---------------------------------------------------------------------------


def _worker_suite_v3_domain_seed(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run Suite V3 Parts 3A (Standalone Contact Transfer + F_old) & 3B (Task-ID-Free Continual Bank)."""
    from mqr.jepa.benchmark_v2 import (
        PUSHCUBE_V2_SHIFTS,
        PushCubeV2Config,
        PushCubeV2Env,
        audit_dataset_integrity,
        generate_pushcube_v2_dataset,
    )
    from mqr.jepa.contact_lora import adapt_contact_lora, adapt_contact_zero_expert, extract_nominal_anchors
    from mqr.jepa.mujoco_arm3d import (
        ARM3D_SHIFTS,
        Arm3DConfig,
        Arm3DEnv,
        audit_arm3d_integrity,
        generate_arm3d_dataset,
    )
    from mqr.jepa.sota_baselines_v2 import (
        adapt_base_lora,
        adapt_jepa_ttt_selfsup,
        adapt_jepa_ttt_supervised,
        count_parameters,
        match_hidden_dim_v2,
    )
    from mqr.jepa.zero_adapt import adapt_fewshot_v2
    from mqr.jepa.zero_adapt_v3 import (
        adapt_fewshot_v3,
        collect_unlabeled_target_rollouts_v3,
    )
    from mqr.jepa.zero_continual import SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion_v3 import train_zero_v3_world_model

    domain = str(job["domain"])
    seed = int(job["seed"])
    shifts = tuple(job["shifts"])
    n_train = int(job["n_train"])
    n_eval = int(job["n_eval"])
    n_sup_k0 = int(job["n_sup_k0"])
    n_sup_k4 = int(job["n_sup_k4"])
    steps = int(job["steps"])
    t0 = time.perf_counter()

    is_pc = domain == "pushcube_v2"
    if is_pc:
        nom_cfg: Any = PushCubeV2Config(mode="markov")
        nom_env: Any = PushCubeV2Env(nom_cfg)
        tr_nom = generate_pushcube_v2_dataset(seed * 1000 + 401, n_train, nom_cfg)
        ev_nom = generate_pushcube_v2_dataset(seed * 1000 + 402, n_eval, nom_cfg)
        audit_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)
        expl = _collect_exploratory_2d("pushcube", seed * 1000 + 403)
        obs_dim, act_dim = nom_cfg.obs_dim, 2
    else:
        nom_cfg = Arm3DConfig(task="push")
        nom_env = Arm3DEnv(nom_cfg)
        tr_nom = generate_arm3d_dataset(seed * 1000 + 501, n_train, nom_cfg)
        ev_nom = generate_arm3d_dataset(seed * 1000 + 502, n_eval, nom_cfg)
        audit_arm3d_integrity(tr_nom, ev_nom, require_unique_paths=True)
        expl = _collect_exploratory_arm3d("push", seed * 1000 + 503, n_resets=24, horizon=14)
        obs_dim, act_dim = nom_cfg.obs_dim, nom_cfg.action_dim

    dom_seed_off = 400 if is_pc else 500
    recipe, mcfg, enc, proj, mqr_params = _build_strict_parity_v3_kwargs(
        obs_dim, act_dim, seed=seed * 100 + dom_seed_off + 1
    )
    mqr_model = train_zero_v3_world_model(
        tr_nom,
        mcfg,
        seed=seed * 100 + dom_seed_off + 1,
        steps=steps,
        batch_size=24,
        lr=recipe.lr,
        weight_decay=recipe.weight_decay,
        exploratory_transitions=expl,
        encoder=enc,
        projector=proj,
    )
    snap_mqr = [p.detach().clone() for p in mqr_model.parameters()]

    intact_cfg = match_hidden_dim_v2("intact_sadl_direct", mqr_params, recipe)
    intact_model = _train_sota_v2_with_expl(
        tr_nom, intact_cfg, expl_np=expl, seed=seed * 100 + dom_seed_off + 2, steps=steps
    )
    assert count_parameters(intact_model) >= mqr_params

    nom_mqr = _eval_zero_any(mqr_model, nom_env, ev_nom, mode="direct", seed=seed + 10)
    nom_intact = _eval_sota_v2_any(intact_model, nom_env, ev_nom, inference_mode="direct", seed=seed + 11)
    nom_mqr_succ = float(nom_mqr["success_rate"])
    nom_intact_succ = float(nom_intact["success_rate"])

    anchors = extract_nominal_anchors(mqr_model, tr_nom[: min(32, len(tr_nom))], seed=seed * 100 + dom_seed_off + 5)
    bank = SurpriseRoutedContinualBank(mqr_model)
    bank.calibrate_nominal_surprise(tr_nom[: min(32, len(tr_nom))])
    bank_sets: Dict[str, Tuple[Any, Sequence[Any]]] = {
        "nominal": (PushCubeV2Env(nom_cfg) if is_pc else Arm3DEnv(nom_cfg), ev_nom)
    }

    lora_rank = _matched_lora_rank(act_dim, max_params=128)
    lora_bank: Dict[str, Any] = {}
    seq_ft_model = copy.deepcopy(intact_model)
    standalone_shifts: Dict[str, Dict[str, Any]] = {}
    shift_envs_qrys: Dict[str, Tuple[Any, Sequence[Any]]] = {}

    for idx_s, sname in enumerate(shifts):
        if is_pc:
            scfg: Any = PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS[sname])
            senv: Any = PushCubeV2Env(scfg)
            sup_all = generate_pushcube_v2_dataset(seed * 1000 + dom_seed_off + 20 + idx_s * 2, max(n_sup_k0, n_sup_k4), scfg)
            qry = generate_pushcube_v2_dataset(seed * 1000 + dom_seed_off + 21 + idx_s * 2, n_eval, scfg)
            audit_dataset_integrity(sup_all, qry, require_unique_paths=True)
        else:
            scfg = Arm3DConfig(task="push", **ARM3D_SHIFTS[sname])
            senv = Arm3DEnv(scfg)
            sup_all = generate_arm3d_dataset(seed * 1000 + dom_seed_off + 20 + idx_s * 2, max(n_sup_k0, n_sup_k4), scfg)
            qry = generate_arm3d_dataset(seed * 1000 + dom_seed_off + 21 + idx_s * 2, n_eval, scfg)
            audit_arm3d_integrity(sup_all, qry, require_unique_paths=True)

        shift_envs_qrys[sname] = (senv, qry)
        sup_k4 = sup_all[:n_sup_k4]
        unlab = collect_unlabeled_target_rollouts_v3(
            mqr_model, senv, _scrub_expert_labels(sup_all[:n_sup_k0]), seed=seed * 100 + dom_seed_off + 30 + idx_s
        )
        unlab_np = _unlabeled_batch_to_np(unlab)

        def _make_nom_env() -> Any:
            return PushCubeV2Env(nom_cfg) if is_pc else Arm3DEnv(nom_cfg)

        # 1) Standalone AnchorProtectedContactLoRA (K=4, zero task ID!)
        ad_cl = adapt_contact_lora(mqr_model, sup_k4, anchors, seed=seed * 100 + dom_seed_off + 40 + idx_s)
        ev_cl_t = _eval_zero_any(mqr_model, senv, qry, adapter=ad_cl, seed=seed + 200 + idx_s)
        ev_cl_o = _eval_zero_any(mqr_model, _make_nom_env(), ev_nom, adapter=ad_cl, seed=seed + 210 + idx_s)
        comp_cl = ad_cl.to_compact_adapter(sname)
        assert comp_cl.param_count() <= 128, f"Compact adapter exceeded 128p: {comp_cl.param_count()}"
        bank.register_adapter(sname, comp_cl)
        bank_sets[sname] = (senv, qry)

        # 2) Standalone Contact-LoRA K=0 Residual
        ad_cl0 = adapt_contact_zero_expert(mqr_model, unlab, anchors, seed=seed * 100 + dom_seed_off + 45 + idx_s)
        ev_cl0_t = _eval_zero_any(mqr_model, senv, qry, adapter=ad_cl0, seed=seed + 220 + idx_s)
        ev_cl0_o = _eval_zero_any(mqr_model, _make_nom_env(), ev_nom, adapter=ad_cl0, seed=seed + 225 + idx_s)

        # 3) Fast v3 zero_adapt_v3 K=4
        ad_v3 = adapt_fewshot_v3(mqr_model, sup_k4, seed=seed * 100 + dom_seed_off + 50 + idx_s)
        ev_v3_t = _eval_zero_any(mqr_model, senv, qry, adapter=ad_v3, seed=seed + 230 + idx_s)

        # 4) Unconstrained Base+LoRA K=4 (shows catastrophic forgetting without anchor guard!)
        _seed_everything(seed * 100 + dom_seed_off + 55 + idx_s)
        lora_ad, lora_ms = adapt_base_lora(intact_model, _as_v2_compat(sup_k4), rank=lora_rank, steps=80, lr=1e-2)
        ev_lora_t = _eval_sota_v2_any(lora_ad, senv, qry, seed=seed + 240 + idx_s)
        ev_lora_o = _eval_sota_v2_any(lora_ad, _make_nom_env(), ev_nom, seed=seed + 245 + idx_s)
        lora_bank[sname] = lora_ad

        # 5) Supervised JEPA-TTT / INTACT-FT K=4
        _seed_everything(seed * 100 + dom_seed_off + 60 + idx_s)
        ttt_sup, ttt_sup_ms = adapt_jepa_ttt_supervised(intact_model, _as_v2_compat(sup_k4), steps=70, lr=5e-3)
        ev_sup_t = _eval_sota_v2_any(ttt_sup, senv, qry, inference_mode="direct", seed=seed + 250 + idx_s)
        ev_sup_o = _eval_sota_v2_any(ttt_sup, _make_nom_env(), ev_nom, inference_mode="direct", seed=seed + 255 + idx_s)

        # 6) True Self-Sup JEPA-TTT K=0 on exact same unlabeled batch
        _seed_everything(seed * 100 + dom_seed_off + 65 + idx_s)
        ttt_self, ttt_self_ms = adapt_jepa_ttt_selfsup(intact_model, unlab_np, steps=80, lr=5e-3)
        ev_self_t = _eval_sota_v2_any(ttt_self, senv, qry, inference_mode="guarded", seed=seed + 260 + idx_s)
        ev_self_o = _eval_sota_v2_any(ttt_self, _make_nom_env(), ev_nom, inference_mode="guarded", seed=seed + 265 + idx_s)

        # Sequential continual supervised FT accumulation
        _seed_everything(seed * 100 + dom_seed_off + 70 + idx_s)
        seq_ft_model, _ = adapt_jepa_ttt_supervised(seq_ft_model, _as_v2_compat(sup_k4), steps=60, lr=4e-3)

        row: Dict[str, Any] = {
            "mqr_contact_lora_k4": {
                "target": float(ev_cl_t["success_rate"]),
                "old": float(ev_cl_o["success_rate"]),
                "f_old": float(max(0.0, nom_mqr_succ - float(ev_cl_o["success_rate"]))),
                "anchor_max_dev": float(ad_cl.diagnostics()["final_anchor_max_dev"]),
                "adapt_ms": float(ad_cl.diagnostics()["adapt_ms"]),
                "compact_params": int(comp_cl.param_count()),
            },
            "mqr_contact_lora_k0": {
                "target": float(ev_cl0_t["success_rate"]),
                "old": float(ev_cl0_o["success_rate"]),
                "f_old": float(max(0.0, nom_mqr_succ - float(ev_cl0_o["success_rate"]))),
                "adapt_ms": float(ad_cl0.diagnostics()["adapt_ms"]),
            },
            "mqr_zero_adapt_v3_k4": {
                "target": float(ev_v3_t["success_rate"]),
                "adapt_ms": float(ad_v3.diagnostics()["adapt_ms"]),
            },
            "unconstrained_base_lora_k4": {
                "target": float(ev_lora_t["success_rate"]),
                "old": float(ev_lora_o["success_rate"]),
                "f_old": float(max(0.0, nom_intact_succ - float(ev_lora_o["success_rate"]))),
                "adapt_ms": float(lora_ms),
                "adapter_params": int(lora_ad.adapter_param_count()),
            },
            "intact_ft_sup_ttt_k4": {
                "target": float(ev_sup_t["success_rate"]),
                "old": float(ev_sup_o["success_rate"]),
                "f_old": float(max(0.0, nom_intact_succ - float(ev_sup_o["success_rate"]))),
                "adapt_ms": float(ttt_sup_ms),
            },
            "selfsup_jepa_ttt_k0": {
                "target": float(ev_self_t["success_rate"]),
                "old": float(ev_self_o["success_rate"]),
                "f_old": float(max(0.0, nom_intact_succ - float(ev_self_o["success_rate"]))),
                "adapt_ms": float(ttt_self_ms),
            },
        }
        # Optional v2 zero_adapt direct comparison on 2D PushCube-v2
        if is_pc:
            ad_v2 = adapt_fewshot_v2(mqr_model, sup_k4, seed=seed * 100 + dom_seed_off + 75 + idx_s)
            ev_v2_t = _eval_zero_any(mqr_model, senv, qry, adapter=ad_v2, seed=seed + 275 + idx_s)
            row["mqr_zero_adapt_v2_k4"] = {
                "target": float(ev_v2_t["success_rate"]),
                "adapt_ms": float(ad_v2.diagnostics().get("adapt_ms", 0.0)),
            }

        standalone_shifts[sname] = row

    # Part 3B: Mixed Continual Stream (Task-ID-Free Bank vs Base+LoRA Unrouted/Oracle vs Continual FT)
    bank_res = bank.evaluate_mixed_continual_stream(
        bank_sets, nominal_key="nominal", nominal_solo_success=nom_mqr_succ, seed=seed * 100 + dom_seed_off + 80
    )

    last_lora = lora_bank[shifts[-1]]
    lora_unr_old = _eval_sota_v2_any(last_lora, PushCubeV2Env(nom_cfg) if is_pc else Arm3DEnv(nom_cfg), ev_nom, seed=seed + 301)
    lora_unr_sh = [
        float(_eval_sota_v2_any(last_lora, senv, qry, seed=seed + 310 + j)["success_rate"])
        for j, (senv, qry) in enumerate(shift_envs_qrys.values())
    ]
    lora_orc_sh = [
        float(_eval_sota_v2_any(lora_bank[sn], senv, qry, seed=seed + 320 + j)["success_rate"])
        for j, (sn, (senv, qry)) in enumerate(shift_envs_qrys.items())
    ]
    lora_bytes = int(sum(ad.adapter_param_count() * 4 for ad in lora_bank.values()))

    ft_old = _eval_sota_v2_any(
        seq_ft_model, PushCubeV2Env(nom_cfg) if is_pc else Arm3DEnv(nom_cfg), ev_nom, inference_mode="direct", seed=seed + 330
    )
    ft_sh = [
        float(_eval_sota_v2_any(seq_ft_model, senv, qry, inference_mode="direct", seed=seed + 340 + j)["success_rate"])
        for j, (senv, qry) in enumerate(shift_envs_qrys.values())
    ]

    continual_methods = {
        "mqr_continual_bank_contact_lora": {
            "shifted_success": float(bank_res["shifted_success_mean"]),
            "old_success_task_id_free": float(bank_res["old_success_task_id_free"]),
            "true_task_id_free_f_old": float(bank_res["true_task_id_free_f_old"]),
            "routing_acc": float(bank_res["regime_routing_acc"]),
            "old_false_activation_rate": float(bank_res["old_false_activation_rate"]),
            "storage_bytes": int(bank_res["storage_bytes"]),
            "step_latency_ms": float(bank_res["mean_step_latency_ms"]),
        },
        "base_lora_unrouted": {
            "shifted_success": float(np.mean(lora_unr_sh)),
            "old_success_task_id_free": float(lora_unr_old["success_rate"]),
            "true_task_id_free_f_old": float(max(0.0, nom_intact_succ - float(lora_unr_old["success_rate"]))),
            "routing_acc": float(1.0 / (len(shifts) + 1)),
            "old_false_activation_rate": 1.0,
            "storage_bytes": lora_bytes,
            "step_latency_ms": float(lora_unr_old["policy_latency_ms"]),
        },
        "base_lora_oracle_id": {
            "shifted_success": float(np.mean(lora_orc_sh)),
            "old_success_task_id_free": nom_intact_succ,
            "true_task_id_free_f_old": 0.0,
            "routing_acc": 1.0,
            "old_false_activation_rate": 0.0,
            "storage_bytes": lora_bytes,
            "step_latency_ms": float(nom_intact["policy_latency_ms"]),
        },
        "continual_supervised_ft": {
            "shifted_success": float(np.mean(ft_sh)),
            "old_success_task_id_free": float(ft_old["success_rate"]),
            "true_task_id_free_f_old": float(max(0.0, nom_intact_succ - float(ft_old["success_rate"]))),
            "routing_acc": 0.0,
            "old_false_activation_rate": 1.0,
            "storage_bytes": int(count_parameters(seq_ft_model) * 4),
            "step_latency_ms": float(ft_old["policy_latency_ms"]),
        },
    }

    max_backbone_diff = max(
        float((p0 - p1).abs().max().item()) for p0, p1 in zip(snap_mqr, mqr_model.parameters())
    )
    assert max_backbone_diff < 1e-9, f"Frozen backbone mutation detected in Suite V3 ({domain}): {max_backbone_diff}"
    return {
        "domain": domain,
        "seed": seed,
        "nominal_mqr_success": nom_mqr_succ,
        "nominal_intact_success": nom_intact_succ,
        "max_backbone_diff": max_backbone_diff,
        "standalone_shifts": standalone_shifts,
        "continual": continual_methods,
        "elapsed_s": float(time.perf_counter() - t0),
    }


def _worker_suite_v3_speed_curve(job: Dict[str, Any]) -> Dict[str, Any]:
    """Uncontended single-thread (``OMP_NUM_THREADS=1``) CPU wall-clock ``adapt_ms`` benchmark across ``K=0..16``."""
    from mqr.jepa.benchmark_v2 import PUSHCUBE_V2_SHIFTS, PushCubeV2Config, PushCubeV2Env, generate_pushcube_v2_dataset
    from mqr.jepa.contact_lora import adapt_contact_lora, adapt_contact_zero_expert, extract_nominal_anchors
    from mqr.jepa.mujoco_arm3d import ARM3D_SHIFTS, Arm3DConfig, Arm3DEnv, generate_arm3d_dataset
    from mqr.jepa.zero_adapt import adapt_fewshot_v2
    from mqr.jepa.zero_adapt import adapt_zero_expert as adapt_zero_expert_v2
    from mqr.jepa.zero_adapt_v3 import (
        adapt_fewshot_v3,
        adapt_zero_expert_v3,
        collect_unlabeled_target_rollouts_v3,
    )
    from mqr.jepa.zero_fusion_v3 import MQRJEPAZeroV3WorldModel

    torch.set_num_threads(1)
    seed = int(job["seed"])
    out: Dict[str, Dict[str, Dict[str, float]]] = {}

    for domain in ("pushcube_v2", "arm3d_push"):
        if domain == "pushcube_v2":
            nom_cfg: Any = PushCubeV2Config(mode="markov")
            sh_cfg: Any = PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS["heavy_rubber"])
            sh_env: Any = PushCubeV2Env(sh_cfg)
            nom_eps = generate_pushcube_v2_dataset(seed * 1000 + 801, 16, nom_cfg)
            sup_16 = generate_pushcube_v2_dataset(seed * 1000 + 802, 16, sh_cfg)
            obs_dim, act_dim = nom_cfg.obs_dim, 2
        else:
            nom_cfg = Arm3DConfig(task="push")
            sh_cfg = Arm3DConfig(task="push", **ARM3D_SHIFTS["heavy_rubber"])
            sh_env = Arm3DEnv(sh_cfg)
            nom_eps = generate_arm3d_dataset(seed * 1000 + 811, 16, nom_cfg)
            sup_16 = generate_arm3d_dataset(seed * 1000 + 812, 16, sh_cfg)
            obs_dim, act_dim = nom_cfg.obs_dim, nom_cfg.action_dim

        _, mcfg, enc, proj, _ = _build_strict_parity_v3_kwargs(obs_dim, act_dim, seed=seed * 100 + 850)
        model = MQRJEPAZeroV3WorldModel(mcfg, encoder=enc, projector=proj).eval()
        anchors = extract_nominal_anchors(model, nom_eps, seed=seed * 100 + 851)
        unlab = collect_unlabeled_target_rollouts_v3(
            model, sh_env, _scrub_expert_labels(sup_16[:6]), seed=seed * 100 + 852
        )

        # Warmup one tiny call so JIT / allocator caches stabilize
        _ = adapt_zero_expert_v3(model, unlab, seed=seed + 1)

        dom_curve: Dict[str, Dict[str, float]] = {"zero_adapt_v3": {}, "contact_lora": {}}
        if domain == "pushcube_v2":
            dom_curve["zero_adapt_v2"] = {}

        for k in ADAPT_K_GRID:
            k_key = f"K={k}"
            if k == 0:
                ad3 = adapt_zero_expert_v3(model, unlab, seed=seed * 10 + 1)
                dom_curve["zero_adapt_v3"][k_key] = float(ad3.diagnostics()["adapt_ms"])
                adc = adapt_contact_zero_expert(model, unlab, anchors, seed=seed * 10 + 2)
                dom_curve["contact_lora"][k_key] = float(adc.diagnostics()["adapt_ms"])
                if domain == "pushcube_v2":
                    ad2 = adapt_zero_expert_v2(model, unlab, seed=seed * 10 + 3)
                    dom_curve["zero_adapt_v2"][k_key] = float(ad2.diagnostics()["adapt_ms"])
            else:
                ad3 = adapt_fewshot_v3(model, sup_16[:k], seed=seed * 10 + 10 + k)
                dom_curve["zero_adapt_v3"][k_key] = float(ad3.diagnostics()["adapt_ms"])
                adc = adapt_contact_lora(model, sup_16[:k], anchors, seed=seed * 10 + 30 + k)
                dom_curve["contact_lora"][k_key] = float(adc.diagnostics()["adapt_ms"])
                if domain == "pushcube_v2":
                    ad2 = adapt_fewshot_v2(model, sup_16[:k], seed=seed * 10 + 50 + k)
                    dom_curve["zero_adapt_v2"][k_key] = float(ad2.diagnostics()["adapt_ms"])
        out[domain] = dom_curve

    return {"seed": seed, "domains": out}


# ---------------------------------------------------------------------------
# Suite V4 Worker (Fixed Reacher-v2 Base Verification + Downstream Transfer/Continual)
# ---------------------------------------------------------------------------


def _worker_suite_v4_seed(job: Dict[str, Any]) -> Dict[str, Any]:
    """Verify fixed ``Reacher-v2`` Markov base (v3 vs v2 vs SOTA) + downstream shift transfer & continual bank."""
    from mqr.jepa.benchmark_v2 import (
        REACHER_V2_SHIFTS,
        ReacherV2Config,
        ReacherV2Env,
        audit_dataset_integrity,
        generate_reacher_v2_dataset,
    )
    from mqr.jepa.contact_lora import adapt_contact_lora, extract_nominal_anchors
    from mqr.jepa.sota_baselines_v2 import (
        adapt_base_lora,
        adapt_jepa_ttt_selfsup,
        adapt_jepa_ttt_supervised,
        count_parameters,
        match_hidden_dim_v2,
    )
    from mqr.jepa.zero_adapt import adapt_zero_expert as adapt_zero_expert_v2
    from mqr.jepa.zero_adapt_v3 import (
        adapt_fewshot_v3,
        adapt_zero_expert_v3,
        collect_unlabeled_target_rollouts_v3,
    )
    from mqr.jepa.zero_continual import SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion import MQRJEPAZeroConfig, train_zero_world_model
    from mqr.jepa.zero_fusion_v3 import train_zero_v3_world_model

    seed = int(job["seed"])
    shifts = tuple(job["shifts"])
    n_train = int(job["n_train"])
    n_eval = int(job["n_eval"])
    n_sup_k0 = int(job["n_sup_k0"])
    n_sup_k4 = int(job["n_sup_k4"])
    steps = int(job["steps"])
    t0 = time.perf_counter()

    nom_cfg = ReacherV2Config(mode="markov")
    nom_env = ReacherV2Env(nom_cfg)
    tr_nom = generate_reacher_v2_dataset(seed * 1000 + 601, n_train, nom_cfg)
    ev_nom = generate_reacher_v2_dataset(seed * 1000 + 602, n_eval, nom_cfg)
    audit_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)
    expl = _collect_exploratory_2d("reacher", seed * 1000 + 603, n_resets=28, horizon=16)

    # 1) MQR-JEPA-Zero-v3 (Fixed Reacher-v2 Markov base!)
    recipe, mcfg_v3, enc_v3, proj_v3, mqr_params = _build_strict_parity_v3_kwargs(
        nom_cfg.obs_dim, 2, seed=seed * 100 + 601
    )
    m_v3 = train_zero_v3_world_model(
        tr_nom,
        mcfg_v3,
        seed=seed * 100 + 601,
        steps=steps,
        batch_size=24,
        lr=recipe.lr,
        weight_decay=recipe.weight_decay,
        exploratory_transitions=expl,
        encoder=enc_v3,
        projector=proj_v3,
    )
    snap_v3 = [p.detach().clone() for p in m_v3.parameters()]

    # 2) Direct v2 baseline (`zero_fusion.py`) to verify exact Reacher-v2 base fix delta!
    from mqr.jepa.sota_baselines_v2 import build_shared_encoder_projector

    _seed_everything(seed * 100 + 602)
    enc_v2, proj_v2 = build_shared_encoder_projector(recipe)
    mcfg_v2 = MQRJEPAZeroConfig.from_shared_recipe(recipe)
    mcfg_v2.w_counterfactual = 0.0
    m_v2 = train_zero_world_model(
        tr_nom,
        mcfg_v2,
        seed=seed * 100 + 602,
        steps=steps,
        batch_size=24,
        lr=recipe.lr,
        weight_decay=recipe.weight_decay,
        exploratory_transitions=expl,
        encoder=enc_v2,
        projector=proj_v2,
    )

    param_audit: Dict[str, int] = {
        "mqr_jepa_zero_v3": mqr_params,
        "mqr_jepa_zero_v2": int(m_v2.parameter_count()),
    }
    nominal_res: Dict[str, Dict[str, float]] = {
        "mqr_jepa_zero_v3": _eval_zero_any(m_v3, nom_env, ev_nom, mode="direct", seed=seed + 10),
        "mqr_jepa_zero_v2": _eval_zero_any(m_v2, nom_env, ev_nom, mode="direct", seed=seed + 11),
    }

    sota_models: Dict[str, Any] = {}
    for idx_b, kind in enumerate(("intact_sadl_direct", "memjepa_gru", "lewm_cem")):
        bcfg = match_hidden_dim_v2(kind, mqr_params, recipe)
        bm = _train_sota_v2_with_expl(
            tr_nom, bcfg, expl_np=expl, seed=seed * 100 + 610 + idx_b, steps=steps
        )
        p_b = int(count_parameters(bm))
        assert p_b >= mqr_params, f"Suite V4 parity breach: {kind} {p_b} < {mqr_params}"
        param_audit[kind] = p_b
        sota_models[kind] = bm
        nominal_res[kind] = _eval_sota_v2_any(bm, nom_env, ev_nom, seed=seed + 20 + idx_b)

    # 3) Downstream Transfer & Task-ID-Free Continual Bank on Reacher-v2 shifts
    intact_base = sota_models["intact_sadl_direct"]
    nom_v3_succ = float(nominal_res["mqr_jepa_zero_v3"]["success_rate"])
    nom_intact_succ = float(nominal_res["intact_sadl_direct"]["success_rate"])
    anchors = extract_nominal_anchors(m_v3, tr_nom[:32], seed=seed * 100 + 620)

    bank = SurpriseRoutedContinualBank(m_v3)
    bank.calibrate_nominal_surprise(tr_nom[:32])
    bank_sets: Dict[str, Tuple[Any, Sequence[Any]]] = {"nominal": (ReacherV2Env(nom_cfg), ev_nom)}

    lora_bank: Dict[str, Any] = {}
    seq_ft_model = copy.deepcopy(intact_base)
    shift_res: Dict[str, Dict[str, Any]] = {}
    shift_envs_qrys: Dict[str, Tuple[Any, Sequence[Any]]] = {}

    for idx_s, sname in enumerate(shifts):
        scfg = ReacherV2Config(mode="markov", **REACHER_V2_SHIFTS[sname])
        senv = ReacherV2Env(scfg)
        sup_all = generate_reacher_v2_dataset(seed * 1000 + 630 + idx_s * 2, max(n_sup_k0, n_sup_k4), scfg)
        qry = generate_reacher_v2_dataset(seed * 1000 + 631 + idx_s * 2, n_eval, scfg)
        audit_dataset_integrity(sup_all, qry, require_unique_paths=True)
        shift_envs_qrys[sname] = (senv, qry)

        sup_k4 = sup_all[:n_sup_k4]
        unlab = collect_unlabeled_target_rollouts_v3(
            m_v3, senv, _scrub_expert_labels(sup_all[:n_sup_k0]), seed=seed * 100 + 640 + idx_s
        )
        unlab_np = _unlabeled_batch_to_np(unlab)

        # K=0: MQR v3 vs MQR v2 vs True Self-Sup JEPA-TTT (exact same unlabeled transitions!)
        ad_v3_k0 = adapt_zero_expert_v3(m_v3, unlab, seed=seed * 100 + 650 + idx_s)
        ev_v3_k0 = _eval_zero_any(m_v3, senv, qry, adapter=ad_v3_k0, seed=seed + 100 + idx_s)

        ad_v2_k0 = adapt_zero_expert_v2(m_v2, unlab, seed=seed * 100 + 655 + idx_s)
        ev_v2_k0 = _eval_zero_any(m_v2, senv, qry, adapter=ad_v2_k0, seed=seed + 105 + idx_s)

        _seed_everything(seed * 100 + 660 + idx_s)
        ttt_self, ttt_self_ms = adapt_jepa_ttt_selfsup(intact_base, unlab_np, steps=80, lr=5e-3)
        ev_ttt_self = _eval_sota_v2_any(ttt_self, senv, qry, inference_mode="guarded", seed=seed + 110 + idx_s)

        # K=4: MQR v3, MQR Contact-LoRA, Supervised JEPA-TTT, Base+LoRA
        ad_v3_k4 = adapt_fewshot_v3(m_v3, sup_k4, seed=seed * 100 + 665 + idx_s)
        ev_v3_k4 = _eval_zero_any(m_v3, senv, qry, adapter=ad_v3_k4, seed=seed + 115 + idx_s)

        ad_cl_k4 = adapt_contact_lora(m_v3, sup_k4, anchors, seed=seed * 100 + 670 + idx_s)
        ev_cl_k4 = _eval_zero_any(m_v3, senv, qry, adapter=ad_cl_k4, seed=seed + 120 + idx_s)
        ev_cl_old = _eval_zero_any(m_v3, ReacherV2Env(nom_cfg), ev_nom, adapter=ad_cl_k4, seed=seed + 125 + idx_s)

        _seed_everything(seed * 100 + 675 + idx_s)
        ttt_sup, ttt_sup_ms = adapt_jepa_ttt_supervised(intact_base, sup_k4, steps=70, lr=5e-3)
        ev_ttt_sup = _eval_sota_v2_any(ttt_sup, senv, qry, inference_mode="direct", seed=seed + 130 + idx_s)

        _seed_everything(seed * 100 + 680 + idx_s)
        lora_ad, lora_ms = adapt_base_lora(intact_base, sup_k4, rank=3, steps=80, lr=1e-2)
        ev_lora = _eval_sota_v2_any(lora_ad, senv, qry, seed=seed + 135 + idx_s)
        lora_bank[sname] = lora_ad

        _seed_everything(seed * 100 + 685 + idx_s)
        seq_ft_model, _ = adapt_jepa_ttt_supervised(seq_ft_model, sup_k4, steps=60, lr=4e-3)

        # Register compact K=0 adapter (or K=4 v3 compact adapter) into task-ID-free bank
        comp = ad_v3_k0.to_compact_adapter(sname)
        assert comp.param_count() <= 128
        bank.register_adapter(sname, comp)
        bank_sets[sname] = (senv, qry)

        shift_res[sname] = {
            "mqr_v3_k0": {"target": float(ev_v3_k0["success_rate"]), "adapt_ms": float(ad_v3_k0.diagnostics()["adapt_ms"])},
            "mqr_v2_k0": {"target": float(ev_v2_k0["success_rate"]), "adapt_ms": float(ad_v2_k0.diagnostics()["adapt_ms"])},
            "jepa_ttt_selfsup_k0": {"target": float(ev_ttt_self["success_rate"]), "adapt_ms": float(ttt_self_ms)},
            "mqr_v3_k4": {"target": float(ev_v3_k4["success_rate"]), "adapt_ms": float(ad_v3_k4.diagnostics()["adapt_ms"])},
            "mqr_contact_lora_k4": {
                "target": float(ev_cl_k4["success_rate"]),
                "old": float(ev_cl_old["success_rate"]),
                "f_old": float(max(0.0, nom_v3_succ - float(ev_cl_old["success_rate"]))),
                "adapt_ms": float(ad_cl_k4.diagnostics()["adapt_ms"]),
            },
            "jepa_ttt_sup_k4": {"target": float(ev_ttt_sup["success_rate"]), "adapt_ms": float(ttt_sup_ms)},
            "base_lora_k4": {"target": float(ev_lora["success_rate"]), "adapt_ms": float(lora_ms)},
        }

    bank_res = bank.evaluate_mixed_continual_stream(
        bank_sets, nominal_key="nominal", nominal_solo_success=nom_v3_succ, seed=seed * 100 + 690
    )
    last_lora = lora_bank[shifts[-1]]
    lora_unr_old = _eval_sota_v2_any(last_lora, ReacherV2Env(nom_cfg), ev_nom, seed=seed + 201)
    lora_unr_sh = [
        float(_eval_sota_v2_any(last_lora, senv, qry, seed=seed + 210 + j)["success_rate"])
        for j, (senv, qry) in enumerate(shift_envs_qrys.values())
    ]
    lora_orc_sh = [
        float(_eval_sota_v2_any(lora_bank[sn], senv, qry, seed=seed + 220 + j)["success_rate"])
        for j, (sn, (senv, qry)) in enumerate(shift_envs_qrys.items())
    ]
    ft_old = _eval_sota_v2_any(seq_ft_model, ReacherV2Env(nom_cfg), ev_nom, inference_mode="direct", seed=seed + 230)
    ft_sh = [
        float(_eval_sota_v2_any(seq_ft_model, senv, qry, inference_mode="direct", seed=seed + 240 + j)["success_rate"])
        for j, (senv, qry) in enumerate(shift_envs_qrys.values())
    ]

    continual = {
        "mqr_v3_continual_bank": {
            "shifted_success": float(bank_res["shifted_success_mean"]),
            "old_success_task_id_free": float(bank_res["old_success_task_id_free"]),
            "true_task_id_free_f_old": float(bank_res["true_task_id_free_f_old"]),
            "routing_acc": float(bank_res["regime_routing_acc"]),
            "old_false_activation_rate": float(bank_res["old_false_activation_rate"]),
            "storage_bytes": int(bank_res["storage_bytes"]),
        },
        "base_lora_unrouted": {
            "shifted_success": float(np.mean(lora_unr_sh)),
            "old_success_task_id_free": float(lora_unr_old["success_rate"]),
            "true_task_id_free_f_old": float(max(0.0, nom_intact_succ - float(lora_unr_old["success_rate"]))),
            "routing_acc": float(1.0 / (len(shifts) + 1)),
            "old_false_activation_rate": 1.0,
            "storage_bytes": int(sum(ad.adapter_param_count() * 4 for ad in lora_bank.values())),
        },
        "base_lora_oracle_id": {
            "shifted_success": float(np.mean(lora_orc_sh)),
            "old_success_task_id_free": nom_intact_succ,
            "true_task_id_free_f_old": 0.0,
            "routing_acc": 1.0,
            "old_false_activation_rate": 0.0,
            "storage_bytes": int(sum(ad.adapter_param_count() * 4 for ad in lora_bank.values())),
        },
        "continual_supervised_ft": {
            "shifted_success": float(np.mean(ft_sh)),
            "old_success_task_id_free": float(ft_old["success_rate"]),
            "true_task_id_free_f_old": float(max(0.0, nom_intact_succ - float(ft_old["success_rate"]))),
            "routing_acc": 0.0,
            "old_false_activation_rate": 1.0,
            "storage_bytes": int(count_parameters(seq_ft_model) * 4),
        },
    }

    max_backbone_diff = max(
        float((p0 - p1).abs().max().item()) for p0, p1 in zip(snap_v3, m_v3.parameters())
    )
    assert max_backbone_diff < 1e-9, f"Frozen backbone mutation detected in Suite V4: {max_backbone_diff}"
    return {
        "seed": seed,
        "param_audit": param_audit,
        "max_backbone_diff": max_backbone_diff,
        "nominal": nominal_res,
        "shifts": shift_res,
        "continual": continual,
        "elapsed_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Aggregators (Exact Seed-Clustered Statistics + Holm-Bonferroni + per_seed)
# ---------------------------------------------------------------------------


def _attach_holm(comps: Dict[str, Dict[str, Any]]) -> None:
    pvals = {k: float(v["p_exact_signflip"]) for k, v in comps.items()}
    for k, padj in holm_bonferroni(pvals).items():
        comps[k]["p_holm"] = padj


def _aggregate_suite_v1(raw: List[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for row in raw:
        by_dom.setdefault(row["domain"], []).append(row)

    cells: Dict[str, Any] = {}
    param_audit: Dict[str, Dict[str, int]] = {}
    max_vram_mb = max((float(r["max_vram_mb"]) for r in raw), default=0.0)

    macro_all_by_m: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in SUITE_V1_METHODS}
    macro_48_by_m: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in SUITE_V1_METHODS}
    sadl_ablation_cells: Dict[str, Any] = {}

    for dom, rows in sorted(by_dom.items()):
        param_audit[dom] = rows[0]["param_audit"]
        delays = sorted(rows[0]["delays"].keys())
        for dkey in delays:
            cell_name = f"{dom}_{dkey}"
            m_summary: Dict[str, Any] = {}
            succ_by_m: Dict[str, Dict[int, float]] = {}

            for m in SUITE_V1_METHODS:
                s_map = {int(r["seed"]): float(r["delays"][dkey][m]["success_rate"]) for r in rows if m in r["delays"][dkey]}
                if not s_map:
                    continue
                succ_by_m[m] = s_map
                for s, val in s_map.items():
                    macro_all_by_m[m][s].append(val)
                    if dkey == "L48":
                        macro_48_by_m[m][s].append(val)

                blk: Dict[str, Any] = {"success": scalar_seed_stats(s_map)}
                for metric in (
                    "lifted_rate",
                    "grasped_rate",
                    "eff_rank_h",
                    "eff_rank_z",
                    "transmission",
                    "shuffled_null_gap",
                    "saturated_null",
                    "policy_latency_ms",
                    "policy_hz",
                    "closed_loop_step_ms",
                    "closed_loop_hz",
                    "peak_vram_mb",
                    "regime_acc",
                    "ttt_adapt_ms",
                ):
                    m_vals = {
                        int(r["seed"]): float(r["delays"][dkey][m][metric])
                        for r in rows
                        if m in r["delays"][dkey] and metric in r["delays"][dkey][m]
                    }
                    if m_vals:
                        blk[metric] = scalar_seed_stats(m_vals)
                blk["param_count"] = float(
                    np.mean([float(r["delays"][dkey][m].get("param_count", 0.0)) for r in rows if m in r["delays"][dkey]])
                )
                m_summary[m] = blk

            comps: Dict[str, Dict[str, Any]] = {}
            mqr_s = succ_by_m.get("visual_mqr_cnn_sadl", {})
            for m, sm in succ_by_m.items():
                if m != "visual_mqr_cnn_sadl" and mqr_s:
                    comps[f"mqr_cnn_vs_{m}"] = paired_seed_summary(mqr_s, sm)
            _attach_holm(comps)
            cells[cell_name] = {"methods": m_summary, "mqr_cnn_vs_baselines": comps}

            # Direct Pixel-Space SADL Collapse Ablation Summary (SADL vs No-SADL)
            if "visual_intact_nosadl" in succ_by_m and "visual_mqr_cnn_sadl" in succ_by_m:
                sadl_ablation_cells[cell_name] = {
                    "mqr_cnn_sadl_vs_nosadl_success": paired_seed_summary(
                        succ_by_m["visual_mqr_cnn_sadl"], succ_by_m["visual_intact_nosadl"]
                    ),
                    "mqr_cnn_sadl_vs_nosadl_eff_rank_z": paired_seed_summary(
                        {int(r["seed"]): float(r["delays"][dkey]["visual_mqr_cnn_sadl"]["eff_rank_z"]) for r in rows},
                        {int(r["seed"]): float(r["delays"][dkey]["visual_intact_nosadl"]["eff_rank_z"]) for r in rows},
                    ),
                    "intact_sadl_vs_nosadl_eff_rank_z": paired_seed_summary(
                        {int(r["seed"]): float(r["delays"][dkey]["visual_intact_sadl"]["eff_rank_z"]) for r in rows},
                        {int(r["seed"]): float(r["delays"][dkey]["visual_intact_nosadl"]["eff_rank_z"]) for r in rows},
                    ),
                    "mqr_cnn_sadl_vs_nosadl_null_gap": paired_seed_summary(
                        {int(r["seed"]): float(r["delays"][dkey]["visual_mqr_cnn_sadl"]["shuffled_null_gap"]) for r in rows},
                        {int(r["seed"]): float(r["delays"][dkey]["visual_intact_nosadl"]["shuffled_null_gap"]) for r in rows},
                    ),
                }

    def _macro_block(m_lists: Dict[str, Dict[int, List[float]]]) -> Dict[str, Any]:
        m_seed: Dict[str, Dict[int, float]] = {}
        stats: Dict[str, Any] = {}
        for m in SUITE_V1_METHODS:
            vals = {s: float(np.mean(m_lists[m][s])) for s in seeds if m_lists[m][s]}
            if vals:
                m_seed[m] = vals
                stats[m] = scalar_seed_stats(vals)
        comps: Dict[str, Dict[str, Any]] = {}
        mqr_s = m_seed.get("visual_mqr_cnn_sadl", {})
        for m, sm in m_seed.items():
            if m != "visual_mqr_cnn_sadl" and mqr_s:
                comps[f"mqr_cnn_vs_{m}"] = paired_seed_summary(mqr_s, sm)
        _attach_holm(comps)
        return {"methods": stats, "mqr_cnn_vs_baselines": comps}

    return {
        "param_audit": param_audit,
        "max_vram_mb": max_vram_mb,
        "macro_all_visual_cells": _macro_block(macro_all_by_m),
        "macro_zeroshot_16to48": _macro_block(macro_48_by_m),
        "pixel_sadl_collapse_ablation": sadl_ablation_cells,
        "cells": cells,
    }


def _aggregate_suite_v2(raw: List[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for r in raw:
        by_task.setdefault(r["task"], []).append(r)

    tasks_out: Dict[str, Any] = {}
    param_audit: Dict[str, Dict[str, int]] = {}
    max_bdiff = max((float(r["max_backbone_diff"]) for r in raw), default=0.0)

    shift_methods = (
        "mqr_v3_zeroshot",
        "intact_zeroshot",
        "mqr_v3_k0",
        "mqr_contact_lora_k0",
        "jepa_ttt_selfsup_k0",
        "mqr_v3_k4",
        "mqr_contact_lora_k4",
        "jepa_ttt_sup_k4",
        "base_lora_k4",
    )
    macro_shift_lists: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in shift_methods}

    for task, rows in sorted(by_task.items()):
        param_audit[task] = rows[0]["param_audit"]
        # Nominal summary
        nom_methods = list(rows[0]["nominal"].keys())
        nom_stats: Dict[str, Any] = {}
        nom_s_by_m: Dict[str, Dict[int, float]] = {}
        for m in nom_methods:
            sm = {int(r["seed"]): float(r["nominal"][m]["success_rate"]) for r in rows}
            nom_s_by_m[m] = sm
            nom_stats[m] = {
                "success": scalar_seed_stats(sm),
                "lifted_rate": scalar_seed_stats({int(r["seed"]): float(r["nominal"][m]["lifted_rate"]) for r in rows}),
                "collision_rate": scalar_seed_stats({int(r["seed"]): float(r["nominal"][m]["collision_rate"]) for r in rows}),
                "policy_latency_ms": scalar_seed_stats({int(r["seed"]): float(r["nominal"][m]["policy_latency_ms"]) for r in rows}),
                "closed_loop_hz": scalar_seed_stats({int(r["seed"]): float(r["nominal"][m]["closed_loop_hz"]) for r in rows}),
                "param_count": float(rows[0]["nominal"][m]["param_count"]),
            }
        nom_comps = {
            f"mqr_v3_vs_{m}": paired_seed_summary(nom_s_by_m["mqr_jepa_zero_v3"], nom_s_by_m[m])
            for m in nom_methods
            if m != "mqr_jepa_zero_v3"
        }
        _attach_holm(nom_comps)

        # Shift summary
        shifts_out: Dict[str, Any] = {}
        for sname in sorted(rows[0]["shifts"].keys()):
            sm_blk: Dict[str, Any] = {}
            s_by_m: Dict[str, Dict[int, float]] = {}
            for m in shift_methods:
                vals = {int(r["seed"]): float(r["shifts"][sname][m]["target"]) for r in rows}
                s_by_m[m] = vals
                for s, v in vals.items():
                    macro_shift_lists[m][s].append(v)
                entry: Dict[str, Any] = {
                    "target": scalar_seed_stats(vals),
                    "lifted": scalar_seed_stats({int(r["seed"]): float(r["shifts"][sname][m]["lifted"]) for r in rows}),
                }
                for extra_k in ("old", "f_old", "anchor_max_dev", "adapt_ms"):
                    if extra_k in rows[0]["shifts"][sname][m]:
                        entry[extra_k] = scalar_seed_stats(
                            {int(r["seed"]): float(r["shifts"][sname][m][extra_k]) for r in rows}
                        )
                sm_blk[m] = entry
            s_comps = {
                "mqr_v3_k0_vs_selfsup_ttt_k0": paired_seed_summary(s_by_m["mqr_v3_k0"], s_by_m["jepa_ttt_selfsup_k0"]),
                "mqr_cl_k0_vs_selfsup_ttt_k0": paired_seed_summary(s_by_m["mqr_contact_lora_k0"], s_by_m["jepa_ttt_selfsup_k0"]),
                "mqr_cl_k4_vs_sup_ttt_k4": paired_seed_summary(s_by_m["mqr_contact_lora_k4"], s_by_m["jepa_ttt_sup_k4"]),
                "mqr_cl_k4_vs_base_lora_k4": paired_seed_summary(s_by_m["mqr_contact_lora_k4"], s_by_m["base_lora_k4"]),
            }
            _attach_holm(s_comps)
            shifts_out[sname] = {"methods": sm_blk, "comparisons": s_comps}

        tasks_out[task] = {
            "nominal": {"methods": nom_stats, "mqr_v3_vs_baselines": nom_comps},
            "shifts": shifts_out,
        }

    macro_m: Dict[str, Dict[int, float]] = {}
    macro_stats: Dict[str, Any] = {}
    for m in shift_methods:
        vals = {s: float(np.mean(macro_shift_lists[m][s])) for s in seeds if macro_shift_lists[m][s]}
        macro_m[m] = vals
        macro_stats[m] = scalar_seed_stats(vals)
    macro_comps = {
        "mqr_v3_k0_vs_selfsup_ttt_k0": paired_seed_summary(macro_m["mqr_v3_k0"], macro_m["jepa_ttt_selfsup_k0"]),
        "mqr_cl_k0_vs_selfsup_ttt_k0": paired_seed_summary(macro_m["mqr_contact_lora_k0"], macro_m["jepa_ttt_selfsup_k0"]),
        "mqr_v3_k4_vs_sup_ttt_k4": paired_seed_summary(macro_m["mqr_v3_k4"], macro_m["jepa_ttt_sup_k4"]),
        "mqr_cl_k4_vs_sup_ttt_k4": paired_seed_summary(macro_m["mqr_contact_lora_k4"], macro_m["jepa_ttt_sup_k4"]),
        "mqr_cl_k4_vs_base_lora_k4": paired_seed_summary(macro_m["mqr_contact_lora_k4"], macro_m["base_lora_k4"]),
    }
    _attach_holm(macro_comps)
    return {
        "param_audit": param_audit,
        "max_backbone_diff": max_bdiff,
        "macro_all_arm3d_shifts": {"methods": macro_stats, "comparisons": macro_comps},
        "tasks": tasks_out,
    }


def _aggregate_suite_v3(
    raw_main: List[Dict[str, Any]],
    raw_speed: List[Dict[str, Any]],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in raw_main:
        by_dom.setdefault(r["domain"], []).append(r)

    max_bdiff = max((float(r["max_backbone_diff"]) for r in raw_main), default=0.0)
    domains_out: Dict[str, Any] = {}

    for dom, rows in sorted(by_dom.items()):
        shift_names = sorted(rows[0]["standalone_shifts"].keys())
        standalone_methods = list(rows[0]["standalone_shifts"][shift_names[0]].keys())
        shifts_blk: Dict[str, Any] = {}
        macro_t: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in standalone_methods}
        macro_f: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in standalone_methods}

        for sn in shift_names:
            m_out: Dict[str, Any] = {}
            for m in standalone_methods:
                tv = {int(r["seed"]): float(r["standalone_shifts"][sn][m]["target"]) for r in rows}
                for s, v in tv.items():
                    macro_t[m][s].append(v)
                entry: Dict[str, Any] = {"target": scalar_seed_stats(tv)}
                for ek in ("old", "f_old", "anchor_max_dev", "adapt_ms", "compact_params", "adapter_params"):
                    if ek in rows[0]["standalone_shifts"][sn][m]:
                        ev = {int(r["seed"]): float(r["standalone_shifts"][sn][m][ek]) for r in rows}
                        entry[ek] = scalar_seed_stats(ev)
                        if ek == "f_old":
                            for s, v in ev.items():
                                macro_f[m][s].append(v)
                m_out[m] = entry
            shifts_blk[sn] = m_out

        macro_sa: Dict[str, Any] = {}
        t_seed_m: Dict[str, Dict[int, float]] = {}
        f_seed_m: Dict[str, Dict[int, float]] = {}
        for m in standalone_methods:
            t_seed_m[m] = {s: float(np.mean(macro_t[m][s])) for s in seeds if macro_t[m][s]}
            macro_sa[m] = {"target": scalar_seed_stats(t_seed_m[m])}
            if any(macro_f[m].values()):
                f_seed_m[m] = {s: float(np.mean(macro_f[m][s])) for s in seeds if macro_f[m][s]}
                macro_sa[m]["f_old"] = scalar_seed_stats(f_seed_m[m])

        sa_comps = {
            "cl_k4_vs_unconstrained_lora_target": paired_seed_summary(
                t_seed_m["mqr_contact_lora_k4"], t_seed_m["unconstrained_base_lora_k4"]
            ),
            "cl_k4_vs_unconstrained_lora_f_old": paired_seed_summary(
                f_seed_m["mqr_contact_lora_k4"], f_seed_m["unconstrained_base_lora_k4"]
            ),
            "cl_k4_vs_intact_ft_target": paired_seed_summary(
                t_seed_m["mqr_contact_lora_k4"], t_seed_m["intact_ft_sup_ttt_k4"]
            ),
            "cl_k4_vs_intact_ft_f_old": paired_seed_summary(
                f_seed_m["mqr_contact_lora_k4"], f_seed_m["intact_ft_sup_ttt_k4"]
            ),
            "cl_k0_vs_selfsup_ttt_target": paired_seed_summary(
                t_seed_m["mqr_contact_lora_k0"], t_seed_m["selfsup_jepa_ttt_k0"]
            ),
        }
        _attach_holm(sa_comps)

        # Continual Bank summary
        c_methods = list(rows[0]["continual"].keys())
        cont_out: Dict[str, Any] = {}
        for cm in c_methods:
            cont_out[cm] = {
                "shifted_success": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["shifted_success"]) for r in rows}),
                "old_success_task_id_free": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["old_success_task_id_free"]) for r in rows}),
                "true_task_id_free_f_old": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["true_task_id_free_f_old"]) for r in rows}),
                "routing_acc": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["routing_acc"]) for r in rows}),
                "old_false_activation_rate": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["old_false_activation_rate"]) for r in rows}),
                "storage_bytes": float(np.mean([r["continual"][cm]["storage_bytes"] for r in rows])),
                "step_latency_ms": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["step_latency_ms"]) for r in rows}),
            }
        cont_comps = {
            "bank_vs_lora_unrouted_f_old": paired_seed_summary(
                {int(r["seed"]): float(r["continual"]["mqr_continual_bank_contact_lora"]["true_task_id_free_f_old"]) for r in rows},
                {int(r["seed"]): float(r["continual"]["base_lora_unrouted"]["true_task_id_free_f_old"]) for r in rows},
            ),
            "bank_vs_continual_ft_f_old": paired_seed_summary(
                {int(r["seed"]): float(r["continual"]["mqr_continual_bank_contact_lora"]["true_task_id_free_f_old"]) for r in rows},
                {int(r["seed"]): float(r["continual"]["continual_supervised_ft"]["true_task_id_free_f_old"]) for r in rows},
            ),
        }
        _attach_holm(cont_comps)

        domains_out[dom] = {
            "nominal_mqr_success": scalar_seed_stats({int(r["seed"]): float(r["nominal_mqr_success"]) for r in rows}),
            "nominal_intact_success": scalar_seed_stats({int(r["seed"]): float(r["nominal_intact_success"]) for r in rows}),
            "standalone_macro": {"methods": macro_sa, "comparisons": sa_comps},
            "standalone_shifts": shifts_blk,
            "continual": {"methods": cont_out, "comparisons": cont_comps},
        }

    # Part 3C: Uncontended CPU wall-clock adapt_ms speed curve across K = 0..16
    speed_out: Dict[str, Any] = {}
    if raw_speed:
        for dom in sorted(raw_speed[0]["domains"].keys()):
            speed_out[dom] = {}
            for meth in raw_speed[0]["domains"][dom].keys():
                speed_out[dom][meth] = {}
                for k_key in (f"K={k}" for k in ADAPT_K_GRID):
                    vals = {int(r["seed"]): float(r["domains"][dom][meth][k_key]) for r in raw_speed}
                    st = scalar_seed_stats(vals)
                    st["max_ms"] = float(max(vals.values()))
                    st["under_500ms_gate"] = bool(st["max_ms"] < 500.0)
                    speed_out[dom][meth][k_key] = st
            if "zero_adapt_v2" in speed_out[dom] and "zero_adapt_v3" in speed_out[dom]:
                speed_out[dom]["speedup_v3_vs_v2"] = {
                    k_key: float(
                        speed_out[dom]["zero_adapt_v2"][k_key]["mean"]
                        / max(speed_out[dom]["zero_adapt_v3"][k_key]["mean"], 1e-6)
                    )
                    for k_key in (f"K={k}" for k in ADAPT_K_GRID)
                }

    return {
        "max_backbone_diff": max_bdiff,
        "domains": domains_out,
        "adapt_speed_curve_cpu_1thread": speed_out,
    }


def _aggregate_suite_v4(raw: List[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    param_audit = raw[0]["param_audit"]
    max_bdiff = max((float(r["max_backbone_diff"]) for r in raw), default=0.0)

    # 1) Nominal Reacher-v2 Markov base verification
    nom_methods = list(raw[0]["nominal"].keys())
    nom_out: Dict[str, Any] = {}
    nom_s: Dict[str, Dict[int, float]] = {}
    for m in nom_methods:
        sm = {int(r["seed"]): float(r["nominal"][m]["success_rate"]) for r in raw}
        nom_s[m] = sm
        nom_out[m] = {
            "success": scalar_seed_stats(sm),
            "collision_rate": scalar_seed_stats({int(r["seed"]): float(r["nominal"][m]["collision_rate"]) for r in raw}),
            "policy_latency_ms": scalar_seed_stats({int(r["seed"]): float(r["nominal"][m]["policy_latency_ms"]) for r in raw}),
            "policy_hz": scalar_seed_stats({int(r["seed"]): float(r["nominal"][m]["policy_hz"]) for r in raw}),
            "closed_loop_step_ms": scalar_seed_stats({int(r["seed"]): float(r["nominal"][m]["closed_loop_step_ms"]) for r in raw}),
            "closed_loop_hz": scalar_seed_stats({int(r["seed"]): float(r["nominal"][m]["closed_loop_hz"]) for r in raw}),
            "param_count": float(raw[0]["nominal"][m]["param_count"]),
        }
    nom_comps = {
        f"mqr_v3_vs_{m}": paired_seed_summary(nom_s["mqr_jepa_zero_v3"], nom_s[m])
        for m in nom_methods
        if m != "mqr_jepa_zero_v3"
    }
    _attach_holm(nom_comps)

    # 2) Downstream Reacher-v2 shift transfer
    shift_names = sorted(raw[0]["shifts"].keys())
    sh_methods = list(raw[0]["shifts"][shift_names[0]].keys())
    shifts_out: Dict[str, Any] = {}
    macro_lists: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in sh_methods}
    for sn in shift_names:
        shifts_out[sn] = {}
        for m in sh_methods:
            tv = {int(r["seed"]): float(r["shifts"][sn][m]["target"]) for r in raw}
            for s, v in tv.items():
                macro_lists[m][s].append(v)
            blk: Dict[str, Any] = {"target": scalar_seed_stats(tv)}
            for ek in ("old", "f_old", "adapt_ms"):
                if ek in raw[0]["shifts"][sn][m]:
                    blk[ek] = scalar_seed_stats({int(r["seed"]): float(r["shifts"][sn][m][ek]) for r in raw})
            shifts_out[sn][m] = blk

    macro_sh: Dict[str, Dict[int, float]] = {
        m: {s: float(np.mean(macro_lists[m][s])) for s in seeds if macro_lists[m][s]} for m in sh_methods
    }
    sh_comps = {
        "mqr_v3_k0_vs_v2_k0": paired_seed_summary(macro_sh["mqr_v3_k0"], macro_sh["mqr_v2_k0"]),
        "mqr_v3_k0_vs_selfsup_ttt_k0": paired_seed_summary(macro_sh["mqr_v3_k0"], macro_sh["jepa_ttt_selfsup_k0"]),
        "mqr_v3_k4_vs_sup_ttt_k4": paired_seed_summary(macro_sh["mqr_v3_k4"], macro_sh["jepa_ttt_sup_k4"]),
        "mqr_cl_k4_vs_base_lora_k4": paired_seed_summary(macro_sh["mqr_contact_lora_k4"], macro_sh["base_lora_k4"]),
    }
    _attach_holm(sh_comps)

    # 3) Downstream continual bank
    cont_out: Dict[str, Any] = {}
    for cm in raw[0]["continual"].keys():
        cont_out[cm] = {
            "shifted_success": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["shifted_success"]) for r in raw}),
            "old_success_task_id_free": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["old_success_task_id_free"]) for r in raw}),
            "true_task_id_free_f_old": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["true_task_id_free_f_old"]) for r in raw}),
            "routing_acc": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["routing_acc"]) for r in raw}),
            "old_false_activation_rate": scalar_seed_stats({int(r["seed"]): float(r["continual"][cm]["old_false_activation_rate"]) for r in raw}),
            "storage_bytes": float(np.mean([r["continual"][cm]["storage_bytes"] for r in raw])),
        }

    return {
        "param_audit": param_audit,
        "max_backbone_diff": max_bdiff,
        "nominal_reacher_v2": {"methods": nom_out, "mqr_v3_vs_baselines": nom_comps},
        "macro_reacher_shifts": {
            "methods": {m: scalar_seed_stats(macro_sh[m]) for m in sh_methods},
            "comparisons": sh_comps,
        },
        "shifts": shifts_out,
        "continual": cont_out,
    }


# ---------------------------------------------------------------------------
# Pretty Console Summary Printer
# ---------------------------------------------------------------------------


def _print_report(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 92)
    print(
        f"MQR-JEPA-Zero-v3 Route-1 SOTA Embodied Robotics Benchmark | split={report['split']} "
        f"| seeds={report['seeds']} | elapsed={report['elapsed_s']:.1f}s"
    )
    print("=" * 92)

    if "suite_v1" in report:
        sv1 = report["suite_v1"]
        print(f"\n[Suite V1] Direct 64x64x3 RGB Occluded Manipulation (peak VRAM={sv1['max_vram_mb']:.1f} MB)")
        print("  Macro All Visual RGB Cells:")
        for m, st in sv1["macro_all_visual_cells"]["methods"].items():
            print(f"    {m:28s}: {st['mean']:.3f} ± {st['std']:.3f}  [{st['ci95_low']:.3f}, {st['ci95_high']:.3f}]")
        print("  Macro Zero-Shot 16->48 RGB:")
        for m, st in sv1["macro_zeroshot_16to48"]["methods"].items():
            print(f"    {m:28s}: {st['mean']:.3f} ± {st['std']:.3f}")

    if "suite_v2" in report:
        sv2 = report["suite_v2"]
        print(f"\n[Suite V2] 3D Articulated Gripper Arm (max_backbone_diff={sv2['max_backbone_diff']:.2e})")
        for task, tblk in sv2["tasks"].items():
            print(f"  Nominal Arm3D-{task}:")
            for m, st in tblk["nominal"]["methods"].items():
                extra = f" lift={st['lifted_rate']['mean']:.3f}" if task == "pick_place" else ""
                print(
                    f"    {m:24s}: succ={st['success']['mean']:.3f}{extra} "
                    f"pol={st['policy_latency_ms']['mean']:.2f}ms loop={st['closed_loop_hz']['mean']:.0f}Hz "
                    f"params={int(st['param_count'])}"
                )
        print("  Macro All Arm3D Shifts:")
        for m, st in sv2["macro_all_arm3d_shifts"]["methods"].items():
            print(f"    {m:24s}: {st['mean']:.3f} ± {st['std']:.3f}")

    if "suite_v3" in report:
        sv3 = report["suite_v3"]
        print(f"\n[Suite V3] Non-Affine Contact Manipulation, F_old < 2% & <500ms Speed Gate")
        for dom, dblk in sv3["domains"].items():
            print(f"  Domain: {dom} (nom_mqr={dblk['nominal_mqr_success']['mean']:.3f})")
            for m, st in dblk["standalone_macro"]["methods"].items():
                f_str = f" F_old={st['f_old']['mean']:.3f}" if "f_old" in st else ""
                print(f"    standalone {m:28s}: target={st['target']['mean']:.3f}{f_str}")
            for cm, st in dblk["continual"]["methods"].items():
                print(
                    f"    bank       {cm:30s}: shift={st['shifted_success']['mean']:.3f} "
                    f"old={st['old_success_task_id_free']['mean']:.3f} "
                    f"F_old={st['true_task_id_free_f_old']['mean']:.3f} "
                    f"route={st['routing_acc']['mean']:.3f} bytes={int(st['storage_bytes'])}B"
                )
        if sv3.get("adapt_speed_curve_cpu_1thread"):
            print("  CPU Single-Thread Wall-Clock adapt_ms Curve (K=0..16, <500ms gate):")
            for dom, curves in sv3["adapt_speed_curve_cpu_1thread"].items():
                for meth, kmap in curves.items():
                    if meth.startswith("speedup"):
                        continue
                    row_s = "  ".join(f"{k}:{v['mean']:.0f}ms" for k, v in kmap.items())
                    print(f"    {dom:12s} {meth:15s}: {row_s}")

    if "suite_v4" in report:
        sv4 = report["suite_v4"]
        print(f"\n[Suite V4] Fixed Reacher-v2 Base Verification & Downstream Transfer/Continual")
        for m, st in sv4["nominal_reacher_v2"]["methods"].items():
            print(
                f"    nominal {m:22s}: succ={st['success']['mean']:.3f} ± {st['success']['std']:.3f} "
                f"pol={st['policy_latency_ms']['mean']:.2f}ms ({st['policy_hz']['mean']:.0f}Hz) "
                f"loop={st['closed_loop_hz']['mean']:.0f}Hz"
            )
        print("  Macro Reacher-v2 Shifts:")
        for m, st in sv4["macro_reacher_shifts"]["methods"].items():
            print(f"    shift   {m:22s}: {st['mean']:.3f} ± {st['std']:.3f}")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3 Route-1 Strict-Parity SOTA Embodied Robotics Benchmark v3")
    parser.add_argument("--split", choices=("dev", "holdout", "fresh"), default="dev")
    parser.add_argument(
        "--allow-oneshot-fresh",
        action="store_true",
        help="Required explicit confirmation to run one-shot fresh seeds 9301..9315 ONLY after RSI v3 lock.",
    )
    parser.add_argument("--smoke", action="store_true", help="Fast single-seed dev (9101) dry-run verification.")
    parser.add_argument("--suites", type=str, default="V1,V2,V3,V4", help="Comma-separated suites (V1,V2,V3,V4).")
    parser.add_argument("--device", type=str, default="cuda:2", help="Default GPU device for Suite V1 visual training/eval.")
    parser.add_argument(
        "--devices",
        type=str,
        default=None,
        help="Optional comma-separated GPU devices for multi-GPU Suite V1 (e.g. 'cuda:0,cuda:2'); overrides --device.",
    )
    parser.add_argument(
        "--visual-workers",
        type=int,
        default=3,
        help="Parallel GPU+EGL workers for Suite V1 (e.g. 6 across 2 GPUs ~= 0.5 GB/GPU < 2.5 GB cap).",
    )
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8))
    parser.add_argument("--visual-cache-dir", type=str, default="analysis/results/mqr_jepa_v3/_visual_sota_cache")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Optional directory for atomic per-job checkpointing & crash-safe resume.",
    )
    parser.add_argument(
        "--_v1-worker-spec",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--code-dir", type=str, default=None, help="Optional mqr/jepa directory to bind.")
    parser.add_argument("--output", "--out", dest="output", type=str, default=None, help="Output JSON path.")
    args = parser.parse_args(argv)

    # Internal isolated single-GPU V1 subprocess entry point
    if args._v1_worker_spec:
        spec = json.loads(Path(args._v1_worker_spec).read_text(encoding="utf-8"))
        torch.set_num_threads(1)
        if spec.get("code_dir"):
            bind_jepa_code_dir(spec["code_dir"])
        res_v1 = _worker_suite_v1_job(spec)
        out_p = Path(spec["out_pkl"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(f".tmp.{os.getpid()}")
        with tmp.open("wb") as f:
            pickle.dump(res_v1, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, out_p)
        return 0

    # IRONCLAD ONE-SHOT FRESH GUARD
    if args.split == "fresh":
        if args.smoke:
            raise SystemExit("REFUSED: --smoke is strictly forbidden on --split fresh!")
        if not args.allow_oneshot_fresh:
            raise SystemExit(
                "REFUSED: --split fresh (seeds 9301..9315) is a ONE-SHOT pristine split and "
                "requires --allow-oneshot-fresh ONLY after final RSI v3 lock!"
            )

    if args.code_dir:
        bind_jepa_code_dir(args.code_dir)

    suites = {s.strip().upper() for s in args.suites.split(",") if s.strip()}
    if args.smoke:
        seeds = [9101]
        split_label = "dev_smoke"
        v2_shifts = SUITE_V2_SMOKE_SHIFTS
        v3_shifts = SUITE_V3_SMOKE_SHIFTS
        v4_shifts = SUITE_V4_SMOKE_SHIFTS
        cfg_budget = {
            "v1_n_train": 24,
            "v1_n_eval": 6,
            "v1_steps_override": 80,
            "v1_batch_size": 12,
            "v1_n_shuffles": 16,
            "v2_n_train": 40,
            "v2_n_eval": 12,
            "v2_sup_k0": 4,
            "v2_sup_k4": 4,
            "v2_steps": 140,
            "v3_n_train": 56,
            "v3_n_eval": 12,
            "v3_sup_k0": 4,
            "v3_sup_k4": 4,
            "v3_steps": 140,
            "v4_n_train": 56,
            "v4_n_eval": 12,
            "v4_sup_k0": 4,
            "v4_sup_k4": 4,
            "v4_steps": 140,
        }
        default_out = "analysis/results/mqr_jepa_v3/sota_robotics_benchmark_v3_smoke.json"
    else:
        seeds = list(SPLIT_SEEDS[args.split])
        split_label = args.split
        v2_shifts = SUITE_V2_SHIFTS
        v3_shifts = SUITE_V3_SHIFTS
        v4_shifts = SUITE_V4_SHIFTS
        cfg_budget = {
            "v1_n_train": 48,
            "v1_n_eval": 16,
            "v1_steps_override": None,
            "v1_batch_size": 8,
            "v1_n_shuffles": 32,
            "v2_n_train": 56,
            "v2_n_eval": 16,
            "v2_sup_k0": 6,
            "v2_sup_k4": 4,
            "v2_steps": 260,
            "v3_n_train": 112,
            "v3_n_eval": 20,
            "v3_sup_k0": 6,
            "v3_sup_k4": 4,
            "v3_steps": 300,
            "v4_n_train": 120,
            "v4_n_eval": 24,
            "v4_sup_k0": 6,
            "v4_sup_k4": 4,
            "v4_steps": 320,
        }
        default_out = f"analysis/results/mqr_jepa_v3/sota_robotics_benchmark_v3_{args.split}.json"

    out_path = Path(args.output or default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.checkpoint_dir or str(out_path.with_suffix("")) + "_ckpt"
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    cache_digest = _visual_cache_digest(args.code_dir)

    visual_devices = (
        [d.strip() for d in args.devices.split(",") if d.strip()]
        if args.devices
        else [args.device]
    )

    t_start = time.perf_counter()
    report: Dict[str, Any] = {
        "benchmark": "mqr_jepa_v3_sota_robotics_benchmark",
        "split": split_label,
        "seeds": seeds,
        "suites": sorted(suites),
        "visual_device": ",".join(visual_devices),
        "budget": cfg_budget,
        "code_dir": str(Path(args.code_dir).resolve()) if args.code_dir else None,
        "parity_contract": {
            "visual_shared_config": "mqr.jepa.visual_zero.VisualSharedConfig",
            "proprio_shared_config": "mqr.jepa.sota_baselines_v2.SharedBackboneConfig",
            "w_counterfactual": 0.0,
            "sota_param_budget_rule": "param_count(sota) >= param_count(mqr)",
            "k0_exploration_parity": "identical_shared_UnlabeledRolloutBatch_with_NaN_scrubbed_labels",
            "continual_param_cap": 128,
            "dedup_integrity": "audit_visual_integrity & audit_arm3d_integrity & audit_dataset_integrity (exact_overlap==0, unique==100%)",
            "vram_safety_cap_mb": 2500.0,
        },
    }

    # Phase 1: Parallel CPU Pool for V1 Visual Dataset Cache Prebuild + Suites V2, V3 (3A/3B), V4!
    raw_v2: List[Dict[str, Any]] = []
    raw_v3_main: List[Dict[str, Any]] = []
    raw_v4: List[Dict[str, Any]] = []

    if ("V1" in suites) or ("V2" in suites) or ("V3" in suites) or ("V4" in suites):
        with ProcessPoolExecutor(
            max_workers=max(1, int(args.workers)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
            initargs=(args.code_dir,),
        ) as pool:
            futs_v1_cache = []
            if "V1" in suites:
                for dspec in SUITE_V1_DOMAINS:
                    for s in seeds:
                        futs_v1_cache.append(
                            pool.submit(
                                _prebuild_visual_cache_worker,
                                (
                                    args.visual_cache_dir,
                                    cache_digest,
                                    dspec["domain"],
                                    s,
                                    cfg_budget["v1_n_train"],
                                    cfg_budget["v1_n_eval"],
                                    dspec["include_L48"],
                                ),
                            )
                        )

            futs_v2: List[Tuple[str, Any]] = []
            if "V2" in suites:
                for task in ("pick_place", "push", "reach"):
                    for s in seeds:
                        jk = f"v2_{task}_s{s}"
                        hit = _load_ckpt(ckpt_dir, jk)
                        if hit is not None:
                            raw_v2.append(hit)
                            continue
                        futs_v2.append(
                            (
                                jk,
                                pool.submit(
                                    _worker_suite_v2_task_seed,
                                    {
                                        "task": task,
                                        "seed": s,
                                        "shifts": v2_shifts[task],
                                        "n_train": cfg_budget["v2_n_train"],
                                        "n_eval": cfg_budget["v2_n_eval"],
                                        "n_sup_k0": cfg_budget["v2_sup_k0"],
                                        "n_sup_k4": cfg_budget["v2_sup_k4"],
                                        "steps": cfg_budget["v2_steps"],
                                    },
                                ),
                            )
                        )

            futs_v3: List[Tuple[str, Any]] = []
            if "V3" in suites:
                for dom in ("pushcube_v2", "arm3d_push"):
                    for s in seeds:
                        jk = f"v3_{dom}_s{s}"
                        hit = _load_ckpt(ckpt_dir, jk)
                        if hit is not None:
                            raw_v3_main.append(hit)
                            continue
                        futs_v3.append(
                            (
                                jk,
                                pool.submit(
                                    _worker_suite_v3_domain_seed,
                                    {
                                        "domain": dom,
                                        "seed": s,
                                        "shifts": v3_shifts[dom],
                                        "n_train": cfg_budget["v3_n_train"] if dom == "pushcube_v2" else min(56, cfg_budget["v3_n_train"]),
                                        "n_eval": cfg_budget["v3_n_eval"] if dom == "pushcube_v2" else min(16, cfg_budget["v3_n_eval"]),
                                        "n_sup_k0": cfg_budget["v3_sup_k0"],
                                        "n_sup_k4": cfg_budget["v3_sup_k4"],
                                        "steps": cfg_budget["v3_steps"] if dom == "pushcube_v2" else min(260, cfg_budget["v3_steps"]),
                                    },
                                ),
                            )
                        )

            futs_v4: List[Tuple[str, Any]] = []
            if "V4" in suites:
                for s in seeds:
                    jk = f"v4_s{s}"
                    hit = _load_ckpt(ckpt_dir, jk)
                    if hit is not None:
                        raw_v4.append(hit)
                        continue
                    futs_v4.append(
                        (
                            jk,
                            pool.submit(
                                _worker_suite_v4_seed,
                                {
                                    "seed": s,
                                    "shifts": v4_shifts,
                                    "n_train": cfg_budget["v4_n_train"],
                                    "n_eval": cfg_budget["v4_n_eval"],
                                    "n_sup_k0": cfg_budget["v4_sup_k0"],
                                    "n_sup_k4": cfg_budget["v4_sup_k4"],
                                    "steps": cfg_budget["v4_steps"],
                                },
                            ),
                        )
                    )

            for f in futs_v1_cache:
                f.result()
            for jk, f in futs_v2:
                r = f.result()
                _atomic_save_ckpt(ckpt_dir, jk, r)
                raw_v2.append(r)
            for jk, f in futs_v3:
                r = f.result()
                _atomic_save_ckpt(ckpt_dir, jk, r)
                raw_v3_main.append(r)
            for jk, f in futs_v4:
                r = f.result()
                _atomic_save_ckpt(ckpt_dir, jk, r)
                raw_v4.append(r)

    # Phase 2: Uncontended CPU Single-Thread Timing for Suite V3 Part 3C (K=0..16 <500ms gate!)
    raw_v3_speed: List[Dict[str, Any]] = []
    if "V3" in suites:
        miss_spd = []
        for s in seeds:
            hit = _load_ckpt(ckpt_dir, f"v3_speed_s{s}")
            if hit is not None:
                raw_v3_speed.append(hit)
            else:
                miss_spd.append(s)
        if miss_spd:
            with ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=(args.code_dir,),
            ) as pool_spd:
                for s, f in [(s, pool_spd.submit(_worker_suite_v3_speed_curve, {"seed": s})) for s in miss_spd]:
                    r = f.result()
                    _atomic_save_ckpt(ckpt_dir, f"v3_speed_s{s}", r)
                    raw_v3_speed.append(r)

    # Phase 3: Suite V1 Isolated Single-GPU Subprocess Pool (logical cuda:0 per worker -> 0 CG warnings, 0 OOM!)
    if "V1" in suites:
        phys_gpus = [
            (d.split(":")[1] if ":" in d else "0") if d.startswith("cuda") else "cpu"
            for d in visual_devices
        ]
        v1_jobs = [
            (
                f"v1_{dspec['domain']}_s{s}",
                {
                    "domain_spec": dspec,
                    "seed": s,
                    "cache_dir": args.visual_cache_dir,
                    "cache_digest": cache_digest,
                    "n_train": cfg_budget["v1_n_train"],
                    "n_eval": cfg_budget["v1_n_eval"],
                    "steps_override": cfg_budget["v1_steps_override"],
                    "batch_size": cfg_budget["v1_batch_size"],
                    "n_shuffles": cfg_budget["v1_n_shuffles"],
                },
            )
            for dspec in SUITE_V1_DOMAINS
            for s in seeds
        ]
        n_vw = max(1, min(int(args.visual_workers), len(v1_jobs)))
        # Create one dedicated GPU-pinned worker slot per concurrent thread so no slot ever switches GPUs!
        slot_gpus = [phys_gpus[i % len(phys_gpus)] for i in range(n_vw)]
        job_queue: deque[Tuple[str, Dict[str, Any]]] = deque(v1_jobs)
        q_lock = threading.Lock()
        raw_v1_map: Dict[str, Dict[str, Any]] = {}

        def _slot_loop(slot_gpu: str) -> None:
            while True:
                with q_lock:
                    if not job_queue:
                        return
                    jk, jspec = job_queue.popleft()
                res = _run_v1_isolated_subprocess(
                    jspec,
                    phys_gpu=slot_gpu,
                    code_dir=args.code_dir,
                    ckpt_dir=ckpt_dir,
                    job_key=jk,
                )
                with q_lock:
                    raw_v1_map[jk] = res

        with ThreadPoolExecutor(max_workers=n_vw) as tpool:
            futs_slots = [tpool.submit(_slot_loop, g) for g in slot_gpus]
            for f in futs_slots:
                f.result()
        raw_v1 = [raw_v1_map[jk] for jk, _ in v1_jobs]
        report["suite_v1"] = _aggregate_suite_v1(raw_v1, seeds)

    if raw_v2:
        report["suite_v2"] = _aggregate_suite_v2(raw_v2, seeds)
    if raw_v3_main:
        report["suite_v3"] = _aggregate_suite_v3(raw_v3_main, raw_v3_speed, seeds)
    if raw_v4:
        report["suite_v4"] = _aggregate_suite_v4(raw_v4, seeds)

    report["elapsed_s"] = float(time.perf_counter() - t_start)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_report(report)
    print(f"\nSaved Phase 3 Route-1 SOTA benchmark v3 report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
