"""Strict-Parity Head-to-Head SOTA Embodied Robotics Benchmark v2 for MQR-JEPA-Zero.

Compares ``MQR-JEPA-Zero`` (``zero_fusion.py`` + ``zero_adapt.py`` + ``zero_continual.py``)
against ALL 11 strict-parity SOTA v2 baselines (``sota_baselines_v2.py``) across the hard,
non-saturated, deduplicated MuJoCo 3.3.7 robotics suite (``benchmark_v2.py``):

- **100% Strict Recipe, Parameter, and Exploration Data Parity**:
  1. All neural baselines share the exact ``SharedBackboneConfig`` factory, identical loss
     weights (``w_counterfactual=0.0``), identical ``prev_action_dropout``, identical MemJEPA
     erasure schedule, identical training datasets & exploratory transitions, and parameter
     budget ``>= MQRJEPAZeroWorldModel`` via ``match_hidden_dim_v2``.
  2. For ``K_expert = 0`` Zero-Expert Dynamics Calibration (Suite B & Suite C), ONE shared
     ``UnlabeledRolloutBatch`` is collected per ``(seed, domain, shift)`` with support expert
     labels structurally scrubbed to ``NaN``, and the **EXACT SAME unlabeled transitions** are
     fed to BOTH ``MQR-JEPA-Zero`` and ``True Self-Sup JEPA-TTT`` (eliminating exploration
     data quality as a confound!).
  3. Every train/support vs query/eval split enforces ``audit_dataset_integrity``
     (``exact_overlap == 0`` and ``unique_nav_paths == 100%``).

- **4 Comprehensive Embodied Robotics Suites**:
  - **Suite A**: Hard Non-Saturated ``PO-Dynamic-v2`` & Zero-Shot Delay Extrapolation
    (``TwoRoom-v2`` ``task_id=0`` & non-commutative temporal-order ``task_id=2`` at ``L=16,48,96``
    + ``16->64``, ``Reacher-v2`` & ``PushCube-v2`` at ``L=16,48`` + ``16->64``; ZERO timestamps
    and ZERO ``phase_cue`` for every model).
  - **Suite B**: Zero-Expert (``K_expert=0``) Self-Supervised Dynamics Calibration & Few-Shot
    (``K=4``) Reference across 11 hard shifts on all 3 robots (including all 4 single-factor
    PushCube shifts + bimodal ``heavy_rubber`` & ``slippery_ice``).
  - **Suite C**: Task-ID-Free Mixed Continual Learning under Matched ``<=128p``/Regime Budget
    (``MQR SurpriseRoutedContinualBank`` vs ``Base+LoRA Oracle ID`` vs ``Base+LoRA Unrouted``
    vs ``Persistent Self-Sup JEPA-TTT`` vs ``Continual Supervised FT``).
  - **Suite D**: Markovian Control Parity & Latency (both policy-only ms/Hz AND full MuJoCo
    closed-loop ms/Hz across all 3 robots vs ``INTACT+SADL``, ``LeWM-CEM``, ``MemJEPA-GRU``,
    and ``Causal-Transformer-JEPA``).

- **Ironclad One-Shot Fresh Split Guard & Exact Seed-Clustered Statistics**:
  - ``--split fresh`` (``[8301..8315]`` odd) REFUSES to run unless explicit
    ``--allow-oneshot-fresh`` is passed (NEVER touch ``fresh`` before final RSI v2 lock!).
  - Computes exact seed-clustered paired sign-flip permutation p-values (``2^N`` exact flips,
    min 2-sided ``p = 0.0078125`` at ``N=8``), Holm-Bonferroni family-wise adjusted p-values,
    and 95% seed-level paired bootstrap CIs.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import itertools
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Code-Directory Binding (Optional Zero-TOCTOU Binding for Hashed RSI Trees)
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
# Split Registry & Benchmark Spec Constants
# ---------------------------------------------------------------------------

SPLIT_SEEDS: Dict[str, List[int]] = {
    "dev": [8101, 8103, 8105, 8107],
    "holdout": [8201, 8203, 8205, 8207, 8209, 8211],
    "fresh": [8301, 8303, 8305, 8307, 8309, 8311, 8313, 8315],
}

SUITE_A_TASKS: Tuple[Dict[str, Any], ...] = (
    {"name": "tworoom_t0_L16", "domain": "tworoom", "task_id": 0, "train_delay": 16, "eval_delays": (16, 64)},
    {"name": "tworoom_t0_L48", "domain": "tworoom", "task_id": 0, "train_delay": 48, "eval_delays": (48,)},
    {"name": "tworoom_t0_L96", "domain": "tworoom", "task_id": 0, "train_delay": 96, "eval_delays": (96,)},
    {"name": "tworoom_t2_order_L16", "domain": "tworoom", "task_id": 2, "train_delay": 16, "eval_delays": (16, 64)},
    {"name": "tworoom_t2_order_L48", "domain": "tworoom", "task_id": 2, "train_delay": 48, "eval_delays": (48,)},
    {"name": "tworoom_t2_order_L96", "domain": "tworoom", "task_id": 2, "train_delay": 96, "eval_delays": (96,)},
    {"name": "reacher_t0_L16", "domain": "reacher", "task_id": 0, "train_delay": 16, "eval_delays": (16, 64)},
    {"name": "reacher_t0_L48", "domain": "reacher", "task_id": 0, "train_delay": 48, "eval_delays": (48,)},
    {"name": "pushcube_t0_L16", "domain": "pushcube", "task_id": 0, "train_delay": 16, "eval_delays": (16, 64)},
    {"name": "pushcube_t0_L48", "domain": "pushcube", "task_id": 0, "train_delay": 48, "eval_delays": (48,)},
)

SUITE_A_SMOKE_TASKS: Tuple[Dict[str, Any], ...] = (
    {"name": "tworoom_t0_L16", "domain": "tworoom", "task_id": 0, "train_delay": 16, "eval_delays": (16, 64)},
    {"name": "tworoom_t2_order_L16", "domain": "tworoom", "task_id": 2, "train_delay": 16, "eval_delays": (16, 64)},
    {"name": "reacher_t0_L16", "domain": "reacher", "task_id": 0, "train_delay": 16, "eval_delays": (16, 64)},
    {"name": "pushcube_t0_L16", "domain": "pushcube", "task_id": 0, "train_delay": 16, "eval_delays": (16, 64)},
)

SUITE_A_NEURAL_METHODS: Tuple[str, ...] = (
    "mqr_jepa_zero",
    "intact_sadl_direct",
    "window_intact",
    "memjepa_gru",
    "memjepa_lstm",
    "causal_transformer_jepa",
)

SUITE_B_SHIFTS: Dict[str, Tuple[str, ...]] = {
    "reacher": ("coupled_drift", "heavy_damped", "polar_invert"),
    "pushcube": ("mass_4x", "friction_2.3x", "gear_0.6x", "damping_3x", "slippery_ice", "heavy_rubber"),
    "tworoom": ("phys_gear_bias", "combined_ood"),
}

SUITE_B_SMOKE_SHIFTS: Dict[str, Tuple[str, ...]] = {
    "reacher": ("coupled_drift", "polar_invert"),
    "pushcube": ("mass_4x", "heavy_rubber"),
    "tworoom": ("phys_gear_bias",),
}

SUITE_C_SHIFTS: Dict[str, Tuple[str, ...]] = {
    "reacher": ("coupled_drift", "heavy_damped", "polar_invert"),
    "pushcube": ("heavy_rubber", "biased_asymmetric", "polar_invert", "mass_4x"),
}

SUITE_C_SMOKE_SHIFTS: Dict[str, Tuple[str, ...]] = {
    "reacher": ("coupled_drift", "polar_invert"),
    "pushcube": ("heavy_rubber", "polar_invert"),
}

SUITE_D_METHODS: Tuple[str, ...] = (
    "mqr_jepa_zero",
    "intact_sadl_direct",
    "lewm_cem",
    "memjepa_gru",
    "causal_transformer_jepa",
)


# ---------------------------------------------------------------------------
# Exact Seed-Clustered Statistics (Sign-Flip Permutation + Holm-Bonferroni + CI)
# ---------------------------------------------------------------------------


def exact_sign_flip_pvalue(diffs: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip permutation p-value over seed-level differences.

    Each seed is 1 independent experimental unit. For ``N <= 16``, enumerates all ``2^N``
    sign assignments exhaustively (e.g., for ``N = 8``, minimum exact two-sided
    ``p = 2 / 256 = 0.0078125``).
    """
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
    rng = np.random.default_rng(20261226)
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
            "mean_a": 0.0,
            "mean_b": 0.0,
            "mean_diff": 0.0,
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
    rng = np.random.default_rng(int(boot_seed))
    if n > 1:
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
# Shared Helpers: Env Factory, Label Scrubbing, Parity Builder, Dual Timing
# ---------------------------------------------------------------------------


def _scrub_expert_labels(episodes: Sequence[Any]) -> List[Any]:
    """Return deep copies with ALL expert action/next-obs labels overwritten with ``NaN``.

    Structurally proves ``K_expert = 0`` methods can NEVER read expert supervision.
    """
    scrubbed: List[Any] = []
    for ep in episodes:
        c = copy.deepcopy(ep)
        c.first_action_target = np.full_like(c.first_action_target, np.nan, dtype=np.float32)
        c.next_obs_target = np.full_like(c.next_obs_target, np.nan, dtype=np.float32)
        c.nav_actions = np.full_like(c.nav_actions, np.nan, dtype=np.float32)
        c.nav_obs = np.full_like(c.nav_obs, np.nan, dtype=np.float32)
        scrubbed.append(c)
    return scrubbed


def _make_domain_env_and_gen(
    domain: str,
    *,
    mode: str,
    delay: int = 16,
    shift_name: Optional[str] = None,
) -> Tuple[Any, Any, Callable[..., List[Any]]]:
    """Construct ``(cfg, env, generator_fn)`` for any v2 MuJoCo robot domain."""
    from mqr.jepa.benchmark_v2 import (
        PUSHCUBE_V2_SHIFTS,
        REACHER_V2_SHIFTS,
        TWOROOM_V2_SHIFTS,
        PushCubeV2Config,
        PushCubeV2Env,
        ReacherV2Config,
        ReacherV2Env,
        TwoRoomV2Config,
        TwoRoomV2Env,
        generate_pushcube_v2_dataset,
        generate_reacher_v2_dataset,
        generate_tworoom_v2_dataset,
    )

    if domain == "tworoom":
        kw = dict(TWOROOM_V2_SHIFTS[shift_name]) if shift_name else {}
        cfg = TwoRoomV2Config(mode=mode, delay=delay, **kw)
        return cfg, TwoRoomV2Env(cfg), generate_tworoom_v2_dataset
    if domain == "reacher":
        kw = dict(REACHER_V2_SHIFTS[shift_name]) if shift_name else {}
        cfg = ReacherV2Config(mode=mode, delay=delay, **kw)
        return cfg, ReacherV2Env(cfg), generate_reacher_v2_dataset
    if domain == "pushcube":
        kw = dict(PUSHCUBE_V2_SHIFTS[shift_name]) if shift_name else {}
        cfg = PushCubeV2Config(mode=mode, delay=delay, **kw)
        return cfg, PushCubeV2Env(cfg), generate_pushcube_v2_dataset
    raise ValueError(f"Unknown domain: {domain}")


def _build_strict_parity_zero_kwargs(
    obs_dim: int,
    *,
    seed: int = 0,
) -> Tuple[Any, Any, torch.nn.Module, torch.nn.Module, int]:
    """Return ``(recipe, mqr_cfg, encoder, projector, mqr_param_count)`` with deterministic init parity."""
    from mqr.jepa.sota_baselines_v2 import SharedBackboneConfig, build_shared_encoder_projector
    from mqr.jepa.zero_fusion import MQRJEPAZeroConfig, MQRJEPAZeroWorldModel

    recipe = SharedBackboneConfig(obs_dim=int(obs_dim), action_dim=2)
    mcfg = MQRJEPAZeroConfig.from_shared_recipe(recipe)
    # Enforce exact loss parity (no extra counterfactual loss absent from SOTA baselines!)
    mcfg.w_counterfactual = 0.0
    # Compute exact parameter budget first, then re-seed strictly BEFORE creating actual enc/proj!
    probe_enc, probe_proj = build_shared_encoder_projector(recipe)
    mqr_params = int(MQRJEPAZeroWorldModel(mcfg, encoder=probe_enc, projector=probe_proj).parameter_count())
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    enc, proj = build_shared_encoder_projector(recipe)
    return recipe, mcfg, enc, proj, mqr_params


def _eval_zero_with_dual_timing(
    model: Any,
    env: Any,
    eval_episodes: Sequence[Any],
    *,
    mode: str = "direct",
    adapter: Optional[Any] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate ``MQRJEPAZeroWorldModel`` measuring BOTH policy-only ms/Hz AND full closed-loop Hz."""
    from mqr.jepa.benchmark_v2 import rollout_v2_episode

    model_cpu = copy.deepcopy(model).cpu().eval()
    successes, raw_reached, collisions, hit_walls, hit_barriers = [], [], [], [], []
    final_dists, first_accs, policy_ms = [], [], []
    total_ep_ms = 0.0
    total_steps = 0

    for i, ep in enumerate(eval_episodes):
        pre_obs = ep.obs_seq if len(ep.obs_seq) > 1 else None
        pre_act = ep.hist_actions if (pre_obs is not None and len(ep.hist_actions) > 0) else None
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
        res = rollout_v2_episode(env, ep, _timed_pol)
        total_ep_ms += (time.perf_counter() - t_ep0) * 1000.0
        total_steps += max(1, int(res.get("steps", 1)))

        coll = bool(res.get("contact_violation", res.get("collided", False)))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        successes.append(float(ok))
        raw_reached.append(float(res.get("raw_reached", res.get("reached", ok))))
        collisions.append(float(coll))
        hit_walls.append(float(res.get("hit_wall", False)))
        hit_barriers.append(float(res.get("hit_barrier", False)))
        final_dists.append(float(res.get("final_dist", 0.0)))
        first_accs.append(float(res.get("first_action_correct", ok)))

    mean_pol_ms = float(np.mean(policy_ms)) if policy_ms else 0.0
    mean_cl_ms = float(total_ep_ms / max(total_steps, 1))
    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "raw_reached": float(np.mean(raw_reached)) if raw_reached else 0.0,
        "collision_rate": float(np.mean(collisions)) if collisions else 0.0,
        "hit_wall_rate": float(np.mean(hit_walls)) if hit_walls else 0.0,
        "hit_barrier_rate": float(np.mean(hit_barriers)) if hit_barriers else 0.0,
        "final_dist": float(np.mean(final_dists)) if final_dists else 0.0,
        "first_action_acc": float(np.mean(first_accs)) if first_accs else 0.0,
        "policy_latency_ms": mean_pol_ms,
        "policy_hz": float(1000.0 / max(mean_pol_ms, 1e-6)),
        "closed_loop_step_ms": mean_cl_ms,
        "closed_loop_hz": float(1000.0 / max(mean_cl_ms, 1e-6)),
        "param_count": float(model_cpu.parameter_count()),
        "mem_ortho_err": float(model_cpu.belief_ring.orthogonality_error()),
        "dyn_ortho_err": float(model_cpu.surprise_ring.orthogonality_error()),
    }


def _eval_sota_with_dual_timing(
    model: Any,
    env: Any,
    eval_episodes: Sequence[Any],
    *,
    inference_mode: Optional[str] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate SOTA v2 baseline measuring BOTH policy-only ms/Hz AND full closed-loop Hz."""
    from collections import deque

    from mqr.jepa.benchmark_v2 import episodes_v2_to_tensors, rollout_v2_episode
    from mqr.jepa.sota_baselines_v2 import BasePlusLoRAAdapter, count_parameters

    is_lora = isinstance(model, BasePlusLoRAAdapter)
    base_cpu = copy.deepcopy(model.base_model if is_lora else model).cpu().eval()
    lora_cpu = copy.deepcopy(model).cpu().eval() if is_lora else None
    inf_mode = inference_mode if inference_mode is not None else ("pure_cem" if base_cpu.is_pure_cem else "direct")

    with torch.no_grad():
        ep_t = episodes_v2_to_tensors(eval_episodes, device="cpu")
        roll = base_cpu.rollout_history(ep_t["obs_seq"], hist_actions=ep_t["hist_actions"])
        _, z_goal = base_cpu.encode_obs(ep_t["goal_obs"])

    successes, raw_reached, collisions, hit_walls, hit_barriers = [], [], [], [], []
    final_dists, first_accs, policy_ms = [], [], []
    total_ep_ms = 0.0
    total_steps = 0

    for i, ep in enumerate(eval_episodes):
        zg_i = z_goal[i : i + 1]
        r_init = roll["r_last"][i : i + 1]
        sc = roll["state_carry"]
        carry_init: Any = (sc[0][i : i + 1], sc[1][i : i + 1]) if base_cpu.is_lstm else sc[i : i + 1]

        k = base_cpu.cfg.window_k
        hist_buf: deque[np.ndarray] = deque(maxlen=k)
        tail = ep.obs_seq[-k:]
        for _ in range(max(0, k - len(tail))):
            hist_buf.append(tail[0].copy())
        for row in tail:
            hist_buf.append(row.copy())

        live_state: Dict[str, Any] = {"r": r_init, "carry": carry_init, "cem_mean": None}

        @torch.no_grad()
        def _timed_pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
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
        res = rollout_v2_episode(env, ep, _timed_pol)
        total_ep_ms += (time.perf_counter() - t_ep0) * 1000.0
        total_steps += max(1, int(res.get("steps", 1)))

        coll = bool(res.get("contact_violation", res.get("collided", False)))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        successes.append(float(ok))
        raw_reached.append(float(res.get("raw_reached", res.get("reached", ok))))
        collisions.append(float(coll))
        hit_walls.append(float(res.get("hit_wall", False)))
        hit_barriers.append(float(res.get("hit_barrier", False)))
        final_dists.append(float(res.get("final_dist", 0.0)))
        first_accs.append(float(res.get("first_action_correct", ok)))

    mean_pol_ms = float(np.mean(policy_ms)) if policy_ms else 0.0
    mean_cl_ms = float(total_ep_ms / max(total_steps, 1))
    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "raw_reached": float(np.mean(raw_reached)) if raw_reached else 0.0,
        "collision_rate": float(np.mean(collisions)) if collisions else 0.0,
        "hit_wall_rate": float(np.mean(hit_walls)) if hit_walls else 0.0,
        "hit_barrier_rate": float(np.mean(hit_barriers)) if hit_barriers else 0.0,
        "final_dist": float(np.mean(final_dists)) if final_dists else 0.0,
        "first_action_acc": float(np.mean(first_accs)) if first_accs else 0.0,
        "policy_latency_ms": mean_pol_ms,
        "policy_hz": float(1000.0 / max(mean_pol_ms, 1e-6)),
        "closed_loop_step_ms": mean_cl_ms,
        "closed_loop_hz": float(1000.0 / max(mean_cl_ms, 1e-6)),
        "param_count": float(count_parameters(base_cpu)),
        "adapter_param_count": float(lora_cpu.adapter_param_count() if lora_cpu is not None else 0),
    }


def _eval_zero_adapter_closed_loop(
    adapter: Any,
    env: Any,
    eval_episodes: Sequence[Any],
) -> Dict[str, float]:
    """Evaluate a ``ZeroExpertDynamicsAdapter`` via live closed-loop MuJoCo rollouts."""
    from mqr.jepa.benchmark_v2 import rollout_v2_episode

    successes, collisions, final_dists, policy_ms = [], [], [], []
    for ep in eval_episodes:
        pre_obs = ep.obs_seq if len(ep.obs_seq) > 1 else None
        pre_act = ep.hist_actions if (pre_obs is not None and len(ep.hist_actions) > 0) else None
        pol = adapter.make_closed_loop_policy(ep.goal_obs, pre_obs_seq=pre_obs, pre_act_seq=pre_act)

        def _timed_pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray, _p=pol) -> np.ndarray:
            t0 = time.perf_counter()
            act = _p(obs_np, step_idx, prev_a_np)
            policy_ms.append((time.perf_counter() - t0) * 1000.0)
            return act

        res = rollout_v2_episode(env, ep, _timed_pol)
        coll = bool(res.get("contact_violation", res.get("collided", False)))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        successes.append(float(ok))
        collisions.append(float(coll))
        final_dists.append(float(res.get("final_dist", 0.0)))

    mean_pol = float(np.mean(policy_ms)) if policy_ms else 0.0
    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "collision_rate": float(np.mean(collisions)) if collisions else 0.0,
        "final_dist": float(np.mean(final_dists)) if final_dists else 0.0,
        "policy_latency_ms": mean_pol,
        "policy_hz": float(1000.0 / max(mean_pol, 1e-6)),
    }


# ---------------------------------------------------------------------------
# Suite A Worker: Hard Non-Saturated PO-Dynamic-v2 & Zero-Shot Delay Extrap
# ---------------------------------------------------------------------------


def _worker_suite_a_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run one ``(task_spec, seed, method)`` unit of Suite A with strict recipe & data parity."""
    from mqr.jepa.benchmark_v2 import audit_dataset_integrity, eval_lookup_baseline
    from mqr.jepa.sota_baselines_v2 import (
        collect_v2_exploratory_transitions,
        match_hidden_dim_v2,
        train_sota_v2_baseline,
    )
    from mqr.jepa.zero_fusion import train_zero_world_model

    t0 = time.perf_counter()
    spec = job["spec"]
    seed = int(job["seed"])
    method = str(job["method"])
    n_train = int(job["n_train"])
    n_eval = int(job["n_eval"])
    steps = int(job["steps"])
    domain = str(spec["domain"])
    task_id = int(spec["task_id"])
    tr_delay = int(spec["train_delay"])
    eval_delays = tuple(int(d) for d in spec["eval_delays"])
    task_offset = int(job["task_index"]) * 37

    tr_cfg, tr_env, gen_fn = _make_domain_env_and_gen(domain, mode="po_dynamic", delay=tr_delay)
    tr_eps = gen_fn(seed * 10000 + task_offset + 1, n_train, tr_cfg, task_id=task_id)

    eval_bundles: Dict[int, Tuple[Any, List[Any]]] = {}
    for d_idx, d in enumerate(eval_delays):
        ev_cfg, ev_env, _ = _make_domain_env_and_gen(domain, mode="po_dynamic", delay=d)
        ev_eps = gen_fn(seed * 10000 + task_offset + 10 + d_idx, n_eval, ev_cfg, task_id=task_id)
        audit_dataset_integrity(tr_eps, ev_eps, require_unique_paths=True)
        eval_bundles[d] = (ev_env, ev_eps)

    # Non-parametric shortcut baselines (peak_1nn & ema_latch_1nn)
    if method == "lookup_baselines":
        out_lookup: Dict[str, Dict[str, Any]] = {"peak_1nn": {}, "ema_latch_1nn": {}}
        for d, (ev_env, ev_eps) in eval_bundles.items():
            sub_k = f"L{d}" if d == tr_delay else f"{tr_delay}to{d}"
            pk = eval_lookup_baseline(ev_env, tr_eps, ev_eps, feature_kind="peak")
            em = eval_lookup_baseline(ev_env, tr_eps, ev_eps, feature_kind="ema_latch")
            out_lookup["peak_1nn"][sub_k] = {
                "success_rate": float(pk["success_rate"]),
                "regime_acc": float(pk["regime_match_rate"]),
                "collision_rate": 0.0,
                "param_count": 0.0,
            }
            out_lookup["ema_latch_1nn"][sub_k] = {
                "success_rate": float(em["success_rate"]),
                "regime_acc": float(em["regime_match_rate"]),
                "collision_rate": 0.0,
                "param_count": 0.0,
            }
        return {
            "task": spec["name"],
            "seed": seed,
            "method": method,
            "results": out_lookup,
            "elapsed_s": time.perf_counter() - t0,
        }

    # Strict SharedBackboneConfig + identical parameter budget (>= mqr_params) + BIT-IDENTICAL exploratory data
    train_seed = seed * 100 + task_offset + 5
    recipe, mcfg, enc, proj, mqr_params = _build_strict_parity_zero_kwargs(tr_cfg.obs_dim, seed=train_seed)
    expl_np = collect_v2_exploratory_transitions(
        tr_env, tr_eps, n_random_per_ep=8, hold_steps=1, seed=train_seed + 31
    )

    per_delay: Dict[str, Dict[str, float]] = {}
    if method == "mqr_jepa_zero":
        model = train_zero_world_model(
            tr_eps,
            mcfg,
            seed=train_seed,
            steps=steps,
            lr=recipe.lr,
            exploratory_transitions=expl_np,
            encoder=enc,
            projector=proj,
        )
        param_count = int(model.parameter_count())
        assert param_count == mqr_params
        for d, (ev_env, ev_eps) in eval_bundles.items():
            sub_k = f"L{d}" if d == tr_delay else f"{tr_delay}to{d}"
            per_delay[sub_k] = _eval_zero_with_dual_timing(
                model, ev_env, ev_eps, mode="direct", seed=seed * 100 + d
            )
    else:
        bcfg = match_hidden_dim_v2(method, mqr_params, recipe, window_k=6)
        sota_model = train_sota_v2_baseline(
            tr_eps,
            bcfg,
            env=tr_env,
            seed=train_seed,
            steps=steps,
        )
        # Strict fairness audit: every SOTA baseline has >= MQR parameter count!
        from mqr.jepa.sota_baselines_v2 import count_parameters

        param_count = int(count_parameters(sota_model))
        assert param_count >= mqr_params, f"Parity violation: {method} ({param_count}) < MQR ({mqr_params})"
        for d, (ev_env, ev_eps) in eval_bundles.items():
            sub_k = f"L{d}" if d == tr_delay else f"{tr_delay}to{d}"
            per_delay[sub_k] = _eval_sota_with_dual_timing(
                sota_model, ev_env, ev_eps, seed=seed * 100 + d
            )

    return {
        "task": spec["name"],
        "seed": seed,
        "method": method,
        "mqr_params": mqr_params,
        "param_count": param_count,
        "results": per_delay,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Suite B & C Worker: Zero-Expert K=0, Few-Shot K=4, & Task-ID-Free Continual
# ---------------------------------------------------------------------------


def _worker_suite_bc_domain_seed(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run Suite B (K=0 & K=4 transfer) and/or Suite C (Task-ID-Free continual) for one (domain, seed)."""
    from mqr.jepa.benchmark_v2 import audit_dataset_integrity
    from mqr.jepa.sota_baselines_v2 import (
        adapt_base_lora,
        adapt_jepa_ttt_selfsup,
        adapt_jepa_ttt_supervised,
        collect_v2_exploratory_transitions,
        count_parameters,
        match_hidden_dim_v2,
        train_sota_v2_baseline,
    )
    from mqr.jepa.zero_adapt import adapt_fewshot_v2, adapt_zero_expert, collect_unlabeled_target_rollouts
    from mqr.jepa.zero_continual import SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion import train_zero_world_model

    t0 = time.perf_counter()
    domain = str(job["domain"])
    seed = int(job["seed"])
    run_b = bool(job["run_b"])
    run_c = bool(job["run_c"])
    shifts_b = tuple(job["shifts_b"])
    shifts_c = tuple(job["shifts_c"])
    n_train = int(job["n_train"])
    n_eval = int(job["n_eval"])
    n_sup_k0 = int(job["n_sup_k0"])
    n_sup_k4 = int(job["n_sup_k4"])
    steps = int(job["steps"])
    dom_off = {"reacher": 100, "pushcube": 200, "tworoom": 300}[domain]

    # 1) Shared nominal source dataset + shared exploratory transitions
    nom_cfg, nom_env, gen_fn = _make_domain_env_and_gen(domain, mode="markov")
    tr_nom = gen_fn(seed * 10000 + dom_off + 1, n_train, nom_cfg)
    ev_nom = gen_fn(seed * 10000 + dom_off + 2, n_eval, nom_cfg)
    audit_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)

    train_seed = seed * 100 + dom_off + 5
    recipe, mcfg, enc, proj, mqr_params = _build_strict_parity_zero_kwargs(nom_cfg.obs_dim, seed=train_seed)
    expl_np = collect_v2_exploratory_transitions(
        nom_env, tr_nom, n_random_per_ep=8, hold_steps=1, seed=train_seed + 31
    )

    mqr_base = train_zero_world_model(
        tr_nom,
        mcfg,
        seed=train_seed,
        steps=steps,
        lr=recipe.lr,
        exploratory_transitions=expl_np,
        encoder=enc,
        projector=proj,
    )
    sota_cfg = match_hidden_dim_v2("intact_sadl_direct", mqr_params, recipe)
    sota_base = train_sota_v2_baseline(
        tr_nom,
        sota_cfg,
        env=nom_env,
        seed=train_seed,
        steps=steps,
    )
    sota_params = int(count_parameters(sota_base))
    assert sota_params >= mqr_params, f"Parity violation: intact ({sota_params}) < MQR ({mqr_params})"

    mqr_nom_solo = _eval_zero_with_dual_timing(mqr_base, nom_env, ev_nom, mode="direct", seed=seed + dom_off)
    sota_nom_solo = _eval_sota_with_dual_timing(sota_base, nom_env, ev_nom, seed=seed + dom_off)

    # Snapshot MQR base parameters to verify 100% frozen-backbone immutability across all adaptations
    mqr_param_snap = [p.detach().clone() for p in mqr_base.parameters()]

    # Collect unified shift assets across union(shifts_b, shifts_c) so Suite C reuses exact K=0 & K=4 fits!
    all_shifts = list(dict.fromkeys(list(shifts_b) + list(shifts_c)))
    shift_results_b: Dict[str, Dict[str, Any]] = {}
    k0_adapters: Dict[str, Any] = {}
    k0_shared_unlab_dicts: Dict[str, Dict[str, np.ndarray]] = {}
    k4_supports: Dict[str, List[Any]] = {}
    k4_loras: Dict[str, Any] = {}
    shift_eval_bundles: Dict[str, Tuple[Any, List[Any]]] = {}

    for s_idx, sname in enumerate(all_shifts):
        scfg, senv, _ = _make_domain_env_and_gen(domain, mode="markov", shift_name=sname)
        sup_k0_raw = gen_fn(seed * 10000 + dom_off + 20 + s_idx * 3, n_sup_k0, scfg)
        sup_k4 = gen_fn(seed * 10000 + dom_off + 21 + s_idx * 3, n_sup_k4, scfg)
        qry = gen_fn(seed * 10000 + dom_off + 22 + s_idx * 3, n_eval, scfg)
        audit_dataset_integrity(sup_k0_raw, qry, require_unique_paths=True)
        audit_dataset_integrity(sup_k4, qry, require_unique_paths=True)
        audit_dataset_integrity(tr_nom, qry, require_unique_paths=True)

        shift_eval_bundles[sname] = (senv, qry)
        k4_supports[sname] = sup_k4

        # CRITICAL (#53 Note 1 & #57 Req 1): ONE shared NaN-scrubbed K_expert=0 UnlabeledRolloutBatch!
        scrubbed_k0 = _scrub_expert_labels(sup_k0_raw)
        shared_unlab = collect_unlabeled_target_rollouts(
            mqr_base, senv, scrubbed_k0, seed=seed * 1000 + dom_off + 100 + s_idx
        )
        shared_unlab_dict = {
            "obs": shared_unlab.o.detach().cpu().numpy().astype(np.float32),
            "action": shared_unlab.a.detach().cpu().numpy().astype(np.float32),
            "next_obs": shared_unlab.on.detach().cpu().numpy().astype(np.float32),
        }
        k0_shared_unlab_dicts[sname] = shared_unlab_dict

        # 1) MQR-JEPA-Zero (K=0)
        t_ad0 = time.perf_counter()
        ad_k0 = adapt_zero_expert(mqr_base, shared_unlab, seed=seed * 1000 + dom_off + 200 + s_idx)
        t_k0_ms = (time.perf_counter() - t_ad0) * 1000.0
        k0_adapters[sname] = ad_k0

        # 2) Base + LoRA (K=4, rank=3 -> 110 <= 128 params)
        torch.manual_seed(seed * 1000 + dom_off + 400 + s_idx)
        lora_k4, t_lora_ms = adapt_base_lora(sota_base, sup_k4, rank=3, steps=80)
        assert lora_k4.adapter_param_count() <= 128
        k4_loras[sname] = lora_k4

        if run_b and sname in shifts_b:
            zs_mqr = _eval_zero_with_dual_timing(mqr_base, senv, qry, mode="direct", seed=seed + s_idx)
            zs_intact = _eval_sota_with_dual_timing(sota_base, senv, qry, seed=seed + s_idx)

            ev_mqr_k0 = _eval_zero_adapter_closed_loop(ad_k0, senv, qry)
            ev_mqr_k0["adapt_ms"] = float(t_k0_ms)
            ev_mqr_k0["adapter_params"] = float(ad_k0.param_count())
            ev_mqr_k0["selected_group"] = str(ad_k0.selected_group)

            # True Self-Sup JEPA-TTT (K=0, adapt_actor=False, EXACT SAME unlabeled transitions!)
            torch.manual_seed(seed * 1000 + dom_off + 500 + s_idx)
            ttt_ss, t_ss_ms = adapt_jepa_ttt_selfsup(sota_base, shared_unlab_dict, steps=80)
            ev_ttt_ss = _eval_sota_with_dual_timing(ttt_ss, senv, qry, inference_mode="guarded", seed=seed + s_idx)
            ev_ttt_ss["adapt_ms"] = float(t_ss_ms)

            # Few-Shot K=4 references
            t_fs0 = time.perf_counter()
            ad_k4 = adapt_fewshot_v2(mqr_base, sup_k4, seed=seed * 1000 + dom_off + 300 + s_idx)
            t_fs_ms = (time.perf_counter() - t_fs0) * 1000.0
            ev_mqr_k4 = _eval_zero_adapter_closed_loop(ad_k4, senv, qry)
            ev_mqr_k4["adapt_ms"] = float(t_fs_ms)
            ev_mqr_k4["adapter_params"] = float(ad_k4.param_count())
            ev_mqr_k4["selected_group"] = str(ad_k4.selected_group)

            torch.manual_seed(seed * 1000 + dom_off + 600 + s_idx)
            ttt_sup, t_sup_ms = adapt_jepa_ttt_supervised(sota_base, sup_k4, steps=70)
            ev_ttt_sup = _eval_sota_with_dual_timing(ttt_sup, senv, qry, inference_mode="direct", seed=seed + s_idx)
            ev_ttt_sup["adapt_ms"] = float(t_sup_ms)

            ev_lora_k4 = _eval_sota_with_dual_timing(lora_k4, senv, qry, seed=seed + s_idx)
            ev_lora_k4["adapt_ms"] = float(t_lora_ms)

            shift_results_b[sname] = {
                "n_unlab_transitions": int(len(shared_unlab_dict["obs"])),
                "zero_shot_mqr": zs_mqr,
                "zero_shot_intact": zs_intact,
                "mqr_zero_k0": ev_mqr_k0,
                "jepa_ttt_selfsup_k0": ev_ttt_ss,
                "mqr_zero_k4": ev_mqr_k4,
                "jepa_ttt_supervised_k4": ev_ttt_sup,
                "base_lora_k4": ev_lora_k4,
            }

    max_backbone_diff = max(
        float((p0 - p1).abs().max().item()) for p0, p1 in zip(mqr_param_snap, mqr_base.parameters())
    )
    assert max_backbone_diff < 1e-9, f"Frozen backbone mutated during adaptation: {max_backbone_diff}"

    # 2) Suite C: Task-ID-Free Mixed Continual Learning under Matched <=128p/Regime Budget
    continual_out: Optional[Dict[str, Any]] = None
    if run_c and len(shifts_c) > 0:
        eval_sets: Dict[str, Tuple[Any, Sequence[Any]]] = {"nominal": (nom_env, ev_nom)}
        for sname in shifts_c:
            eval_sets[sname] = shift_eval_bundles[sname]

        # Method C1: MQR-JEPA-Zero SurpriseRoutedContinualBank (ZERO task ID, K_expert=0, <=128p/regime!)
        bank = SurpriseRoutedContinualBank(mqr_base)
        bank.calibrate_nominal_surprise(tr_nom[: min(32, len(tr_nom))])
        per_adapter_params: Dict[str, int] = {}
        for sname in shifts_c:
            comp = k0_adapters[sname].to_compact_adapter(sname)
            assert comp.param_count() <= 128, f"Adapter {sname} exceeded 128p cap: {comp.param_count()}"
            per_adapter_params[sname] = int(comp.param_count())
            bank.register_adapter(sname, comp)
        c_mqr = bank.evaluate_mixed_continual_stream(
            eval_sets,
            nominal_key="nominal",
            nominal_solo_success=float(mqr_nom_solo["success_rate"]),
            seed=seed * 100 + dom_off + 90,
        )
        c_mqr["per_adapter_params"] = per_adapter_params

        # Method C2: Base+LoRA (Oracle Task ID Upper Bound, K=4, 110p/regime)
        ora_shift_succs, ora_lats = [], []
        ora_per_reg: Dict[str, float] = {"nominal": float(sota_nom_solo["success_rate"])}
        for s_idx, sname in enumerate(shifts_c):
            senv, qry = shift_eval_bundles[sname]
            ev_lo = _eval_sota_with_dual_timing(k4_loras[sname], senv, qry, seed=seed + 400 + s_idx)
            ora_shift_succs.append(float(ev_lo["success_rate"]))
            ora_lats.append(float(ev_lo["policy_latency_ms"]))
            ora_per_reg[sname] = float(ev_lo["success_rate"])
        lora_p_each = int(k4_loras[shifts_c[0]].adapter_param_count())
        c_lora_oracle = {
            "task_id_required": True,
            "regime_routing_acc": 1.0,  # Oracle task ID
            "old_false_activation_rate": 0.0,
            "old_success_task_id_free": float(sota_nom_solo["success_rate"]),
            "true_task_id_free_f_old": 0.0,
            "shifted_success_mean": float(np.mean(ora_shift_succs)),
            "total_adapter_params": int(lora_p_each * len(shifts_c)),
            "storage_bytes": int(4 * lora_p_each * len(shifts_c)),
            "mean_step_latency_ms": float(np.mean([float(sota_nom_solo["policy_latency_ms"])] + ora_lats)),
            "per_regime": ora_per_reg,
        }

        # Method C3: Base+LoRA (Task-ID-Free Unrouted / Merged Single Adapter, K=4, 110p)
        all_k4_sup = [ep for sname in shifts_c for ep in k4_supports[sname]]
        torch.manual_seed(seed * 1000 + dom_off + 700)
        merged_lora, _ = adapt_base_lora(sota_base, all_k4_sup, rank=3, steps=80)
        m_old = _eval_sota_with_dual_timing(merged_lora, nom_env, ev_nom, seed=seed + 500)
        m_shift_succs, m_lats = [], [float(m_old["policy_latency_ms"])]
        m_per_reg: Dict[str, float] = {"nominal": float(m_old["success_rate"])}
        for s_idx, sname in enumerate(shifts_c):
            senv, qry = shift_eval_bundles[sname]
            ev_m = _eval_sota_with_dual_timing(merged_lora, senv, qry, seed=seed + 501 + s_idx)
            m_shift_succs.append(float(ev_m["success_rate"]))
            m_lats.append(float(ev_m["policy_latency_ms"]))
            m_per_reg[sname] = float(ev_m["success_rate"])
        c_lora_unrouted = {
            "task_id_required": False,
            "old_success_task_id_free": float(m_old["success_rate"]),
            "true_task_id_free_f_old": max(0.0, float(sota_nom_solo["success_rate"]) - float(m_old["success_rate"])),
            "shifted_success_mean": float(np.mean(m_shift_succs)),
            "total_adapter_params": int(merged_lora.adapter_param_count()),
            "storage_bytes": int(4 * merged_lora.adapter_param_count()),
            "mean_step_latency_ms": float(np.mean(m_lats)),
            "per_regime": m_per_reg,
        }

        # Method C4: Persistent Self-Sup JEPA-TTT (Task-ID-Free, K_expert=0, sequential shared unlabeled rollouts)
        ttt_persist = copy.deepcopy(sota_base)
        for s_i, sname in enumerate(shifts_c):
            torch.manual_seed(seed * 1000 + dom_off + 800 + s_i)
            ttt_persist, _ = adapt_jepa_ttt_selfsup(ttt_persist, k0_shared_unlab_dicts[sname], steps=60)
        p_old = _eval_sota_with_dual_timing(ttt_persist, nom_env, ev_nom, inference_mode="guarded", seed=seed + 600)
        p_shift_succs, p_lats = [], [float(p_old["policy_latency_ms"])]
        p_per_reg: Dict[str, float] = {"nominal": float(p_old["success_rate"])}
        for s_idx, sname in enumerate(shifts_c):
            senv, qry = shift_eval_bundles[sname]
            ev_p = _eval_sota_with_dual_timing(ttt_persist, senv, qry, inference_mode="guarded", seed=seed + 601 + s_idx)
            p_shift_succs.append(float(ev_p["success_rate"]))
            p_lats.append(float(ev_p["policy_latency_ms"]))
            p_per_reg[sname] = float(ev_p["success_rate"])
        pred_params = int(sum(p.numel() for p in ttt_persist.predictor.parameters()))
        c_ttt_persist = {
            "task_id_required": False,
            "old_success_task_id_free": float(p_old["success_rate"]),
            "true_task_id_free_f_old": max(0.0, float(sota_nom_solo["success_rate"]) - float(p_old["success_rate"])),
            "shifted_success_mean": float(np.mean(p_shift_succs)),
            "total_adapter_params": pred_params,
            "storage_bytes": int(4 * pred_params),
            "mean_step_latency_ms": float(np.mean(p_lats)),
            "per_regime": p_per_reg,
        }

        # Method C5: Continual Supervised FT (Task-ID-Free sequential actor+predictor FT, K=4)
        ft_persist = copy.deepcopy(sota_base)
        for s_i, sname in enumerate(shifts_c):
            torch.manual_seed(seed * 1000 + dom_off + 900 + s_i)
            ft_persist, _ = adapt_jepa_ttt_supervised(ft_persist, k4_supports[sname], steps=60)
        f_old_ev = _eval_sota_with_dual_timing(ft_persist, nom_env, ev_nom, inference_mode="direct", seed=seed + 700)
        f_shift_succs, f_lats = [], [float(f_old_ev["policy_latency_ms"])]
        f_per_reg: Dict[str, float] = {"nominal": float(f_old_ev["success_rate"])}
        for s_idx, sname in enumerate(shifts_c):
            senv, qry = shift_eval_bundles[sname]
            ev_f = _eval_sota_with_dual_timing(ft_persist, senv, qry, inference_mode="direct", seed=seed + 701 + s_idx)
            f_shift_succs.append(float(ev_f["success_rate"]))
            f_lats.append(float(ev_f["policy_latency_ms"]))
            f_per_reg[sname] = float(ev_f["success_rate"])
        ft_params = int(
            sum(p.numel() for p in ft_persist.predictor.parameters())
            + (sum(p.numel() for p in ft_persist.action_operator.parameters()) if ft_persist.action_operator else 0)
        )
        c_continual_ft = {
            "task_id_required": False,
            "old_success_task_id_free": float(f_old_ev["success_rate"]),
            "true_task_id_free_f_old": max(0.0, float(sota_nom_solo["success_rate"]) - float(f_old_ev["success_rate"])),
            "shifted_success_mean": float(np.mean(f_shift_succs)),
            "total_adapter_params": ft_params,
            "storage_bytes": int(4 * ft_params),
            "mean_step_latency_ms": float(np.mean(f_lats)),
            "per_regime": f_per_reg,
        }

        continual_out = {
            "shifts": list(shifts_c),
            "mqr_nominal_solo": float(mqr_nom_solo["success_rate"]),
            "sota_nominal_solo": float(sota_nom_solo["success_rate"]),
            "mqr_surprise_bank": c_mqr,
            "base_lora_oracle_id": c_lora_oracle,
            "base_lora_unrouted_merged": c_lora_unrouted,
            "persistent_selfsup_jepa_ttt": c_ttt_persist,
            "continual_ft_supervised": c_continual_ft,
        }

    return {
        "domain": domain,
        "seed": seed,
        "mqr_params": mqr_params,
        "sota_params": sota_params,
        "max_backbone_diff": max_backbone_diff,
        "mqr_nominal_solo": mqr_nom_solo,
        "sota_nominal_solo": sota_nom_solo,
        "suite_b": shift_results_b if run_b else None,
        "suite_c": continual_out,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Suite D Worker: Markovian Parity & Policy + Full Closed-Loop Latency
# ---------------------------------------------------------------------------


def _worker_suite_d_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run one ``(domain, seed, method)`` unit of Suite D (Markovian parity + dual latency)."""
    from mqr.jepa.benchmark_v2 import audit_dataset_integrity
    from mqr.jepa.sota_baselines_v2 import (
        collect_v2_exploratory_transitions,
        count_parameters,
        match_hidden_dim_v2,
        train_sota_v2_baseline,
    )
    from mqr.jepa.zero_fusion import train_zero_world_model

    t0 = time.perf_counter()
    domain = str(job["domain"])
    seed = int(job["seed"])
    method = str(job["method"])
    n_train = int(job["n_train"])
    n_eval = int(job["n_eval"])
    steps = int(job["steps"])
    dom_off = {"tworoom": 710, "reacher": 720, "pushcube": 730}[domain]

    cfg, env, gen_fn = _make_domain_env_and_gen(domain, mode="markov")
    tr_eps = gen_fn(seed * 10000 + dom_off + 1, n_train, cfg)
    ev_eps = gen_fn(seed * 10000 + dom_off + 2, n_eval, cfg)
    audit_dataset_integrity(tr_eps, ev_eps, require_unique_paths=True)

    train_seed = seed * 100 + dom_off + 5
    recipe, mcfg, enc, proj, mqr_params = _build_strict_parity_zero_kwargs(cfg.obs_dim, seed=train_seed)
    expl_np = collect_v2_exploratory_transitions(
        env, tr_eps, n_random_per_ep=8, hold_steps=1, seed=train_seed + 31
    )

    if method == "mqr_jepa_zero":
        model = train_zero_world_model(
            tr_eps,
            mcfg,
            seed=train_seed,
            steps=steps,
            lr=recipe.lr,
            exploratory_transitions=expl_np,
            encoder=enc,
            projector=proj,
        )
        res = _eval_zero_with_dual_timing(model, env, ev_eps, mode="direct", seed=seed + dom_off)
        param_count = int(model.parameter_count())
    else:
        bcfg = match_hidden_dim_v2(method, mqr_params, recipe, window_k=6)
        sota_m = train_sota_v2_baseline(
            tr_eps,
            bcfg,
            env=env,
            seed=train_seed,
            steps=steps,
        )
        param_count = int(count_parameters(sota_m))
        assert param_count >= mqr_params, f"Parity violation: {method} ({param_count}) < MQR ({mqr_params})"
        res = _eval_sota_with_dual_timing(sota_m, env, ev_eps, seed=seed + dom_off)

    return {
        "domain": domain,
        "seed": seed,
        "method": method,
        "mqr_params": mqr_params,
        "param_count": param_count,
        "metrics": res,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Aggregation & Statistical Summaries (Seed-Clustered Sign-Flip + Holm)
# ---------------------------------------------------------------------------


def _aggregate_suite_a(raw_rows: List[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    # Organize: cell_key ("<task>_<sub_k>") -> method -> seed -> metrics
    cells: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    param_audit: Dict[str, Dict[str, int]] = {}

    for row in raw_rows:
        tname = row["task"]
        seed = int(row["seed"])
        if row["method"] == "lookup_baselines":
            for l_meth, sub_map in row["results"].items():
                for sub_k, mdict in sub_map.items():
                    ck = f"{tname}_{sub_k}"
                    cells.setdefault(ck, {}).setdefault(l_meth, {})[seed] = mdict
        else:
            meth = row["method"]
            param_audit.setdefault(tname, {})[meth] = int(row["param_count"])
            for sub_k, mdict in row["results"].items():
                ck = f"{tname}_{sub_k}"
                cells.setdefault(ck, {}).setdefault(meth, {})[seed] = mdict

    all_methods = ("mqr_jepa_zero", "peak_1nn", "ema_latch_1nn", "intact_sadl_direct", "window_intact", "memjepa_gru", "memjepa_lstm", "causal_transformer_jepa")
    summary_cells: Dict[str, Any] = {}
    macro_by_method_seed: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in all_methods}
    extrap_by_method_seed: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in all_methods}
    order_by_method_seed: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in all_methods}

    for ck in sorted(cells.keys()):
        m_map = cells[ck]
        cell_stats: Dict[str, Any] = {}
        mqr_seed_succ = {s: float(m_map["mqr_jepa_zero"][s]["success_rate"]) for s in seeds if s in m_map.get("mqr_jepa_zero", {})}
        pvals_raw: Dict[str, float] = {}
        paired_vs_mqr: Dict[str, Dict[str, Any]] = {}

        for m in all_methods:
            if m not in m_map:
                continue
            s_succ = {s: float(m_map[m][s]["success_rate"]) for s in seeds if s in m_map[m]}
            s_coll = {s: float(m_map[m][s].get("collision_rate", 0.0)) for s in seeds if s in m_map[m]}
            s_lat = {s: float(m_map[m][s].get("policy_latency_ms", 0.0)) for s in seeds if s in m_map[m]}
            cell_stats[m] = {
                "success": scalar_seed_stats(s_succ),
                "collision": scalar_seed_stats(s_coll),
                "policy_latency_ms": scalar_seed_stats(s_lat),
                "param_count": float(np.mean([m_map[m][s].get("param_count", 0.0) for s in s_succ])),
            }
            for s, v in s_succ.items():
                macro_by_method_seed[m][s].append(v)
                if "16to64" in ck:
                    extrap_by_method_seed[m][s].append(v)
                if "t2_order" in ck:
                    order_by_method_seed[m][s].append(v)
            if m != "mqr_jepa_zero" and mqr_seed_succ:
                ps = paired_seed_summary(mqr_seed_succ, s_succ)
                paired_vs_mqr[m] = ps
                pvals_raw[m] = float(ps["p_exact_signflip"])

        holm = holm_bonferroni(pvals_raw)
        for m, p_adj in holm.items():
            paired_vs_mqr[m]["p_holm"] = p_adj

        summary_cells[ck] = {"methods": cell_stats, "mqr_vs_baselines": paired_vs_mqr}

    def _macro_block(bucket: Dict[str, Dict[int, List[float]]]) -> Dict[str, Any]:
        seed_means = {
            m: {s: float(np.mean(vs)) for s, vs in sm.items() if vs}
            for m, sm in bucket.items()
        }
        out_m = {m: scalar_seed_stats(sm) for m, sm in seed_means.items() if sm}
        mqr_sm = seed_means.get("mqr_jepa_zero", {})
        paired: Dict[str, Any] = {}
        praw: Dict[str, float] = {}
        for m, sm in seed_means.items():
            if m != "mqr_jepa_zero" and mqr_sm and sm:
                ps = paired_seed_summary(mqr_sm, sm)
                paired[m] = ps
                praw[m] = float(ps["p_exact_signflip"])
        for m, padj in holm_bonferroni(praw).items():
            paired[m]["p_holm"] = padj
        return {"methods": out_m, "mqr_vs_baselines": paired}

    return {
        "param_audit": param_audit,
        "cells": summary_cells,
        "macro_all_po": _macro_block(macro_by_method_seed),
        "macro_zeroshot_16to64": _macro_block(extrap_by_method_seed),
        "macro_t2_temporal_order": _macro_block(order_by_method_seed),
    }


def _aggregate_suite_b(raw_bc: List[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    methods = (
        "zero_shot_mqr",
        "zero_shot_intact",
        "mqr_zero_k0",
        "jepa_ttt_selfsup_k0",
        "mqr_zero_k4",
        "jepa_ttt_supervised_k4",
        "base_lora_k4",
    )
    shifts_map: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    macro_seed: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in seeds} for m in methods}
    param_audit: Dict[str, Dict[str, int]] = {}

    for row in raw_bc:
        if not row.get("suite_b"):
            continue
        dom = row["domain"]
        seed = int(row["seed"])
        param_audit[dom] = {"mqr_params": int(row["mqr_params"]), "sota_params": int(row["sota_params"])}
        for sname, sdict in row["suite_b"].items():
            key = f"{dom}/{sname}"
            for m in methods:
                shifts_map.setdefault(key, {}).setdefault(m, {})[seed] = sdict[m]
                macro_seed[m][seed].append(float(sdict[m]["success_rate"]))

    per_shift: Dict[str, Any] = {}
    for key in sorted(shifts_map.keys()):
        mmap = shifts_map[key]
        mstats: Dict[str, Any] = {}
        for m in methods:
            ss = {s: float(mmap[m][s]["success_rate"]) for s in seeds if s in mmap.get(m, {})}
            sc = {s: float(mmap[m][s].get("collision_rate", 0.0)) for s in seeds if s in mmap.get(m, {})}
            sa = {s: float(mmap[m][s].get("adapt_ms", 0.0)) for s in seeds if s in mmap.get(m, {})}
            mstats[m] = {
                "success": scalar_seed_stats(ss),
                "collision": scalar_seed_stats(sc),
                "adapt_ms": scalar_seed_stats(sa),
            }
        # Key head-to-head comparisons
        k0_mqr = {s: float(mmap["mqr_zero_k0"][s]["success_rate"]) for s in seeds if s in mmap.get("mqr_zero_k0", {})}
        k0_ttt = {s: float(mmap["jepa_ttt_selfsup_k0"][s]["success_rate"]) for s in seeds if s in mmap.get("jepa_ttt_selfsup_k0", {})}
        k0_zs = {s: float(mmap["zero_shot_mqr"][s]["success_rate"]) for s in seeds if s in mmap.get("zero_shot_mqr", {})}
        k4_mqr = {s: float(mmap["mqr_zero_k4"][s]["success_rate"]) for s in seeds if s in mmap.get("mqr_zero_k4", {})}
        k4_ttt = {s: float(mmap["jepa_ttt_supervised_k4"][s]["success_rate"]) for s in seeds if s in mmap.get("jepa_ttt_supervised_k4", {})}
        k4_lora = {s: float(mmap["base_lora_k4"][s]["success_rate"]) for s in seeds if s in mmap.get("base_lora_k4", {})}

        comps = {
            "mqr_k0_vs_jepa_ttt_selfsup_k0": paired_seed_summary(k0_mqr, k0_ttt),
            "mqr_k0_vs_zero_shot_mqr": paired_seed_summary(k0_mqr, k0_zs),
            "mqr_k4_vs_jepa_ttt_supervised_k4": paired_seed_summary(k4_mqr, k4_ttt),
            "mqr_k4_vs_base_lora_k4": paired_seed_summary(k4_mqr, k4_lora),
        }
        holm = holm_bonferroni({k: float(v["p_exact_signflip"]) for k, v in comps.items()})
        for k, padj in holm.items():
            comps[k]["p_holm"] = padj
        per_shift[key] = {"methods": mstats, "comparisons": comps}

    macro_means = {m: {s: float(np.mean(vs)) for s, vs in sm.items() if vs} for m, sm in macro_seed.items()}
    macro_comps = {
        "mqr_k0_vs_jepa_ttt_selfsup_k0": paired_seed_summary(macro_means["mqr_zero_k0"], macro_means["jepa_ttt_selfsup_k0"]),
        "mqr_k0_vs_zero_shot_mqr": paired_seed_summary(macro_means["mqr_zero_k0"], macro_means["zero_shot_mqr"]),
        "mqr_k0_vs_zero_shot_intact": paired_seed_summary(macro_means["mqr_zero_k0"], macro_means["zero_shot_intact"]),
        "mqr_k4_vs_jepa_ttt_supervised_k4": paired_seed_summary(macro_means["mqr_zero_k4"], macro_means["jepa_ttt_supervised_k4"]),
        "mqr_k4_vs_base_lora_k4": paired_seed_summary(macro_means["mqr_zero_k4"], macro_means["base_lora_k4"]),
    }
    for k, padj in holm_bonferroni({k: float(v["p_exact_signflip"]) for k, v in macro_comps.items()}).items():
        macro_comps[k]["p_holm"] = padj

    return {
        "param_audit": param_audit,
        "per_shift": per_shift,
        "macro_all_shifts": {
            "methods": {m: scalar_seed_stats(sm) for m, sm in macro_means.items() if sm},
            "comparisons": macro_comps,
        },
    }


def _aggregate_suite_c(raw_bc: List[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    c_methods = (
        "mqr_surprise_bank",
        "base_lora_oracle_id",
        "base_lora_unrouted_merged",
        "persistent_selfsup_jepa_ttt",
        "continual_ft_supervised",
    )
    by_dom: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    for row in raw_bc:
        sc = row.get("suite_c")
        if not sc:
            continue
        dom = row["domain"]
        seed = int(row["seed"])
        for m in c_methods:
            by_dom.setdefault(dom, {}).setdefault(m, {})[seed] = sc[m]

    dom_summary: Dict[str, Any] = {}
    for dom in sorted(by_dom.keys()):
        mmap = by_dom[dom]
        mstats: Dict[str, Any] = {}
        for m in c_methods:
            if m not in mmap:
                continue
            mstats[m] = {
                "shifted_success": scalar_seed_stats({s: float(mmap[m][s]["shifted_success_mean"]) for s in seeds if s in mmap[m]}),
                "old_success_task_id_free": scalar_seed_stats({s: float(mmap[m][s]["old_success_task_id_free"]) for s in seeds if s in mmap[m]}),
                "true_task_id_free_f_old": scalar_seed_stats({s: float(mmap[m][s]["true_task_id_free_f_old"]) for s in seeds if s in mmap[m]}),
                "routing_acc": scalar_seed_stats({s: float(mmap[m][s].get("regime_routing_acc", 0.0)) for s in seeds if s in mmap[m]}),
                "old_false_activation": scalar_seed_stats({s: float(mmap[m][s].get("old_false_activation_rate", 0.0)) for s in seeds if s in mmap[m]}),
                "storage_bytes": float(np.mean([mmap[m][s]["storage_bytes"] for s in mmap[m]])),
                "total_adapter_params": float(np.mean([mmap[m][s]["total_adapter_params"] for s in mmap[m]])),
                "step_latency_ms": scalar_seed_stats({s: float(mmap[m][s]["mean_step_latency_ms"]) for s in seeds if s in mmap[m]}),
            }

        # Paired seed-clustered comparisons (MQR Surprise Bank vs task-ID-free baselines on shifted_succ & F_old)
        mqr_sh = {s: float(mmap["mqr_surprise_bank"][s]["shifted_success_mean"]) for s in seeds if s in mmap.get("mqr_surprise_bank", {})}
        mqr_fo = {s: float(mmap["mqr_surprise_bank"][s]["true_task_id_free_f_old"]) for s in seeds if s in mmap.get("mqr_surprise_bank", {})}
        comps_sh: Dict[str, Any] = {}
        comps_fo: Dict[str, Any] = {}
        for other in ("base_lora_unrouted_merged", "persistent_selfsup_jepa_ttt", "continual_ft_supervised", "base_lora_oracle_id"):
            if other not in mmap:
                continue
            o_sh = {s: float(mmap[other][s]["shifted_success_mean"]) for s in seeds if s in mmap[other]}
            o_fo = {s: float(mmap[other][s]["true_task_id_free_f_old"]) for s in seeds if s in mmap[other]}
            comps_sh[f"mqr_vs_{other}"] = paired_seed_summary(mqr_sh, o_sh)
            # For F_old lower is better -> report (other_F_old - mqr_F_old) so positive = MQR forgets less!
            comps_fo[f"forgetting_reduction_vs_{other}"] = paired_seed_summary(o_fo, mqr_fo)

        for k, padj in holm_bonferroni({k: float(v["p_exact_signflip"]) for k, v in comps_sh.items()}).items():
            comps_sh[k]["p_holm"] = padj
        for k, padj in holm_bonferroni({k: float(v["p_exact_signflip"]) for k, v in comps_fo.items()}).items():
            comps_fo[k]["p_holm"] = padj

        dom_summary[dom] = {
            "methods": mstats,
            "comparisons_shifted_success": comps_sh,
            "comparisons_forgetting_reduction": comps_fo,
        }
    return {"domains": dom_summary}


def _aggregate_suite_d(raw_d: List[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    by_dom: Dict[str, Dict[str, Dict[int, Dict[str, float]]]] = {}
    param_audit: Dict[str, Dict[str, int]] = {}
    for row in raw_d:
        dom = row["domain"]
        meth = row["method"]
        seed = int(row["seed"])
        by_dom.setdefault(dom, {}).setdefault(meth, {})[seed] = row["metrics"]
        param_audit.setdefault(dom, {})[meth] = int(row["param_count"])

    dom_summary: Dict[str, Any] = {}
    for dom in sorted(by_dom.keys()):
        mmap = by_dom[dom]
        mstats: Dict[str, Any] = {}
        mqr_s = {s: float(mmap["mqr_jepa_zero"][s]["success_rate"]) for s in seeds if s in mmap.get("mqr_jepa_zero", {})}
        comps: Dict[str, Any] = {}
        for m in SUITE_D_METHODS:
            if m not in mmap:
                continue
            ss = {s: float(mmap[m][s]["success_rate"]) for s in seeds if s in mmap[m]}
            mstats[m] = {
                "success": scalar_seed_stats(ss),
                "collision": scalar_seed_stats({s: float(mmap[m][s]["collision_rate"]) for s in seeds if s in mmap[m]}),
                "final_dist": scalar_seed_stats({s: float(mmap[m][s]["final_dist"]) for s in seeds if s in mmap[m]}),
                "policy_latency_ms": scalar_seed_stats({s: float(mmap[m][s]["policy_latency_ms"]) for s in seeds if s in mmap[m]}),
                "policy_hz": scalar_seed_stats({s: float(mmap[m][s]["policy_hz"]) for s in seeds if s in mmap[m]}),
                "closed_loop_step_ms": scalar_seed_stats({s: float(mmap[m][s]["closed_loop_step_ms"]) for s in seeds if s in mmap[m]}),
                "closed_loop_hz": scalar_seed_stats({s: float(mmap[m][s]["closed_loop_hz"]) for s in seeds if s in mmap[m]}),
                "param_count": float(np.mean([mmap[m][s]["param_count"] for s in mmap[m]])),
            }
            if m != "mqr_jepa_zero" and mqr_s:
                comps[f"mqr_vs_{m}"] = paired_seed_summary(mqr_s, ss)
        for k, padj in holm_bonferroni({k: float(v["p_exact_signflip"]) for k, v in comps.items()}).items():
            comps[k]["p_holm"] = padj
        dom_summary[dom] = {"methods": mstats, "mqr_vs_baselines": comps}

    return {"param_audit": param_audit, "domains": dom_summary}


# ---------------------------------------------------------------------------
# Pretty Console Summary Printer
# ---------------------------------------------------------------------------


def _print_report(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print(
        f"MQR-JEPA-Zero SOTA Robotics Benchmark v2 | split={report['split']} "
        f"| seeds={report['seeds']} | elapsed={report['elapsed_s']:.1f}s"
    )
    print("=" * 88)

    if "suite_a" in report:
        sa = report["suite_a"]
        print("\n[Suite A] Hard Non-Saturated PO-Dynamic-v2 & Zero-Shot 16->64 Extrapolation")
        print("  Macro All PO Cells:")
        for m, st in sa["macro_all_po"]["methods"].items():
            print(f"    {m:24s}: {st['mean']:.3f} ± {st['std']:.3f}  [{st['ci95_low']:.3f}, {st['ci95_high']:.3f}]")
        print("  Macro Zero-Shot 16->64:")
        for m, st in sa["macro_zeroshot_16to64"]["methods"].items():
            print(f"    {m:24s}: {st['mean']:.3f} ± {st['std']:.3f}")
        print("  Macro Non-Commutative task_id=2 (Temporal Order):")
        for m, st in sa["macro_t2_temporal_order"]["methods"].items():
            print(f"    {m:24s}: {st['mean']:.3f} ± {st['std']:.3f}")

    if "suite_b" in report:
        sb = report["suite_b"]
        print("\n[Suite B] Zero-Expert (K_expert=0, Shared Unlabeled Batch) & Few-Shot (K=4) Transfer")
        for m, st in sb["macro_all_shifts"]["methods"].items():
            print(f"    {m:26s}: {st['mean']:.3f} ± {st['std']:.3f}")
        for ck, comp in sb["macro_all_shifts"]["comparisons"].items():
            print(
                f"    Δ {ck:34s}: {comp['mean_diff']:+.3f} "
                f"(p={comp['p_exact_signflip']:.4f}, p_holm={comp['p_holm']:.4f}, W/T/L={comp['wins']}/{comp['ties']}/{comp['losses']})"
            )

    if "suite_c" in report:
        sc = report["suite_c"]
        print("\n[Suite C] Task-ID-Free Mixed Continual Learning (<=128p/regime cap)")
        for dom, dblk in sc["domains"].items():
            print(f"  Domain: {dom}")
            for m, st in dblk["methods"].items():
                print(
                    f"    {m:28s}: shift={st['shifted_success']['mean']:.3f} "
                    f"old={st['old_success_task_id_free']['mean']:.3f} "
                    f"F_old={st['true_task_id_free_f_old']['mean']:.3f} "
                    f"route={st['routing_acc']['mean']:.3f} "
                    f"bytes={int(st['storage_bytes'])}B "
                    f"lat={st['step_latency_ms']['mean']:.2f}ms"
                )

    if "suite_d" in report:
        sd = report["suite_d"]
        print("\n[Suite D] Markovian Parity & Policy / Full MuJoCo Closed-Loop Latency")
        for dom, dblk in sd["domains"].items():
            print(f"  Domain: {dom}")
            for m, st in dblk["methods"].items():
                print(
                    f"    {m:24s}: succ={st['success']['mean']:.3f} coll={st['collision']['mean']:.3f} "
                    f"pol={st['policy_latency_ms']['mean']:.2f}ms ({st['policy_hz']['mean']:.0f}Hz) "
                    f"loop={st['closed_loop_step_ms']['mean']:.2f}ms ({st['closed_loop_hz']['mean']:.0f}Hz) "
                    f"params={int(st['param_count'])}"
                )


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Strict-Parity SOTA Embodied Robotics Benchmark v2")
    parser.add_argument("--split", choices=("dev", "holdout", "fresh"), default="dev")
    parser.add_argument(
        "--allow-oneshot-fresh",
        action="store_true",
        help="Required explicit confirmation to run one-shot fresh seeds 8301..8315 after RSI v2 lock.",
    )
    parser.add_argument("--smoke", action="store_true", help="Fast single-seed dev (8101) dry-run verification.")
    parser.add_argument("--suites", type=str, default="A,B,C,D", help="Comma-separated suites to run (A,B,C,D).")
    parser.add_argument("--workers", type=int, default=min(40, os.cpu_count() or 8))
    parser.add_argument("--code-dir", type=str, default=None, help="Optional mqr/jepa directory to bind.")
    parser.add_argument("--output", "--out", dest="output", type=str, default=None, help="Output JSON path.")
    args = parser.parse_args(argv)

    # IRONCLAD ONE-SHOT FRESH GUARD
    if args.split == "fresh":
        if args.smoke:
            raise SystemExit("REFUSED: --smoke is strictly forbidden on --split fresh!")
        if not args.allow_oneshot_fresh:
            raise SystemExit(
                "REFUSED: --split fresh (seeds 8301..8315) is a ONE-SHOT pristine split and "
                "requires --allow-oneshot-fresh ONLY after final RSI v2 lock!"
            )

    if args.code_dir:
        bind_jepa_code_dir(args.code_dir)

    suites = {s.strip().upper() for s in args.suites.split(",") if s.strip()}
    if args.smoke:
        seeds = [8101]
        split_label = "dev_smoke"
        a_tasks = SUITE_A_SMOKE_TASKS
        b_shifts = SUITE_B_SMOKE_SHIFTS
        c_shifts = SUITE_C_SMOKE_SHIFTS
        cfg_budget = {
            "a_n_train": 64,
            "a_n_eval": 16,
            "a_steps": 140,
            "bc_n_train": 64,
            "bc_n_eval": 12,
            "bc_sup_k0": 4,
            "bc_sup_k4": 4,
            "bc_steps": 140,
            "d_n_train": 64,
            "d_n_eval": 12,
            "d_steps": 140,
        }
        default_out = "analysis/results/mqr_jepa_v2/sota_robotics_benchmark_v2_smoke.json"
    else:
        seeds = list(SPLIT_SEEDS[args.split])
        split_label = args.split
        a_tasks = SUITE_A_TASKS
        b_shifts = SUITE_B_SHIFTS
        c_shifts = SUITE_C_SHIFTS
        cfg_budget = {
            "a_n_train": 144,
            "a_n_eval": 24,
            "a_steps": 340,
            "bc_n_train": 120,
            "bc_n_eval": 24,
            "bc_sup_k0": 6,
            "bc_sup_k4": 4,
            "bc_steps": 320,
            "d_n_train": 120,
            "d_n_eval": 24,
            "d_steps": 320,
        }
        default_out = f"analysis/results/mqr_jepa_v2/sota_robotics_benchmark_v2_{args.split}.json"

    out_path = Path(args.output or default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    report: Dict[str, Any] = {
        "benchmark": "mqr_jepa_v2_sota_robotics_benchmark",
        "split": split_label,
        "seeds": seeds,
        "suites": sorted(suites),
        "budget": cfg_budget,
        "code_dir": str(Path(args.code_dir).resolve()) if args.code_dir else None,
        "parity_contract": {
            "shared_backbone_factory": "mqr.jepa.sota_baselines_v2.SharedBackboneConfig",
            "w_counterfactual": 0.0,
            "sota_param_budget_rule": "param_count(sota) >= param_count(mqr_jepa_zero)",
            "k0_exploration_parity": "identical_shared_UnlabeledRolloutBatch_with_NaN_scrubbed_labels",
            "continual_param_cap": 128,
            "dedup_integrity": "audit_dataset_integrity(exact_overlap==0, unique_nav_paths==100%)",
        },
    }

    # Phase 1: Suites A, B, C (longest-jobs-first scheduling to avoid straggler tail!)
    if "A" in suites or "B" in suites or "C" in suites:
        with ProcessPoolExecutor(
            max_workers=max(1, int(args.workers)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
            initargs=(args.code_dir,),
        ) as pool:
            futs_a = []
            if "A" in suites:
                # Queue L=96 -> L=48 -> L=16 and slowest sequence models first
                meth_order = (
                    "causal_transformer_jepa",
                    "mqr_jepa_zero",
                    "memjepa_lstm",
                    "memjepa_gru",
                    "window_intact",
                    "intact_sadl_direct",
                    "lookup_baselines",
                )
                ordered_tasks = sorted(enumerate(a_tasks), key=lambda kv: -int(kv[1]["train_delay"]))
                for t_idx, spec in ordered_tasks:
                    for meth in meth_order:
                        for s in seeds:
                            futs_a.append(
                                pool.submit(
                                    _worker_suite_a_job,
                                    {
                                        "spec": spec,
                                        "task_index": t_idx,
                                        "seed": s,
                                        "method": meth,
                                        "n_train": cfg_budget["a_n_train"],
                                        "n_eval": cfg_budget["a_n_eval"],
                                        "steps": cfg_budget["a_steps"],
                                    },
                                )
                            )

            futs_bc = []
            if "B" in suites or "C" in suites:
                domains_bc = sorted(set(list(b_shifts.keys() if "B" in suites else []) + list(c_shifts.keys() if "C" in suites else [])))
                for dom in domains_bc:
                    for s in seeds:
                        futs_bc.append(
                            pool.submit(
                                _worker_suite_bc_domain_seed,
                                {
                                    "domain": dom,
                                    "seed": s,
                                    "run_b": "B" in suites and dom in b_shifts,
                                    "run_c": "C" in suites and dom in c_shifts,
                                    "shifts_b": b_shifts.get(dom, ()),
                                    "shifts_c": c_shifts.get(dom, ()),
                                    "n_train": cfg_budget["bc_n_train"],
                                    "n_eval": cfg_budget["bc_n_eval"],
                                    "n_sup_k0": cfg_budget["bc_sup_k0"],
                                    "n_sup_k4": cfg_budget["bc_sup_k4"],
                                    "steps": cfg_budget["bc_steps"],
                                },
                            )
                        )

            if futs_a:
                raw_a = [f.result() for f in futs_a]
                report["suite_a"] = _aggregate_suite_a(raw_a, seeds)
                report["raw_suite_a_count"] = len(raw_a)
            if futs_bc:
                raw_bc = [f.result() for f in futs_bc]
                if "B" in suites:
                    report["suite_b"] = _aggregate_suite_b(raw_bc, seeds)
                if "C" in suites:
                    report["suite_c"] = _aggregate_suite_c(raw_bc, seeds)
                report["suite_bc_max_backbone_diff"] = max(float(r["max_backbone_diff"]) for r in raw_bc)

    # Phase 2: Suite D runs in an uncontended pool (<=8 workers on 64 cores) for clean dual latency timing!
    if "D" in suites:
        d_workers = max(1, min(8, int(args.workers)))
        with ProcessPoolExecutor(
            max_workers=d_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
            initargs=(args.code_dir,),
        ) as pool_d:
            futs_d = []
            for dom in ("tworoom", "reacher", "pushcube"):
                for s in seeds:
                    for meth in SUITE_D_METHODS:
                        futs_d.append(
                            pool_d.submit(
                                _worker_suite_d_job,
                                {
                                    "domain": dom,
                                    "seed": s,
                                    "method": meth,
                                    "n_train": cfg_budget["d_n_train"],
                                    "n_eval": cfg_budget["d_n_eval"],
                                    "steps": cfg_budget["d_steps"],
                                },
                            )
                        )
            raw_d = [f.result() for f in futs_d]
            report["suite_d"] = _aggregate_suite_d(raw_d, seeds)

    report["elapsed_s"] = float(time.perf_counter() - t_start)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_report(report)
    print(f"\nSaved v2 SOTA benchmark report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
