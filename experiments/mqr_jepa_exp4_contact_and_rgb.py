"""Experiment 4 (Phase 4): Four Surgical P0/P1/P2/P3 Contact & Visual RGB Diagnostic Studies.

Runs 12 independent seeds (strictly disjoint from v1/v2/v3 9101..9315 and RSI v4 dev/holdout/fresh
9401..9631) across all 4 forensic remediation studies and persists complete ``per_seed`` metrics plus
exact ``2^N`` seed-clustered paired sign-flip & Holm-Bonferroni statistics to:
    ``analysis/results/mqr_jepa_v4/exp4_contact_and_rgb.json``

Studies:
1. **P0 Nominal Equivalence & Continual Forgetting Isolation** on PushCube:
   - Reproduces locked ``mqr/jepa/zero_continual.py:745-781`` nominal forgetting vs fixed
     ``mqr/jepa/continual_v4.py`` (``NominalEquivalenceContinualBank``).
   - Toggles ``enable_nom_radial``, ``enable_anom_brake``, and ``enable_stall_boost`` individually
     on the exact same frozen model, adapters, calibration set, and eval episodes.
   - Verifies ``nominal_action_max_diff == 0.0`` and ``closed_loop_unswitched_max_diff == 0.0``
     on both locked v3 ``MQRJEPAZeroV3WorldModel`` and v4 2-ring ``MQRJEPAGrowWorldModel``.
   - Also evaluates ``use_windowed_routing=True`` (#263/#272) for contact-onset shifted routing
     without ever mutating slot 0.

2. **P1 Full-State vs Partial-State vs RGB+Proprio PushCube (5-Phase Contact Breakdown)**:
   - Programmatically verifies ``verify_pushcube_yaw_aliasing_protocol()`` (Full-State fixes the
     5.1x ``benchmark_v2.py:1424`` yaw alias; Partial-State preserves genuine hidden-yaw aliasing).
   - Trains matched ``MQRJEPAGrowWorldModel``, memoryless ``INTACT+SADL``, and param-matched
     ``GRU+SADL`` across all 3 protocols on randomized-yaw PushCube-v4, evaluating BOTH nominal
     and held-out unseen ``mixed_yaw_friction`` with full 5-phase contact breakdown:
     ``approach -> first_contact -> stiction_breakaway -> sustained_push -> slide_and_brake``.

3. **P2 Shortcut-Free Visual RGB PushCube Memory Ablation**:
   - Benchmark: ``PushCubeV4Config(obs_protocol="rgb_proprio", mode="memory_v4")`` where BOTH
     ``First-Event-Latch <= 0.55`` AND ``8x8 Pixel Top-2 Novelty <= 0.55`` (enforced per seed!).
   - Evaluates 10 strict single-variable RGB arms sharing the exact same 4x4 ``GrowVisualConvEncoder``,
     ``hidden_batch`` projector, ``OfficialSADLLoss``, dataset, and training budget on BOTH ``L=16``
     and zero-shot delay extrapolation ``L=16 -> L=32``:
     ``CNN+FixedLatch``, ``CNN+Top2+GRU``, ``CNN+Top2+LSTM``, ``CNN+GRU-Clean``, ``CNN+LSTM-Clean``,
     ``MQR-v3-Top2``, ``MQR-no-MemBot``, ``MQR-no-Top2``, ``MQR-no-Idemp``, ``Full MQR-JEPA-Grow-RGB``.

4. **P3 Arm3D-Reach Collision Fix & Arm3D-PickPlace 7-Stage Funnel**:
   - Part 4A (``Arm3D-Reach``): Isolates v3's ``2x8`` vertical CNN collapse and pose-blind ``MemBot``
     on Visual RGB ``Arm3DV4Env(task="reach", obs_protocol="rgb_proprio")`` PLUS ``partial_state``
     vs ``full_state`` (exposing barrier ``x, y, h``) with explicit ``hit_barrier`` & ``hit_table`` logs.
   - Part 4B (``Arm3D-PickPlace``): 6-arm single-variable ladder isolating Root Cause A (29.4x
     inverse-variance gripper starvation + rare clamp/release transitions) and Root Cause B
     (forced-zero Markov memory + hidden bilateral contact force sensors) across the full 7-stage
     funnel: ``approach -> align -> bilateral_grasp -> hold_steps -> lift -> transport -> place``.

GPU Safety:
  Visual GPU jobs run in isolated single-GPU child processes via ``CUDA_VISIBLE_DEVICES`` (zero
  cross-GPU context switching, full VRAM reclamation on exit, ``< 350 MB``/worker) with atomic
  per-study/per-seed JSON checkpointing.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Ensure headless EGL & thread limits before MuJoCo / PyTorch imports in workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "8")

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from experiments.mqr_jepa_v4_eval import (  # noqa: E402
    bind_jepa_code_dir,
    exact_seed_clustered_stats,
    holm_bonferroni_adjust,
)


# ---------------------------------------------------------------------------
# Constants & Canonical 12-Seed Registry (Strictly Disjoint from v1-v3 & RSI v4)
# ---------------------------------------------------------------------------

EXP4_DEFAULT_SEEDS: Tuple[int, ...] = tuple(9701 + 2 * i for i in range(12))  # 9701..9723 (12 seeds!)
EXP4_SMOKE_SEEDS: Tuple[int, ...] = (9701, 9703)

STUDY1_ARMS: Tuple[str, ...] = (
    "legacy_zero_continual_v2v3",
    "v4_clean_nominal_equiv",
    "v4_clean_windowed_routing",
    "ablate_nom_radial_only",
    "ablate_anom_brake_only",
    "ablate_stall_boost_only",
    "ablate_all_nom_hooks",
)

STUDY2_PROTOCOLS: Tuple[str, ...] = ("full_state", "partial_state", "rgb_proprio")
STUDY2_MODELS: Tuple[str, ...] = ("mqr_jepa_grow", "intact_sadl_markov", "matched_gru_sadl", "expert_reference")

STUDY3_ARMS: Tuple[str, ...] = (
    "CNN+FixedLatch",
    "CNN+Top2+GRU",
    "CNN+Top2+LSTM",
    "CNN+GRU-Clean",
    "CNN+LSTM-Clean",
    "MQR-v3-Top2",
    "MQR-no-MemBot",
    "MQR-no-Top2",
    "MQR-no-Idemp",
    "Full MQR-JEPA-Grow-RGB",
)

STUDY4A_RGB_ARMS: Tuple[str, ...] = (
    "v3_legacy_2x8_membot",
    "v4_fix_no_membot_2x8",
    "v4_fix_4x4_pyramid_membot",
    "v4_full_collision_fix_direct",
    "v4_full_collision_fix_guarded",
)

STUDY4A_STATE_ARMS: Tuple[str, ...] = (
    "state_partial_no_barrier",
    "state_full_with_barrier_direct",
    "state_full_with_barrier_guarded",
    "expert_reference",
)

STUDY4B_PICKPLACE_ARMS: Tuple[str, ...] = (
    "v3_legacy_partial_invvar",
    "v4_fix_balanced_grip_only",
    "v4_fix_stage_memory_only",
    "v4_partial_balanced_plus_memory",
    "v4_fix_full_state_contacts_only",
    "v4_full_pickplace_fix",
    "expert_reference",
)


# ---------------------------------------------------------------------------
# Generic JSON, Atomic Checkpoint, & Statistical Summary Helpers
# ---------------------------------------------------------------------------


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return 0.0 if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_clean(payload), f, indent=2, sort_keys=False)
    os.replace(tmp, path)


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray([float(x) for x in vals], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


def _paired_comparison(
    cand_by_seed: Mapping[str, float],
    ref_by_seed: Mapping[str, float],
    seeds: Sequence[int],
    *,
    boot_seed: int = 2026,
) -> Dict[str, Any]:
    s_keys = [str(int(s)) for s in seeds if str(int(s)) in cand_by_seed and str(int(s)) in ref_by_seed]
    if not s_keys:
        return exact_seed_clustered_stats([])
    va = [float(cand_by_seed[k]) for k in s_keys]
    vb = [float(ref_by_seed[k]) for k in s_keys]
    diffs = [a - b for a, b in zip(va, vb)]
    st = exact_seed_clustered_stats(diffs, boot_seed=boot_seed)
    st["cand_mean"] = float(np.mean(va))
    st["cand_std"] = float(np.std(va, ddof=1)) if len(va) > 1 else 0.0
    st["ref_mean"] = float(np.mean(vb))
    st["ref_std"] = float(np.std(vb, ddof=1)) if len(vb) > 1 else 0.0
    st["seeds"] = [int(k) for k in s_keys]
    return st


def _add_holm_to_comparisons(comps: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    if not comps:
        return comps
    p1 = {k: float(v["p_one_sided"]) for k, v in comps.items()}
    p2 = {k: float(v["p_two_sided"]) for k, v in comps.items()}
    h1 = holm_bonferroni_adjust(p1)
    h2 = holm_bonferroni_adjust(p2)
    for k in comps:
        comps[k]["p_holm_one_sided"] = float(h1[k])
        comps[k]["p_holm_two_sided"] = float(h2[k])
    return comps


def _extract_metric_by_seed(
    per_seed: Mapping[str, Any],
    path_keys: Sequence[str],
    seeds: Sequence[int],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for s in seeds:
        cur: Any = per_seed.get(str(int(s)))
        ok = True
        for k in path_keys:
            if isinstance(cur, Mapping) and k in cur:
                cur = cur[k]
            else:
                ok = False
                break
        if ok and cur is not None:
            out[str(int(s))] = float(cur)
    return out


def _cuda_peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            idx = 0 if device.index is None else int(device.index)
            return float(torch.cuda.max_memory_allocated(idx) / (1024.0 * 1024.0))
        except Exception:
            return 0.0
    return 0.0


def _reset_cuda_peak(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            idx = 0 if device.index is None else int(device.index)
            torch.cuda.set_device(idx)
            _ = torch.empty(1, device=device)
            torch.cuda.reset_peak_memory_stats(idx)
        except Exception:
            pass


def _safe_grow_health(
    model: Any,
    episodes: Sequence[Any],
    *,
    seed: int = 0,
    max_eps: int = 16,
) -> Dict[str, float]:
    """Compute encoder/projector/ring effective ranks safely on CPU or CUDA across all v4 model classes."""
    from mqr.jepa.sadl import effective_rank
    from mqr.jepa.visual_zero import collate_visual_trajectories
    from mqr.jepa.zero_fusion import collate_full_trajectories

    model.eval()
    sub = list(episodes[: max(4, min(int(max_eps), len(episodes)))])
    dev = next(model.parameters()).device
    cfg = getattr(model, "cfg", None)
    is_vis = bool(
        isinstance(model, _VisualBaselineWrapper)
        or getattr(cfg, "obs_mode", "") == "visual"
        or getattr(cfg, "modality", "") == "rgb"
    )
    act_dim = int(getattr(cfg, "action_dim", getattr(model, "action_dim", 2)))
    if is_vis:
        vcfg = getattr(cfg, "visual_cfg", None)
        prop_dim = int(
            getattr(cfg, "proprio_dim", getattr(vcfg, "proprio_dim", getattr(model, "proprio_dim", 4)))
        )
    else:
        prop_dim = 0

    with torch.no_grad():
        if is_vis:
            col = collate_visual_trajectories(sub, action_dim=act_dim, proprio_dim=prop_dim)
            obs_t = col["rgb_seq"].to(dev)
            prop_t = col["proprio_seq"].to(dev)
            act_t = col["act_seq"].to(dev)
            cs_t = col["ctrl_starts"].to(dev)
        else:
            col = collate_full_trajectories(sub, action_dim=act_dim, device=dev)
            obs_t = col["obs_seq"]
            prop_t = None
            act_t = col["act_seq"]
            cs_t = col["ctrl_starts"]

        t_obs = int(obs_t.shape[1])
        bsz = int(act_t.shape[0])
        if act_t.shape[1] == t_obs - 1:
            act_pad = torch.cat([act_t, torch.zeros(bsz, 1, act_t.shape[-1], device=dev, dtype=act_t.dtype)], dim=1)
        else:
            act_pad = act_t

        if isinstance(model, _VisualBaselineWrapper):
            roll = model.forward_sequence(obs_t, prop_t, act_pad, ctrl_starts=cs_t)
            h_seq, z_seq, m_seq = roll["h_enc_seq"], roll["z_seq"], roll["m_seq"]
        elif hasattr(model, "forward_sequence"):
            try:
                roll = model.forward_sequence(obs_t, act_pad, proprio_seq=prop_t)
            except TypeError:
                roll = model.forward_sequence(obs_t, act_pad)
            h_seq = roll.get("h_enc_seq", roll.get("h_enc", roll.get("h_seq")))
            z_seq = roll["z_seq"]
            m_seq = roll["m_seq"]
        else:
            h_seq, z_seq = model.encode(obs_t, prop_t) if is_vis else model.encode(obs_t)
            m_seq = z_seq

        h_flat = h_seq.reshape(-1, h_seq.shape[-1]).detach().cpu()
        z_flat = z_seq.reshape(-1, z_seq.shape[-1]).detach().cpu()
        m_flat = m_seq.reshape(-1, m_seq.shape[-1]).detach().cpu()
        res: Dict[str, float] = {
            "eff_rank_H": float(effective_rank(h_flat)),
            "eff_rank_Z": float(effective_rank(z_flat)),
            "eff_rank_m": float(effective_rank(m_flat)),
        }
        if hasattr(model, "rings"):
            res["ring_ortho_max"] = float(max(float(r.orthogonality_error()) for r in model.rings))
        return res


def _eval_v4_rollouts(
    env: Any,
    episodes: Sequence[Any],
    make_policy_fn: Callable[[Any, int], Callable[..., np.ndarray]],
    *,
    seed: int = 0,
    mode_tag: str = "pushcube",
) -> Dict[str, Any]:
    """Evaluate any policy factory across v4 episodes collecting full 5-phase or 7-stage diagnostics."""
    from mqr.jepa.contact_benchmark_v4 import (
        summarize_contact_phases,
        summarize_pickplace_stages,
    )

    rollouts: List[Dict[str, Any]] = []
    step_lats: List[float] = []

    for i, ep in enumerate(episodes):
        pol = make_policy_fn(ep, int(seed) + 31 * i)

        def _timed(*args: Any, _p: Callable[..., np.ndarray] = pol) -> np.ndarray:
            t0 = time.perf_counter()
            out = _p(*args)
            step_lats.append((time.perf_counter() - t0) * 1000.0)
            return out

        res = env.rollout_policy(ep, _timed)
        rollouts.append(res)

    n = max(len(rollouts), 1)
    summary: Dict[str, Any] = {
        "n_episodes": len(rollouts),
        "success_rate": float(np.mean([float(bool(r["success"])) for r in rollouts])),
        "raw_reached_rate": float(np.mean([float(bool(r.get("raw_reached", r["reached"]))) for r in rollouts])),
        "collision_rate": float(np.mean([float(bool(r["collided"])) for r in rollouts])),
        "hit_barrier_rate": float(np.mean([float(bool(r.get("hit_barrier", False))) for r in rollouts])),
        "hit_table_rate": float(np.mean([float(bool(r.get("hit_table", False))) for r in rollouts])),
        "first_action_correct": float(np.mean([float(bool(r.get("first_action_correct", r["success"]))) for r in rollouts])),
        "mean_final_dist": float(np.mean([float(r.get("final_dist", 0.0)) for r in rollouts])),
        "mean_steps": float(np.mean([float(r.get("steps", 0)) for r in rollouts])),
        "step_lat_ms": float(np.mean(step_lats)) if step_lats else 0.0,
    }
    if mode_tag == "pushcube":
        c5 = summarize_contact_phases(rollouts)
        summary["contact_5phase"] = c5
        for p_k, p_v in c5["phase_rates"].items():
            summary[f"phase_{p_k}"] = float(p_v)
        summary["overshoot_rate"] = float(c5["overshoot_rate"])
        summary["mean_breakaway_latency"] = float(c5["mean_breakaway_latency"])
        summary["mean_progress_fraction"] = float(c5["mean_progress_fraction"])
        summary["mean_max_phase"] = float(c5["mean_max_phase"])
    elif mode_tag == "pick_place":
        s7 = summarize_pickplace_stages(rollouts)
        summary["pickplace_7stage"] = s7
        for s_k, s_v in s7["stage_rates"].items():
            summary[f"stage_{s_k}"] = float(s_v)
        summary["hold_3steps_rate"] = float(s7.get("hold_3steps_rate", 0.0))
        summary["lower_near_goal_rate"] = float(s7.get("lower_near_goal_rate", 0.0))
        summary["dropped_during_transport_rate"] = float(s7.get("dropped_during_transport_rate", 0.0))
        summary["mean_max_stage"] = float(s7.get("mean_max_stage", 0.0))
        summary["mean_max_cube_z"] = float(s7.get("mean_max_cube_z", 0.0))
        summary["lifted_rate"] = float(np.mean([float(bool(r.get("lifted", False))) for r in rollouts]))
        summary["grasped_rate"] = float(np.mean([float(bool(r.get("grasped", False))) for r in rollouts]))
    return summary


# ---------------------------------------------------------------------------
# STUDY 1: P0 Nominal Equivalence & Continual Forgetting Isolation (CPU)
# ---------------------------------------------------------------------------


def _verify_legacy_bank_nominal_diff(
    leg_bank: Any,
    base_model: Any,
    env: Any,
    nominal_episodes: Sequence[Any],
    *,
    control_mode: str = "direct",
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute exact step-matched & closed-loop nominal_action_max_diff for locked zero_continual.py."""
    from mqr.jepa.mujoco_robotics import rollout_robotics_episode
    from mqr.jepa.zero_fusion import _ep_field

    base_model.eval()
    step_matched_max_diff = 0.0
    closed_loop_nom_max_diff = 0.0
    n_nom_steps = 0
    n_mutated_eps = 0
    base_succs: List[float] = []
    bank_succs: List[float] = []
    false_acts: List[float] = []

    for i, ep in enumerate(nominal_episodes):
        ep_seed = int(seed + i * 97)
        goal_obs = _ep_field(ep, "goal_obs")
        obs_seq = _ep_field(ep, "obs_seq")
        hist_actions = _ep_field(ep, "hist_actions")
        pre_obs = obs_seq if (obs_seq is not None and len(obs_seq) > 1) else None
        pre_act = hist_actions if (pre_obs is not None and hist_actions is not None and len(hist_actions) > 0) else None

        base_pol = base_model.make_live_closed_loop_policy(
            goal_obs, mode=control_mode, adapter=None, seed=ep_seed, pre_obs_seq=pre_obs, pre_act_seq=pre_act
        )
        recorded: List[Tuple[np.ndarray, int, np.ndarray, np.ndarray]] = []

        def _rec(o_np: np.ndarray, step_idx: int, pa_np: np.ndarray, _p=base_pol) -> np.ndarray:
            a = _p(o_np, step_idx, pa_np)
            recorded.append((np.array(o_np, copy=True), int(step_idx), np.array(pa_np, copy=True), np.array(a, copy=True)))
            return a

        res_b = env.rollout_policy(ep, _rec) if hasattr(env, "rollout_policy") else rollout_robotics_episode(env, ep, _rec)
        coll_b = bool(res_b.get("contact_violation", res_b.get("collided", res_b.get("hit_barrier", False))))
        base_succs.append(float(bool(res_b.get("success", bool(res_b.get("reached", False)) and not coll_b))))

        # Step-matched replay on locked SurpriseRoutedContinualBank
        leg_pol_replay = leg_bank.make_task_id_free_policy(
            goal_obs, pre_obs_seq=pre_obs, pre_act_seq=pre_act, seed=ep_seed
        )
        ep_mutated = False
        for o_np, s_i, pa_np, a_b in recorded:
            a_l = leg_pol_replay(o_np, s_i, pa_np)
            if leg_pol_replay.state_box["routing_trace"][-1] == 0:
                diff = float(np.max(np.abs(a_l - a_b)))
                if diff > step_matched_max_diff:
                    step_matched_max_diff = diff
                if diff > 1e-6:
                    ep_mutated = True
                n_nom_steps += 1
        if ep_mutated:
            n_mutated_eps += 1

        # Independent closed-loop rollout recording bank actions
        leg_pol_cl = leg_bank.make_task_id_free_policy(
            goal_obs, pre_obs_seq=pre_obs, pre_act_seq=pre_act, seed=ep_seed
        )
        cl_actions: List[np.ndarray] = []

        def _rec_cl(o_np: np.ndarray, step_idx: int, pa_np: np.ndarray, _p=leg_pol_cl) -> np.ndarray:
            a = _p(o_np, step_idx, pa_np)
            cl_actions.append(np.array(a, copy=True))
            return a

        res_l = env.rollout_policy(ep, _rec_cl) if hasattr(env, "rollout_policy") else rollout_robotics_episode(env, ep, _rec_cl)
        coll_l = bool(res_l.get("contact_violation", res_l.get("collided", res_l.get("hit_barrier", False))))
        ok_l = bool(res_l.get("success", bool(res_l.get("reached", False)) and not coll_l))
        bank_succs.append(float(ok_l))
        sb = leg_pol_cl.state_box
        fa = bool(int(sb["active_idx"]) != 0 or sb["ever_switched"])
        false_acts.append(float(fa))
        if not fa:
            for t_i in range(min(len(recorded), len(cl_actions))):
                d_cl = float(np.max(np.abs(cl_actions[t_i] - recorded[t_i][3])))
                if d_cl > closed_loop_nom_max_diff:
                    closed_loop_nom_max_diff = d_cl

    r_base = float(np.mean(base_succs)) if base_succs else 0.0
    r_bank = float(np.mean(bank_succs)) if bank_succs else 0.0
    return {
        "n_episodes": len(nominal_episodes),
        "n_nom_steps_checked": int(n_nom_steps),
        "mutated_nom_ep_rate": float(n_mutated_eps / max(len(nominal_episodes), 1)),
        "nominal_action_max_diff": float(step_matched_max_diff),
        "closed_loop_unswitched_max_diff": float(closed_loop_nom_max_diff),
        "exact_nominal_equivalence": bool(step_matched_max_diff == 0.0 and closed_loop_nom_max_diff == 0.0),
        "raw_r_old_base": r_base,
        "raw_r_old_bank": r_bank,
        "raw_r_old_drop": float(r_base - r_bank),
        "f_old": max(0.0, float(r_base - r_bank)),
        "false_activation_rate": float(np.mean(false_acts)) if false_acts else 0.0,
    }


def _run_study1_seed(args: Tuple[int, bool, Optional[str]]) -> Tuple[int, Dict[str, Any]]:
    seed, smoke, code_dir = args
    torch.set_num_threads(1)
    if code_dir:
        bind_jepa_code_dir(code_dir)

    from mqr.jepa.benchmark_v2 import (
        PUSHCUBE_V2_SHIFTS,
        PushCubeV2Config,
        PushCubeV2Env,
        audit_dataset_integrity,
        generate_pushcube_v2_dataset,
    )
    from mqr.jepa.contact_benchmark_v4 import (
        PushCubeV4Config,
        PushCubeV4Env,
        audit_v4_dataset_integrity,
        generate_pushcube_v4_dataset,
    )
    from mqr.jepa.continual_v4 import (
        ContinualV4Config,
        NominalEquivalenceContinualBank,
        verify_nominal_equivalence,
    )
    from mqr.jepa.grow_world_model import MQRJEPAGrowConfig, train_grow_world_model
    from mqr.jepa.zero_adapt_v3 import ZeroAdaptV3Config, adapt_fewshot_v3
    from mqr.jepa.zero_continual import ContinualBankConfig, SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion_v3 import MQRJEPAZeroV3Config, train_zero_v3_world_model

    t0 = time.perf_counter()
    n_tr_nom = 48 if smoke else 96
    n_ev_nom = 16 if smoke else 24
    n_ev_shift = 8 if smoke else 16
    base_steps = 160 if smoke else 300
    shifts = ("heavy_rubber", "slippery_ice", "biased_asymmetric")

    # 1) Locked v2/v3 PushCubeV2 exact bug reproduction + v4 continual_v4.py single-hook isolation
    nom_cfg = PushCubeV2Config(mode="markov")
    nom_env = PushCubeV2Env(nom_cfg)
    tr_nom = generate_pushcube_v2_dataset(seed * 1000 + 1, n_tr_nom, nom_cfg)
    ev_nom = generate_pushcube_v2_dataset(seed * 1000 + 2, n_ev_nom, nom_cfg)
    integ_v2 = audit_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)

    # Collect exploratory transitions exactly matching v3 Suite V3 nominal base training
    rng_ex = np.random.default_rng(seed * 1000 + 3)
    ex_env = PushCubeV2Env(nom_cfg)
    obs_l, act_l, nxt_l = [], [], []
    for _ in range(24):
        cx, cy = float(rng_ex.uniform(-0.10, 0.10)), float(rng_ex.uniform(-0.10, 0.10))
        ang = float(rng_ex.uniform(-math.pi, math.pi))
        dist = float(rng_ex.uniform(0.30, 0.46))
        gx, gy = cx + dist * math.cos(ang), cy + dist * math.sin(ang)
        px = cx - float(rng_ex.uniform(0.16, 0.25)) * math.cos(ang)
        py = cy - float(rng_ex.uniform(0.16, 0.25)) * math.sin(ang)
        o = ex_env.reset(pusher_xy=(px, py), cube_xy=(cx, cy), goal_xy=np.array([gx, gy], dtype=np.float32))
        for _ in range(14):
            a = rng_ex.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            on, _ = ex_env.step_physics(a)
            obs_l.append(o.copy())
            act_l.append(a.copy())
            nxt_l.append(on.copy())
            o = on
    expl_np = {
        "obs": np.stack(obs_l, axis=0).astype(np.float32),
        "action": np.stack(act_l, axis=0).astype(np.float32),
        "next_obs": np.stack(nxt_l, axis=0).astype(np.float32),
    }

    zf_cfg = MQRJEPAZeroV3Config(
        obs_dim=int(tr_nom[0].obs_seq.shape[-1]),
        action_dim=int(tr_nom[0].nav_actions.shape[-1]),
        enc_dim=32,
        latent_dim=16,
        hidden_dim=64,
        mem_dim=16,
        dyn_dim=8,
    )
    base_v3 = train_zero_v3_world_model(
        tr_nom,
        zf_cfg,
        seed=seed,
        steps=base_steps,
        exploratory_transitions=expl_np,
        device="cpu",
    )

    # Adapt 3 shifted regimes on the EXACT same frozen base_v3
    shifted_adapters: Dict[str, Any] = {}
    shifted_eval_sets: Dict[str, Tuple[Any, List[Any]]] = {}
    for sh_i, sh_name in enumerate(shifts):
        sh_params = dict(PUSHCUBE_V2_SHIFTS[sh_name])
        sh_cfg = PushCubeV2Config(mode="markov", **sh_params)
        sh_env = PushCubeV2Env(sh_cfg)
        tr_sh = generate_pushcube_v2_dataset(seed * 1000 + 10 + 2 * sh_i, 8, sh_cfg)
        ev_sh = generate_pushcube_v2_dataset(seed * 1000 + 11 + 2 * sh_i, n_ev_shift, sh_cfg)
        audit_dataset_integrity(tr_sh, ev_sh, require_unique_paths=True)
        ad_sh = adapt_fewshot_v3(
            base_v3,
            tr_sh[:4],
            cfg=ZeroAdaptV3Config(),
            seed=seed + 101 * (sh_i + 1),
        )
        shifted_adapters[sh_name] = ad_sh
        shifted_eval_sets[sh_name] = (sh_env, ev_sh)

    cal_eps = tr_nom[: min(32, len(tr_nom))]
    arm_configs: Dict[str, ContinualV4Config] = {
        "v4_clean_nominal_equiv": ContinualV4Config(
            control_mode="direct",
            enable_nom_radial=False,
            enable_anom_brake=False,
            enable_stall_boost=False,
            use_windowed_routing=False,
        ),
        "v4_clean_windowed_routing": ContinualV4Config(
            control_mode="direct",
            enable_nom_radial=False,
            enable_anom_brake=False,
            enable_stall_boost=False,
            use_windowed_routing=True,
        ),
        "ablate_nom_radial_only": ContinualV4Config(
            control_mode="direct",
            enable_nom_radial=True,
            enable_anom_brake=False,
            enable_stall_boost=False,
            use_windowed_routing=False,
        ),
        "ablate_anom_brake_only": ContinualV4Config(
            control_mode="direct",
            enable_nom_radial=False,
            enable_anom_brake=True,
            enable_stall_boost=False,
            use_windowed_routing=False,
        ),
        "ablate_stall_boost_only": ContinualV4Config(
            control_mode="direct",
            enable_nom_radial=False,
            enable_anom_brake=False,
            enable_stall_boost=True,
            use_windowed_routing=False,
        ),
        "ablate_all_nom_hooks": ContinualV4Config(
            control_mode="direct",
            enable_nom_radial=True,
            enable_anom_brake=True,
            enable_stall_boost=True,
            use_windowed_routing=False,
        ),
    }

    arms_out: Dict[str, Any] = {}
    stream_sets_all: Dict[str, Tuple[Any, Sequence[Any]]] = {"nominal": (nom_env, ev_nom)}
    stream_sets_all.update(shifted_eval_sets)

    # Arm 0: Legacy locked zero_continual.py bank
    leg_bank = SurpriseRoutedContinualBank(base_v3, cfg=ContinualBankConfig(control_mode="direct"))
    leg_bank.calibrate_nominal_surprise(cal_eps)
    for sh_name, ad in shifted_adapters.items():
        leg_bank.register_adapter(sh_name, ad)
    leg_eq = _verify_legacy_bank_nominal_diff(leg_bank, base_v3, nom_env, ev_nom, control_mode="direct", seed=seed)
    leg_stream = leg_bank.evaluate_mixed_continual_stream(
        stream_sets_all,
        nominal_key="nominal",
        nominal_solo_success=leg_eq["raw_r_old_base"],
        seed=seed,
    )
    leg_entry = dict(leg_eq)
    leg_entry.update(
        {
            "shifted_success_mean": float(leg_stream["shifted_success_mean"]),
            "regime_routing_acc": float(leg_stream["regime_routing_acc"]),
            "stream_raw_r_old_drop": float(leg_eq["raw_r_old_base"] - float(leg_stream["old_success_task_id_free"])),
            "heavy_rubber_success": float(leg_stream["per_regime"]["heavy_rubber"]["success_rate"]),
            "heavy_rubber_routing_acc": float(leg_stream["per_regime"]["heavy_rubber"]["routing_acc"]),
            "per_regime": leg_stream["per_regime"],
        }
    )
    arms_out["legacy_zero_continual_v2v3"] = leg_entry

    # Arms 1..6: Fixed continual_v4.py + individual nominal-hook ablations
    for arm_name, c_cfg in arm_configs.items():
        bank = NominalEquivalenceContinualBank(base_v3, cfg=c_cfg)
        bank.calibrate_nominal_surprise(cal_eps)
        for sh_name, ad in shifted_adapters.items():
            bank.register_adapter(sh_name, ad)
        eq_res = verify_nominal_equivalence(bank, nom_env, ev_nom, seed=seed)
        stream_res = bank.evaluate_mixed_continual_stream(
            stream_sets_all,
            nominal_key="nominal",
            nominal_solo_success=eq_res["raw_r_old_base"],
            seed=seed,
        )
        entry = dict(eq_res)
        entry.update(
            {
                "shifted_success_mean": float(stream_res["shifted_success_mean"]),
                "regime_routing_acc": float(stream_res["regime_routing_acc"]),
                "stream_raw_r_old_drop": float(stream_res["raw_r_old_drop"]),
                "heavy_rubber_success": float(stream_res["per_regime"]["heavy_rubber"]["success_rate"]),
                "heavy_rubber_routing_acc": float(stream_res["per_regime"]["heavy_rubber"]["routing_acc"]),
                "nom_intervention_total": int(sum(eq_res["nom_interventions"].values())),
                "per_regime": stream_res["per_regime"],
            }
        )
        arms_out[arm_name] = entry

    # 2) Also verify exact 0.0 nominal equivalence on v4 2-ring MQRJEPAGrowWorldModel on PushCubeV4 Full-State!
    v4_nom_cfg = PushCubeV4Config(obs_protocol="full_state", mode="markov", shift_name="nominal")
    v4_nom_env = PushCubeV4Env(v4_nom_cfg)
    tr_v4 = generate_pushcube_v4_dataset(seed * 1000 + 50, 24 if smoke else 40, v4_nom_cfg)
    ev_v4 = generate_pushcube_v4_dataset(seed * 1000 + 51, 8 if smoke else 16, v4_nom_cfg)
    audit_v4_dataset_integrity(tr_v4, ev_v4, require_unique_paths=True)
    grow_cfg = MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=v4_nom_cfg.obs_dim,
        action_dim=v4_nom_cfg.action_dim,
        enc_dim=32,
        latent_dim=16,
        hidden_dim=64,
        mem_dim=16,
        ring_dim=12,
        dyn_dim=8,
        initial_rings=2,
        init_extra_rings_nonzero=True,
        use_sadl=True,
    )
    grow_m = train_grow_world_model(
        tr_v4, grow_cfg, seed=seed, steps=80 if smoke else 160, batch_size=24, device="cpu"
    )
    grow_bank = NominalEquivalenceContinualBank(
        grow_m,
        cfg=ContinualV4Config(
            control_mode="direct",
            enable_nom_radial=False,
            enable_anom_brake=False,
            enable_stall_boost=False,
            use_windowed_routing=True,
        ),
    )
    grow_bank.calibrate_nominal_surprise(tr_v4[: min(24, len(tr_v4))])
    for sh_name, ad in shifted_adapters.items():
        grow_bank.register_adapter(sh_name, ad)
    grow_eq_direct = verify_nominal_equivalence(grow_bank, v4_nom_env, ev_v4, seed=seed)

    grow_bank_g = NominalEquivalenceContinualBank(
        grow_m,
        cfg=ContinualV4Config(
            control_mode="guarded",
            enable_nom_radial=False,
            enable_anom_brake=False,
            enable_stall_boost=False,
            use_windowed_routing=True,
        ),
    )
    grow_bank_g.calibrate_nominal_surprise(tr_v4[: min(24, len(tr_v4))])
    for sh_name, ad in shifted_adapters.items():
        grow_bank_g.register_adapter(sh_name, ad)
    grow_eq_guarded = verify_nominal_equivalence(grow_bank_g, v4_nom_env, ev_v4[:8], seed=seed)

    return seed, {
        "seed": int(seed),
        "elapsed_s": float(time.perf_counter() - t0),
        "dataset_integrity_v2": integ_v2,
        "arms": arms_out,
        "grow_v4_nominal_equiv_direct": grow_eq_direct,
        "grow_v4_nominal_equiv_guarded": grow_eq_guarded,
    }


def _aggregate_study1(per_seed: Dict[str, Any], seeds: Sequence[int]) -> Dict[str, Any]:
    arm_summaries: Dict[str, Any] = {}
    metrics = (
        "raw_r_old_base",
        "raw_r_old_bank",
        "raw_r_old_drop",
        "f_old",
        "false_activation_rate",
        "nominal_action_max_diff",
        "closed_loop_unswitched_max_diff",
        "shifted_success_mean",
        "heavy_rubber_success",
        "heavy_rubber_routing_acc",
        "regime_routing_acc",
    )
    for arm in STUDY1_ARMS:
        entry: Dict[str, Any] = {}
        for m in metrics:
            by_s = _extract_metric_by_seed(per_seed, ("arms", arm, m), seeds)
            entry[m] = _mean_std(list(by_s.values()))
        diffs = _extract_metric_by_seed(per_seed, ("arms", arm, "nominal_action_max_diff"), seeds)
        cl_diffs = _extract_metric_by_seed(per_seed, ("arms", arm, "closed_loop_unswitched_max_diff"), seeds)
        entry["all_seeds_exact_zero_action_diff"] = bool(
            diffs and max(diffs.values()) == 0.0 and cl_diffs and max(cl_diffs.values()) == 0.0
        )
        arm_summaries[arm] = entry

    # Exact paired comparisons: v4_clean_nominal_equiv & v4_clean_windowed_routing vs legacy & hook ablations
    comps_f_old: Dict[str, Dict[str, Any]] = {}
    comps_shifted: Dict[str, Dict[str, Any]] = {}
    v4_f = _extract_metric_by_seed(per_seed, ("arms", "v4_clean_nominal_equiv", "raw_r_old_drop"), seeds)
    v4w_f = _extract_metric_by_seed(per_seed, ("arms", "v4_clean_windowed_routing", "raw_r_old_drop"), seeds)
    v4_s = _extract_metric_by_seed(per_seed, ("arms", "v4_clean_nominal_equiv", "shifted_success_mean"), seeds)
    v4w_s = _extract_metric_by_seed(per_seed, ("arms", "v4_clean_windowed_routing", "shifted_success_mean"), seeds)

    for ref_arm in ("legacy_zero_continual_v2v3", "ablate_nom_radial_only", "ablate_anom_brake_only", "ablate_stall_boost_only", "ablate_all_nom_hooks"):
        ref_f = _extract_metric_by_seed(per_seed, ("arms", ref_arm, "raw_r_old_drop"), seeds)
        # Positive delta here means LESS forgetting (ref_drop - cand_drop)
        comps_f_old[f"v4_clean_forgetting_reduction_vs_{ref_arm}"] = _paired_comparison(ref_f, v4_f, seeds)
    leg_f = _extract_metric_by_seed(per_seed, ("arms", "legacy_zero_continual_v2v3", "raw_r_old_drop"), seeds)
    comps_f_old["v4_windowed_forgetting_reduction_vs_legacy"] = _paired_comparison(leg_f, v4w_f, seeds)
    _add_holm_to_comparisons(comps_f_old)

    leg_s = _extract_metric_by_seed(per_seed, ("arms", "legacy_zero_continual_v2v3", "shifted_success_mean"), seeds)
    comps_shifted["v4_windowed_vs_v4_clean_shifted"] = _paired_comparison(v4w_s, v4_s, seeds)
    comps_shifted["v4_windowed_vs_legacy_shifted"] = _paired_comparison(v4w_s, leg_s, seeds)
    comps_shifted["v4_clean_vs_legacy_shifted"] = _paired_comparison(v4_s, leg_s, seeds)
    _add_holm_to_comparisons(comps_shifted)

    grow_d_diffs = _extract_metric_by_seed(per_seed, ("grow_v4_nominal_equiv_direct", "nominal_action_max_diff"), seeds)
    grow_g_diffs = _extract_metric_by_seed(per_seed, ("grow_v4_nominal_equiv_guarded", "nominal_action_max_diff"), seeds)
    return {
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "arm_summaries": arm_summaries,
        "paired_forgetting_reduction_stats": comps_f_old,
        "paired_shifted_stats": comps_shifted,
        "grow_v4_nominal_equiv_summary": {
            "direct_max_action_diff": max(grow_d_diffs.values()) if grow_d_diffs else -1.0,
            "guarded_max_action_diff": max(grow_g_diffs.values()) if grow_g_diffs else -1.0,
            "all_seeds_exact_zero_direct": bool(grow_d_diffs and max(grow_d_diffs.values()) == 0.0),
            "all_seeds_exact_zero_guarded": bool(grow_g_diffs and max(grow_g_diffs.values()) == 0.0),
        },
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# STUDY 2: P1 Full-State vs Partial-State vs RGB+Proprio PushCube (5-Phase)
# ---------------------------------------------------------------------------


def _make_grow_policy_factory(model: Any, *, mode: str = "direct") -> Callable[[Any, int], Callable[..., np.ndarray]]:
    is_vis = model.cfg.obs_mode == "visual"

    def _factory(ep: Any, ep_seed: int) -> Callable[..., np.ndarray]:
        if is_vis:
            goal_obs = ep.goal_rgb
            goal_prop = np.zeros((model.cfg.proprio_dim,), dtype=np.float32)
            pre_obs = ep.rgb_seq if (ep.rgb_seq is not None and len(ep.rgb_seq) > 1) else None
            pre_prop = ep.proprio_seq if (pre_obs is not None) else None
            pre_act = ep.hist_actions if (pre_obs is not None and len(ep.hist_actions) > 0) else None
        else:
            goal_obs = ep.goal_obs
            goal_prop = None
            pre_obs = ep.obs_seq if (ep.obs_seq is not None and len(ep.obs_seq) > 1) else None
            pre_prop = None
            pre_act = ep.hist_actions if (pre_obs is not None and len(ep.hist_actions) > 0) else None
        return model.make_live_closed_loop_policy(
            goal_obs,
            goal_proprio=goal_prop,
            mode=mode,
            seed=ep_seed,
            pre_obs_seq=pre_obs,
            pre_proprio_seq=pre_prop,
            pre_act_seq=pre_act,
        )

    return _factory


def _make_parity_policy_factory(model: Any) -> Callable[[Any, int], Callable[..., np.ndarray]]:
    from mqr.jepa.official_baselines import make_closed_loop_policy

    def _factory(ep: Any, ep_seed: int) -> Callable[..., np.ndarray]:
        return make_closed_loop_policy(model, ep, inference_mode="direct", seed=ep_seed)

    return _factory


def _run_study2_protocol_seed(
    seed: int,
    protocol: str,
    smoke: bool,
    device_str: str,
    code_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one (seed, protocol) cell of Study 2 (CPU for state protocols, isolated GPU for rgb_proprio)."""
    if code_dir:
        bind_jepa_code_dir(code_dir)

    from mqr.jepa.contact_benchmark_v4 import (
        PushCubeV4Config,
        PushCubeV4Env,
        audit_v4_dataset_integrity,
        generate_pushcube_v4_dataset,
    )
    from mqr.jepa.grow_world_model import (
        GrowVisualConvEncoder,
        MQRJEPAGrowConfig,
        build_grow_projector,
        train_grow_world_model,
    )
    from mqr.jepa.official_baselines import (
        SharedParityTrainConfig,
        UnifiedParityWorldModel,
        match_baseline_param_budget,
        train_parity_world_model,
    )
    from mqr.jepa.visual_zero import VisualSharedConfig

    t0 = time.perf_counter()
    dev = torch.device(device_str)
    _reset_cuda_peak(dev)
    is_rgb = protocol == "rgb_proprio"

    n_train = (24 if smoke else 48) if is_rgb else (32 if smoke else 64)
    n_eval_nom = (10 if smoke else 20) if is_rgb else (12 if smoke else 24)
    n_eval_shift = (8 if smoke else 16) if is_rgb else (8 if smoke else 16)
    steps = (70 if smoke else 140) if is_rgb else (110 if smoke else 220)
    bs = 16 if is_rgb else 32
    lr = 2e-3

    nom_cfg = PushCubeV4Config(obs_protocol=protocol, mode="markov", shift_name="nominal", randomize_cube_yaw=True)
    sh_cfg = PushCubeV4Config(
        obs_protocol=protocol, mode="markov", shift_name="mixed_yaw_friction", randomize_cube_yaw=True
    )
    tr_nom = generate_pushcube_v4_dataset(seed * 1000 + 101, n_train, nom_cfg)
    ev_nom = generate_pushcube_v4_dataset(seed * 1000 + 102, n_eval_nom, nom_cfg)
    ev_sh = generate_pushcube_v4_dataset(seed * 1000 + 103, n_eval_shift, sh_cfg)
    integ_nom = audit_v4_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)
    integ_sh = audit_v4_dataset_integrity(tr_nom, ev_sh, require_unique_paths=True)

    nom_env = PushCubeV4Env(nom_cfg)
    sh_env = PushCubeV4Env(sh_cfg)
    models_out: Dict[str, Any] = {}

    # 0) Analytical physics expert reference
    def _exp_factory(env_ref: Any) -> Callable[[Any, int], Callable[..., np.ndarray]]:
        def _f(ep: Any, _s: int) -> Callable[..., np.ndarray]:
            if is_rgb:
                return lambda rgb, prop, step, pa: env_ref.expert_action()
            return lambda obs, step, pa: env_ref.expert_action()

        return _f

    models_out["expert_reference"] = {
        "nominal": _eval_v4_rollouts(nom_env, ev_nom, _exp_factory(nom_env), seed=seed, mode_tag="pushcube"),
        "mixed_yaw_friction": _eval_v4_rollouts(sh_env, ev_sh, _exp_factory(sh_env), seed=seed, mode_tag="pushcube"),
        "param_count": 0,
    }

    # 1) MQR-JEPA-Grow (ring active!)
    if is_rgb:
        grow_cfg = MQRJEPAGrowConfig.for_visual(
            backbone="cnn",
            proprio_dim=nom_cfg.proprio_dim,
            action_dim=nom_cfg.action_dim,
            use_ring=True,
            use_sadl=True,
            initial_rings=1,
            w_goal_act=1.5,
            w_local_act=0.5,
        )
        markov_cfg = MQRJEPAGrowConfig.for_visual(
            backbone="cnn",
            proprio_dim=nom_cfg.proprio_dim,
            action_dim=nom_cfg.action_dim,
            use_ring=False,
            use_sadl=True,
            w_goal_act=1.5,
            w_local_act=0.5,
        )
    else:
        grow_cfg = MQRJEPAGrowConfig(
            obs_mode="state",
            obs_dim=nom_cfg.obs_dim,
            action_dim=nom_cfg.action_dim,
            enc_dim=32,
            latent_dim=16,
            hidden_dim=64,
            mem_dim=16,
            ring_dim=16,
            dyn_dim=8,
            use_ring=True,
            use_sadl=True,
            w_goal_act=1.5,
            w_local_act=0.5,
        )
        markov_cfg = MQRJEPAGrowConfig(
            obs_mode="state",
            obs_dim=nom_cfg.obs_dim,
            action_dim=nom_cfg.action_dim,
            enc_dim=32,
            latent_dim=16,
            hidden_dim=64,
            mem_dim=16,
            ring_dim=16,
            dyn_dim=8,
            use_ring=False,
            use_sadl=True,
            w_goal_act=1.5,
            w_local_act=0.5,
        )

    m_grow = train_grow_world_model(
        tr_nom,
        grow_cfg,
        seed=seed,
        steps=steps,
        batch_size=bs,
        lr=lr,
        allow_ring_on_markov=True,
        device=dev,
    )
    models_out["mqr_jepa_grow"] = {
        "nominal": _eval_v4_rollouts(nom_env, ev_nom, _make_grow_policy_factory(m_grow), seed=seed, mode_tag="pushcube"),
        "mixed_yaw_friction": _eval_v4_rollouts(sh_env, ev_sh, _make_grow_policy_factory(m_grow), seed=seed, mode_tag="pushcube"),
        "health": _safe_grow_health(m_grow, ev_nom, seed=seed),
        "param_count": int(sum(p.numel() for p in m_grow.parameters())),
        "peak_vram_mb": _cuda_peak_vram_mb(dev),
    }

    # 2) Memoryless INTACT + Official SADL (identical encoder/projector/predictor/actor, use_ring=False!)
    m_markov = train_grow_world_model(
        tr_nom,
        markov_cfg,
        seed=seed,
        steps=steps,
        batch_size=bs,
        lr=lr,
        allow_ring_on_markov=False,
        device=dev,
    )
    models_out["intact_sadl_markov"] = {
        "nominal": _eval_v4_rollouts(nom_env, ev_nom, _make_grow_policy_factory(m_markov), seed=seed, mode_tag="pushcube"),
        "mixed_yaw_friction": _eval_v4_rollouts(sh_env, ev_sh, _make_grow_policy_factory(m_markov), seed=seed, mode_tag="pushcube"),
        "health": _safe_grow_health(m_markov, ev_nom, seed=seed),
        "param_count": int(sum(p.numel() for p in m_markov.parameters())),
        "peak_vram_mb": _cuda_peak_vram_mb(dev),
    }

    # 3) Matched GRU + Official SADL (identical 4x4 GrowVisualConvEncoder for RGB, param-matched!)
    if is_rgb:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        gru_enc = GrowVisualConvEncoder(
            img_size=64, in_channels=3, proprio_dim=nom_cfg.proprio_dim, enc_dim=64, hidden_dim=128
        )
        gru_proj = build_grow_projector(64, 128, 32, norm="hidden_batch")
        p_cfg = SharedParityTrainConfig(
            obs_dim=nom_cfg.obs_dim,
            action_dim=nom_cfg.action_dim,
            enc_dim=64,
            latent_dim=32,
            mem_dim=24,
            hidden_dim=128,
            mem_hidden_dim=40,
            modality="rgb",
            visual_cfg=VisualSharedConfig(
                backbone="cnn", proprio_dim=nom_cfg.proprio_dim, action_dim=nom_cfg.action_dim
            ),
            projector_norm="hidden_batch",
            memory_kind="gru",
            regularizer="official_sadl",
            actor_mode="direct_tanh_mse",
            w_pred=1.0,
            w_goal_act=1.5,
            w_local_act=0.5,
            w_erasure=0.0,
            steps=steps,
            batch_size=bs,
            lr=lr,
        )
        m_gru = UnifiedParityWorldModel(p_cfg, encoder=gru_enc, projector=gru_proj)
        train_parity_world_model(m_gru, tr_nom, p_cfg, seed=seed, device=dev)
    else:
        p_cfg = SharedParityTrainConfig(
            obs_dim=nom_cfg.obs_dim,
            action_dim=nom_cfg.action_dim,
            enc_dim=32,
            latent_dim=16,
            mem_dim=16,
            hidden_dim=64,
            modality="state",
            projector_norm="hidden_batch",
            memory_kind="gru",
            regularizer="official_sadl",
            actor_mode="direct_tanh_mse",
            w_pred=1.0,
            w_goal_act=1.5,
            w_local_act=0.5,
            w_erasure=0.0,
            steps=steps,
            batch_size=bs,
            lr=lr,
        )
        p_cfg = match_baseline_param_budget("gru", models_out["mqr_jepa_grow"]["param_count"], p_cfg)
        m_gru = UnifiedParityWorldModel(p_cfg)
        train_parity_world_model(m_gru, tr_nom, p_cfg, seed=seed, device=dev)

    models_out["matched_gru_sadl"] = {
        "nominal": _eval_v4_rollouts(nom_env, ev_nom, _make_parity_policy_factory(m_gru), seed=seed, mode_tag="pushcube"),
        "mixed_yaw_friction": _eval_v4_rollouts(sh_env, ev_sh, _make_parity_policy_factory(m_gru), seed=seed, mode_tag="pushcube"),
        "health": _safe_grow_health(m_gru, ev_nom, seed=seed),
        "param_count": int(sum(p.numel() for p in m_gru.parameters())),
        "peak_vram_mb": _cuda_peak_vram_mb(dev),
    }

    nom_env._close_renderer()
    sh_env._close_renderer()
    return {
        "seed": int(seed),
        "protocol": protocol,
        "obs_dim": int(nom_cfg.obs_dim),
        "proprio_dim": int(nom_cfg.proprio_dim),
        "elapsed_s": float(time.perf_counter() - t0),
        "integrity_nominal": integ_nom,
        "integrity_mixed_yaw_friction": integ_sh,
        "models": models_out,
    }


def _aggregate_study2(
    per_seed: Dict[str, Any],
    seeds: Sequence[int],
    yaw_aliasing_audit: Dict[str, Any],
) -> Dict[str, Any]:
    proto_summaries: Dict[str, Any] = {}
    metrics = (
        "success_rate",
        "collision_rate",
        "mean_final_dist",
        "overshoot_rate",
        "mean_breakaway_latency",
        "mean_progress_fraction",
        "mean_max_phase",
        "phase_approach",
        "phase_first_contact",
        "phase_stiction_breakaway",
        "phase_sustained_push",
        "phase_slide_and_brake",
        "step_lat_ms",
    )
    for proto in STUDY2_PROTOCOLS:
        proto_summaries[proto] = {}
        for m_name in STUDY2_MODELS:
            proto_summaries[proto][m_name] = {}
            for reg in ("nominal", "mixed_yaw_friction"):
                reg_d: Dict[str, Any] = {}
                for k in metrics:
                    vals = _extract_metric_by_seed(per_seed, (proto, "models", m_name, reg, k), seeds)
                    reg_d[k] = _mean_std(list(vals.values()))
                proto_summaries[proto][m_name][reg] = reg_d
            if m_name != "expert_reference":
                for hk in ("eff_rank_H", "eff_rank_Z", "eff_rank_m"):
                    vals = _extract_metric_by_seed(per_seed, (proto, "models", m_name, "health", hk), seeds)
                    proto_summaries[proto][m_name][hk] = _mean_std(list(vals.values()))

    # Paired cross-protocol comparisons for mqr_jepa_grow (Nominal & Unseen mixed_yaw_friction)
    cross_proto: Dict[str, Dict[str, Any]] = {}
    for reg in ("nominal", "mixed_yaw_friction"):
        fs = _extract_metric_by_seed(per_seed, ("full_state", "models", "mqr_jepa_grow", reg, "success_rate"), seeds)
        ps = _extract_metric_by_seed(per_seed, ("partial_state", "models", "mqr_jepa_grow", reg, "success_rate"), seeds)
        rg = _extract_metric_by_seed(per_seed, ("rgb_proprio", "models", "mqr_jepa_grow", reg, "success_rate"), seeds)
        cross_proto[f"full_vs_partial_{reg}"] = _paired_comparison(fs, ps, seeds)
        cross_proto[f"full_vs_rgb_{reg}"] = _paired_comparison(fs, rg, seeds)
        cross_proto[f"partial_vs_rgb_{reg}"] = _paired_comparison(ps, rg, seeds)
    _add_holm_to_comparisons(cross_proto)

    within_proto: Dict[str, Dict[str, Any]] = {}
    for proto in STUDY2_PROTOCOLS:
        mqr = _extract_metric_by_seed(per_seed, (proto, "models", "mqr_jepa_grow", "nominal", "success_rate"), seeds)
        mk = _extract_metric_by_seed(per_seed, (proto, "models", "intact_sadl_markov", "nominal", "success_rate"), seeds)
        gr = _extract_metric_by_seed(per_seed, (proto, "models", "matched_gru_sadl", "nominal", "success_rate"), seeds)
        within_proto[f"{proto}_mqr_vs_intact_markov"] = _paired_comparison(mqr, mk, seeds)
        within_proto[f"{proto}_mqr_vs_matched_gru"] = _paired_comparison(mqr, gr, seeds)
    _add_holm_to_comparisons(within_proto)

    return {
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "yaw_aliasing_audit": yaw_aliasing_audit,
        "protocol_summaries": proto_summaries,
        "paired_cross_protocol_stats": cross_proto,
        "paired_within_protocol_stats": within_proto,
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# STUDY 3: P2 Shortcut-Free Visual RGB PushCube Memory Ablation (GPU + EGL)
# ---------------------------------------------------------------------------


def _compute_batch_pixel_top2_mask(rgb_norm_btchw: torch.Tensor, ctrl_starts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact v3 8x8 pixel k=5 NN novelty Top-2 and Non-Top-4 prefix masks (used ONLY by v3-Top2 arms!)."""
    bsz, t_plus1, ch, _, _ = rgb_norm_btchw.shape
    dev = rgb_norm_btchw.device
    dt = rgb_norm_btchw.dtype
    with torch.no_grad():
        small = F.adaptive_avg_pool2d(
            rgb_norm_btchw.reshape(bsz * t_plus1, ch, rgb_norm_btchw.shape[-2], rgb_norm_btchw.shape[-1]), (8, 8)
        ).view(bsz, t_plus1, -1)
        t_all = torch.arange(t_plus1, device=dev).unsqueeze(0)
        pref_m = (t_all < ctrl_starts.unsqueeze(1)).to(dt)
        peak2_mask = torch.zeros_like(pref_m)
        non_top4_mask = torch.zeros_like(pref_m)
        for b in range(bsz):
            c_i = max(2, int(ctrl_starts[b].item()))
            sp = small[b, :c_i]
            dmat = torch.cdist(sp, sp, p=2)
            k_nn = min(6, c_i)
            nov = dmat.topk(k=k_nn, dim=-1, largest=False).values[:, 1:].mean(dim=-1)
            nov = nov.clone()
            nov[0] = -1e9
            k2 = min(2, max(1, c_i - 1))
            k4 = min(4, max(1, c_i - 1))
            top2_i = nov.topk(k=k2, dim=0).indices
            top4_i = nov.topk(k=k4, dim=0).indices
            peak2_mask[b, top2_i] = 1.0
            non_top4_mask[b, :c_i] = 1.0
            non_top4_mask[b, top4_i] = 0.0
        return peak2_mask, non_top4_mask


class _FixedFirstSalientLatchMemory(nn.Module):
    """Neural CNN+FixedLatch control: latches ONLY the first salient prefix frame embedding (no recurrence)."""

    def __init__(self, latent_dim: int, mem_dim: int, salience_ratio: float = 1.35) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.mem_dim = int(mem_dim)
        self.salience_ratio = float(salience_ratio)
        self.proj = nn.Sequential(
            nn.Linear(2 * self.latent_dim, self.mem_dim),
            nn.LayerNorm(self.mem_dim),
            nn.GELU(),
        )

    def rollout_sequence(self, z_seq: torch.Tensor, ctrl_starts: Optional[torch.Tensor] = None) -> torch.Tensor:
        # z_seq: [B, T, Z] -> m_seq: [B, T, mem_dim], strictly causal first-event latch!
        bsz, t_len, z_dim = z_seq.shape
        latched = z_seq[:, 0].clone()
        has_latched = torch.zeros(bsz, dtype=torch.bool, device=z_seq.device)
        running_sum = z_seq[:, 0].clone()
        dev_sum = torch.zeros(bsz, device=z_seq.device, dtype=z_seq.dtype)
        m_list: List[torch.Tensor] = []
        for t in range(t_len):
            zt = z_seq[:, t]
            if t >= 1:
                mean_prev = running_sum / float(t)
                dev_t = (zt - mean_prev).norm(dim=-1)
                mean_dev = (dev_sum / float(max(t - 1, 1))).clamp_min(1e-4)
                is_prefix = torch.ones(bsz, dtype=torch.bool, device=z_seq.device)
                if ctrl_starts is not None:
                    is_prefix = t < ctrl_starts
                trig = (~has_latched) & is_prefix & (t >= 2) & (dev_t > self.salience_ratio * mean_dev)
                latched = torch.where(trig.unsqueeze(-1), zt, latched)
                has_latched = has_latched | trig
                running_sum = running_sum + zt.detach()
                dev_sum = dev_sum + dev_t.detach()
            m_list.append(self.proj(torch.cat([latched, zt], dim=-1)))
        return torch.stack(m_list, dim=1)


class _VisualBaselineWrapper(nn.Module):
    """Unified visual RGB memory wrapper for CNN+FixedLatch, CNN+Top2+GRU/LSTM, and CNN+GRU/LSTM-Clean.

    Shares the EXACT same 4x4 ``GrowVisualConvEncoder``, ``hidden_batch`` projector, ``OfficialSADLLoss``,
    JEPA predictor, and 4-slot bilinear INTACT action operator as ``MQRJEPAGrowWorldModel``!
    """

    def __init__(
        self,
        *,
        arm_name: str,
        proprio_dim: int,
        action_dim: int,
        enc_dim: int = 64,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        mem_dim: int = 24,
        rnn_hidden: int = 56,
        seed: int = 0,
    ) -> None:
        super().__init__()
        from mqr.jepa.grow_world_model import (
            GrowVisualConvEncoder,
            OfficialSADLLoss,
            build_grow_projector,
        )

        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.arm_name = str(arm_name)
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.enc_dim = int(enc_dim)
        self.latent_dim = int(latent_dim)
        self.mem_dim = int(mem_dim)
        self.use_top2_mask = arm_name in ("CNN+Top2+GRU", "CNN+Top2+LSTM")
        self.kind = (
            "fixed_latch"
            if arm_name == "CNN+FixedLatch"
            else ("gru" if "GRU" in arm_name else "lstm")
        )

        self.encoder = GrowVisualConvEncoder(
            img_size=64, in_channels=3, proprio_dim=proprio_dim, enc_dim=enc_dim, hidden_dim=hidden_dim
        )
        self.projector = build_grow_projector(enc_dim, hidden_dim, latent_dim, norm="hidden_batch")
        self.sadl = OfficialSADLLoss(gamma=9.0, rho=1e-3, lambda_d=0.015, lambda_s=0.01, demand_type="sigreg")

        if self.kind == "fixed_latch":
            self.latch = _FixedFirstSalientLatchMemory(latent_dim, mem_dim)
            self.rnn = None
            self.rnn_out = None
        elif self.kind == "gru":
            self.latch = None
            self.rnn = nn.GRUCell(latent_dim + action_dim, rnn_hidden)
            self.rnn_out = nn.Sequential(nn.Linear(rnn_hidden, mem_dim), nn.LayerNorm(mem_dim))
            self.rnn_hidden = rnn_hidden
        else:
            self.latch = None
            self.rnn = nn.LSTMCell(latent_dim + action_dim, rnn_hidden)
            self.rnn_out = nn.Sequential(nn.Linear(rnn_hidden, mem_dim), nn.LayerNorm(mem_dim))
            self.rnn_hidden = rnn_hidden

        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + mem_dim + action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.action_operator = nn.Sequential(
            nn.Linear(3 * latent_dim + mem_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def encode(
        self,
        rgb: torch.Tensor | np.ndarray,
        proprio: Optional[torch.Tensor | np.ndarray],
        *,
        update_bn: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from mqr.jepa.visual_zero import normalize_rgb_tensor

        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        rgb_chw = normalize_rgb_tensor(rgb, device=dev, dtype=dt)
        if rgb_chw.ndim == 5:
            bsz, t_len, ch, h_im, w_im = rgb_chw.shape
            lead: Tuple[int, ...] = (bsz, t_len)
            flat_rgb = rgb_chw.reshape(bsz * t_len, ch, h_im, w_im)
            p_f = torch.as_tensor(proprio, device=dev, dtype=dt).reshape(bsz * t_len, -1) if proprio is not None else None
        else:
            bsz, ch, h_im, w_im = rgb_chw.shape
            lead = (bsz,)
            flat_rgb = rgb_chw
            p_f = torch.as_tensor(proprio, device=dev, dtype=dt).reshape(bsz, -1) if proprio is not None else None

        n_tot = flat_rgb.shape[0]
        chunks = [
            self.encoder(flat_rgb[s : min(n_tot, s + 256)], p_f[s : min(n_tot, s + 256)] if p_f is not None else None)
            for s in range(0, n_tot, 256)
        ]
        h_flat = torch.cat(chunks, dim=0)
        if self.training and (h_flat.shape[0] <= 1 or not update_bn):
            self.projector.eval()
            z_flat = self.projector(h_flat)
            self.projector.train()
        else:
            z_flat = self.projector(h_flat)
        return h_flat.view(*lead, self.enc_dim), z_flat.view(*lead, self.latent_dim)

    def forward_sequence(
        self,
        rgb_seq: torch.Tensor,
        proprio_seq: torch.Tensor,
        act_pad: torch.Tensor,
        *,
        ctrl_starts: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        from mqr.jepa.visual_zero import normalize_rgb_tensor

        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        rgb_norm = normalize_rgb_tensor(rgb_seq, device=dev, dtype=dt)
        h_seq, z_seq = self.encode(rgb_norm, proprio_seq, update_bn=self.training)
        bsz, t_len, _ = z_seq.shape

        if self.kind == "fixed_latch":
            assert self.latch is not None
            m_seq = self.latch.rollout_sequence(z_seq, ctrl_starts=ctrl_starts)
        else:
            assert self.rnn is not None and self.rnn_out is not None
            if self.use_top2_mask and ctrl_starts is not None:
                top2_m, _ = _compute_batch_pixel_top2_mask(rgb_norm, ctrl_starts)
                t_grid = torch.arange(t_len, device=dev).unsqueeze(0)
                upd_mask = (top2_m > 0.5) | (t_grid >= ctrl_starts.unsqueeze(1))
            else:
                upd_mask = torch.ones(bsz, t_len, dtype=torch.bool, device=dev)

            h_s = torch.zeros(bsz, self.rnn_hidden, device=dev, dtype=dt)
            c_s = torch.zeros(bsz, self.rnn_hidden, device=dev, dtype=dt)
            pa0 = torch.zeros(bsz, self.action_dim, device=dev, dtype=dt)
            m_list: List[torch.Tensor] = []
            for t in range(t_len):
                pa = pa0 if t == 0 else act_pad[:, t - 1]
                inp = torch.cat([z_seq[:, t], pa], dim=-1)
                um = upd_mask[:, t].unsqueeze(-1)
                if self.kind == "gru":
                    h_cand = self.rnn(inp, h_s)
                    h_s = torch.where(um, h_cand, h_s)
                else:
                    h_cand, c_cand = self.rnn(inp, (h_s, c_s))
                    h_s = torch.where(um, h_cand, h_s)
                    c_s = torch.where(um, c_cand, c_s)
                m_list.append(self.rnn_out(h_s))
            m_seq = torch.stack(m_list, dim=1)

        return {"h_enc_seq": h_seq, "z_seq": z_seq, "m_seq": m_seq}

    def predict_next(self, z_t: torch.Tensor, m_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z_t + self.predictor(torch.cat([z_t, m_t, action], dim=-1))

    def act_direct(self, z_t: torch.Tensor, m_t: torch.Tensor, z_goal: torch.Tensor, prev_a: torch.Tensor) -> torch.Tensor:
        intent = z_goal.detach() - z_t
        feat = torch.cat([z_t, intent, z_t * intent, m_t, prev_a], dim=-1)
        return torch.tanh(self.action_operator(feat))

    def apply_action_head(self, z_t: torch.Tensor, m_t: torch.Tensor, intent: torch.Tensor, prev_a: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([z_t, intent, z_t * intent, m_t, prev_a], dim=-1)
        return torch.tanh(self.action_operator(feat))

    def make_policy(self, ep: Any) -> Callable[[np.ndarray, np.ndarray, int, np.ndarray], np.ndarray]:
        self.eval()
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        g_prop = torch.zeros(1, self.proprio_dim, device=dev, dtype=dt)
        with torch.no_grad():
            _, z_goal = self.encode(ep.goal_rgb, g_prop, update_bn=False)

        pre_rgb = ep.rgb_seq[:-1] if (ep.rgb_seq is not None and len(ep.rgb_seq) > 1) else None
        pre_prop = ep.proprio_seq[:-1] if (pre_rgb is not None) else None
        pre_act = ep.hist_actions if (pre_rgb is not None and len(ep.hist_actions) > 0) else None

        state: Dict[str, Any] = {
            "h": torch.zeros(1, getattr(self, "rnn_hidden", 1), device=dev, dtype=dt),
            "c": torch.zeros(1, getattr(self, "rnn_hidden", 1), device=dev, dtype=dt),
            "latched": None,
            "has_latched": False,
            "running_sum": None,
            "dev_sum": 0.0,
            "t_count": 0,
        }

        if pre_rgb is not None and len(pre_rgb) > 0:
            with torch.no_grad():
                from mqr.jepa.visual_zero import normalize_rgb_tensor

                rgb_pre_t = normalize_rgb_tensor(pre_rgb, device=dev, dtype=dt).unsqueeze(0)
                prop_pre_t = torch.as_tensor(pre_prop, device=dev, dtype=dt).unsqueeze(0)
                _, z_pre = self.encode(rgb_pre_t, prop_pre_t, update_bn=False)
                n_pre = z_pre.shape[1]
                if self.kind == "fixed_latch":
                    state["latched"] = z_pre[:, 0].clone()
                    state["running_sum"] = z_pre[:, 0].clone()
                    state["t_count"] = 1
                    for t in range(1, n_pre):
                        zt = z_pre[:, t]
                        mean_p = state["running_sum"] / float(t)
                        dev_t = float((zt - mean_p).norm().item())
                        mean_d = max(state["dev_sum"] / float(max(t - 1, 1)), 1e-4)
                        if (not state["has_latched"]) and t >= 2 and dev_t > 1.35 * mean_d:
                            state["latched"] = zt.clone()
                            state["has_latched"] = True
                        state["running_sum"] = state["running_sum"] + zt
                        state["dev_sum"] += dev_t
                        state["t_count"] += 1
                else:
                    if self.use_top2_mask:
                        cs_t = torch.tensor([n_pre], device=dev, dtype=torch.long)
                        top2_m, _ = _compute_batch_pixel_top2_mask(rgb_pre_t, cs_t)
                        upd_flags = (top2_m[0] > 0.5).cpu().tolist()
                    else:
                        upd_flags = [True] * n_pre
                    pa0 = torch.zeros(1, self.action_dim, device=dev, dtype=dt)
                    for t in range(n_pre):
                        pa_t = (
                            pa0
                            if (t == 0 or pre_act is None)
                            else torch.as_tensor(pre_act[min(t - 1, len(pre_act) - 1)], device=dev, dtype=dt).view(1, -1)
                        )
                        if upd_flags[t]:
                            inp = torch.cat([z_pre[:, t], pa_t], dim=-1)
                            if self.kind == "gru":
                                state["h"] = self.rnn(inp, state["h"])
                            else:
                                state["h"], state["c"] = self.rnn(inp, (state["h"], state["c"]))

        @torch.no_grad()
        def _policy(rgb_np: np.ndarray, prop_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            p_t = torch.as_tensor(prop_np, device=dev, dtype=dt).view(1, -1)
            pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=dt).view(1, -1)
            _, z_t = self.encode(rgb_np, p_t, update_bn=False)
            if self.kind == "fixed_latch":
                if state["latched"] is None:
                    state["latched"] = z_t.clone()
                m_t = self.latch.proj(torch.cat([state["latched"], z_t], dim=-1))
            else:
                inp = torch.cat([z_t, pa_t], dim=-1)
                if self.kind == "gru":
                    state["h"] = self.rnn(inp, state["h"])
                else:
                    state["h"], state["c"] = self.rnn(inp, (state["h"], state["c"]))
                m_t = self.rnn_out(state["h"])
            act = self.act_direct(z_t, m_t, z_goal, pa_t)
            return act[0].detach().cpu().numpy().astype(np.float32)

        return _policy


def _train_study3_rgb_arm(
    arm_name: str,
    train_eps: Sequence[Any],
    *,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train one Study 3 RGB memory arm with 100% shared 4x4 CNN, Official SADL, and optimization recipe."""
    from mqr.jepa.grow_world_model import MQRJEPAGrowConfig, MQRJEPAGrowWorldModel
    from mqr.jepa.visual_zero import collate_visual_trajectories, normalize_rgb_tensor

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    _reset_cuda_peak(device)

    data = collate_visual_trajectories(train_eps, action_dim=2, proprio_dim=4)
    rgb_all = data["rgb_seq"]
    prop_all = data["proprio_seq"]
    act_all = data["act_seq"]
    goal_rgb_all = data["goal_rgb"]
    goal_prop_all = data["goal_proprio"]
    vm_all = data["valid_mask"]
    cm_all = data["control_mask"]
    cs_all = data["ctrl_starts"]
    n_eps = int(rgb_all.shape[0])
    mb = min(max(4, int(batch_size)), n_eps)

    is_mqr = arm_name.startswith("MQR-") or arm_name == "Full MQR-JEPA-Grow-RGB"
    if not is_mqr:
        model: nn.Module = _VisualBaselineWrapper(
            arm_name=arm_name,
            proprio_dim=4,
            action_dim=2,
            enc_dim=64,
            latent_dim=32,
            hidden_dim=128,
            mem_dim=24,
            rnn_hidden=56,
            seed=seed,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=float(lr) * 0.05)
        idx_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 137)
        nb = device.type == "cuda"
        model.train()
        for _ in range(steps):
            opt.zero_grad()
            idx = torch.randint(0, n_eps, (mb,), generator=idx_rng) if mb < n_eps else torch.arange(n_eps)
            rgb_b = rgb_all[idx].to(device=device, non_blocking=nb)
            prop_b = prop_all[idx].to(device=device, non_blocking=nb)
            act_b = act_all[idx].to(device=device, non_blocking=nb)
            g_rgb_b = goal_rgb_all[idx].to(device=device, non_blocking=nb)
            g_prop_b = goal_prop_all[idx].to(device=device, non_blocking=nb)
            vm_b = vm_all[idx].to(device=device, non_blocking=nb)
            cm_b = cm_all[idx].to(device=device, non_blocking=nb)
            cs_b = cs_all[idx].to(device=device, non_blocking=nb)

            bsz, t_act, _ = act_b.shape
            act_pad = torch.cat([act_b, torch.zeros(bsz, 1, 2, device=device, dtype=act_b.dtype)], dim=1)
            pa_seq = torch.cat([torch.zeros(bsz, 1, 2, device=device, dtype=act_b.dtype), act_b[:, :-1]], dim=1)

            roll = model.forward_sequence(rgb_b, prop_b, act_pad, ctrl_starts=cs_b)
            h_seq, z_seq, m_seq = roll["h_enc_seq"], roll["z_seq"], roll["m_seq"]
            h_goal, z_goal = model.encode(g_rgb_b, g_prop_b, update_bn=False)

            z_pred = model.predict_next(
                z_seq[:, :-1].reshape(bsz * t_act, -1),
                m_seq[:, :-1].reshape(bsz * t_act, -1),
                act_b.reshape(bsz * t_act, -1),
            ).view(bsz, t_act, -1)
            loss_pred = ((z_pred - z_seq[:, 1:].detach()).pow(2).mean(dim=-1) * vm_b).sum() / vm_b.sum().clamp_min(1.0)

            zg_rep = z_goal.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)
            z_in = z_seq[:, :-1].reshape(bsz * t_act, -1)
            m_in = m_seq[:, :-1].reshape(bsz * t_act, -1)
            pa_in = pa_seq.reshape(bsz * t_act, -1)
            a_goal = model.act_direct(z_in, m_in, zg_rep, pa_in).view(bsz, t_act, -1)
            a_local = model.apply_action_head(
                z_in, m_in, (z_seq[:, 1:] - z_seq[:, :-1]).reshape(bsz * t_act, -1), pa_in
            ).view(bsz, t_act, -1)
            c_den = cm_b.sum().clamp_min(1.0)
            act_sq = (a_goal - act_b).pow(2).mean(dim=-1)
            b_idx = torch.arange(bsz, device=device)
            t_grid = torch.arange(t_act, device=device).unsqueeze(0)
            first_m = (t_grid == cs_b.unsqueeze(1)).to(act_b.dtype) * cm_b
            loss_first = (act_sq * first_m).sum() / first_m.sum().clamp_min(1.0)
            m_dec = m_seq[b_idx, cs_b]
            a_dec_seq = model.act_direct(
                z_in, m_dec.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1), zg_rep, pa_in
            ).view(bsz, t_act, -1)
            loss_act = 0.5 * ((act_sq * cm_b).sum() / c_den) + 0.5 * (((a_dec_seq - act_b).pow(2).mean(dim=-1) * cm_b).sum() / c_den) + 0.75 * loss_first
            loss_loc = ((a_local - act_b).pow(2).mean(dim=-1) * cm_b).sum() / c_den

            # Official 3D [B, T+1, D] SADL layout (matching #289 / #293!)
            h_3d = torch.cat([h_seq, h_goal.unsqueeze(1)], dim=1)
            z_3d = torch.cat([z_seq, z_goal.unsqueeze(1)], dim=1)
            loss_sadl, _ = model.sadl(h_3d, z_3d)

            total = 1.0 * loss_pred + 1.8 * loss_act + 0.4 * loss_loc + loss_sadl
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

        model.eval()
        return model, {
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "peak_vram_mb": _cuda_peak_vram_mb(device),
        }

    # MQR-JEPA-Grow-RGB ablation arms (strict single-variable toggles!)
    use_v3_top2 = arm_name == "MQR-v3-Top2"
    use_mem_bot = arm_name != "MQR-no-MemBot"
    use_idemp = arm_name != "MQR-no-Idemp"
    n_rings = 1 if arm_name == "MQR-no-Top2" else 2

    cfg = MQRJEPAGrowConfig.for_visual(
        backbone="cnn",
        proprio_dim=4,
        action_dim=2,
        enc_dim=64,
        latent_dim=32,
        hidden_dim=128,
        mem_dim=24,
        ring_dim=24,
        dyn_dim=12,
        ring_hidden_dim=32,
        initial_rings=n_rings,
        init_extra_rings_nonzero=(n_rings > 1),
        use_ring=True,
        use_surprise_ring=False,
        use_sadl=True,
        lambda_d=0.015,
        lambda_s=0.01,
        use_mem_bottleneck=use_mem_bot,
        w_mem_bot=0.75 if use_mem_bot else 0.0,
        w_po_idemp=1.5 if use_idemp else 0.0,
        w_gate_reg=0.08,
        gate_init_bias=-0.2,
        gate_deadzone=0.10,
    )
    mqr_model = MQRJEPAGrowWorldModel(cfg).to(device)
    # Give ring parameters clean plasticity alongside shared CNN/projector/predictor
    ring_pids = {id(p) for p in mqr_model.rings.parameters()} | {id(p) for p in mqr_model.ring_projections.parameters()}
    ring_params = [p for p in mqr_model.parameters() if id(p) in ring_pids]
    other_params = [p for p in mqr_model.parameters() if id(p) not in ring_pids]
    opt = torch.optim.AdamW(
        [{"params": other_params, "lr": float(lr)}, {"params": ring_params, "lr": float(lr) * 2.0}],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=float(lr) * 0.05)
    idx_rng = torch.Generator(device="cpu").manual_seed(int(seed) + 137)
    dev_rng = torch.Generator(device=device).manual_seed(int(seed) + 271)
    nb = device.type == "cuda"

    mqr_model.train()
    for step_i in range(steps):
        opt.zero_grad()
        idx = torch.randint(0, n_eps, (mb,), generator=idx_rng) if mb < n_eps else torch.arange(n_eps)
        rgb_b = rgb_all[idx].to(device=device, non_blocking=nb)
        prop_b = prop_all[idx].to(device=device, non_blocking=nb)
        act_b = act_all[idx].to(device=device, non_blocking=nb)
        g_rgb_b = goal_rgb_all[idx].to(device=device, non_blocking=nb)
        g_prop_b = goal_prop_all[idx].to(device=device, non_blocking=nb)
        vm_b = vm_all[idx].to(device=device, non_blocking=nb)
        cm_b = cm_all[idx].to(device=device, non_blocking=nb)
        cs_b = cs_all[idx].to(device=device, non_blocking=nb)

        bsz, t_act, _ = act_b.shape
        t_plus1 = t_act + 1
        act_pad = torch.cat([act_b, torch.zeros(bsz, 1, 2, device=device, dtype=act_b.dtype)], dim=1)
        pa_seq = torch.cat([torch.zeros(bsz, 1, 2, device=device, dtype=act_b.dtype), act_b[:, :-1]], dim=1)

        roll = mqr_model.forward_sequence(rgb_b, act_pad, proprio_seq=prop_b)
        h_seq = roll["h_enc_seq"]
        z_seq = roll["z_seq"]
        m_seq = roll["m_seq"]
        hd_seq = roll["h_dyn_seq"]
        u_seq = roll["u_mean_seq"].squeeze(-1)
        g_seq = roll["g_mean_seq"].squeeze(-1)
        h_goal, z_goal = mqr_model.encode(g_rgb_b, g_prop_b, update_bn=False)

        # 1) JEPA forward prediction
        z_pred = mqr_model.predict_next(
            z_seq[:, :-1].reshape(bsz * t_act, -1),
            m_seq[:, :-1].reshape(bsz * t_act, -1),
            act_b.reshape(bsz * t_act, -1),
            h_dyn=hd_seq[:, :-1].reshape(bsz * t_act, -1),
        ).view(bsz, t_act, -1)
        loss_pred = ((z_pred - z_seq[:, 1:].detach()).pow(2).mean(dim=-1) * vm_b).sum() / vm_b.sum().clamp_min(1.0)

        # 2) Goal & local action + optional anti-shortcut m_t-only bottleneck at decision step cs
        z_in = z_seq[:, :-1].reshape(bsz * t_act, -1)
        m_in = m_seq[:, :-1].reshape(bsz * t_act, -1)
        hd_in = hd_seq[:, :-1].reshape(bsz * t_act, -1)
        zg_rep = z_goal.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1)
        pa_in = pa_seq.reshape(bsz * t_act, -1)

        a_goal = mqr_model.act_direct(z_in, m_in, hd_in, zg_rep, pa_in).view(bsz, t_act, -1)
        a_local = mqr_model._apply_action_head(
            z_in, m_in, hd_in, (z_seq[:, 1:] - z_seq[:, :-1]).reshape(bsz * t_act, -1), pa_in
        ).view(bsz, t_act, -1)
        c_den = cm_b.sum().clamp_min(1.0)
        act_sq = (a_goal - act_b).pow(2).mean(dim=-1)
        b_idx = torch.arange(bsz, device=device)
        t_grid = torch.arange(t_act, device=device).unsqueeze(0)
        first_m = (t_grid == cs_b.unsqueeze(1)).to(act_b.dtype) * cm_b
        loss_first = (act_sq * first_m).sum() / first_m.sum().clamp_min(1.0)

        m_dec = m_seq[b_idx, cs_b]
        a_dec_seq = mqr_model.act_direct(
            z_in, m_dec.unsqueeze(1).expand(bsz, t_act, -1).reshape(bsz * t_act, -1), hd_in, zg_rep, pa_in
        ).view(bsz, t_act, -1)
        loss_act = (
            0.50 * ((act_sq * cm_b).sum() / c_den)
            + 0.50 * (((a_dec_seq - act_b).pow(2).mean(dim=-1) * cm_b).sum() / c_den)
            + 0.75 * loss_first
        )
        if use_mem_bot:
            a_dec_tgt = act_b[b_idx, cs_b]
            a_bot = mqr_model.act_direct(
                torch.zeros_like(z_seq[b_idx, cs_b]),
                m_dec,
                torch.zeros_like(hd_seq[b_idx, cs_b]),
                torch.zeros_like(z_goal),
                torch.zeros_like(pa_seq[b_idx, cs_b]),
            )
            loss_act = loss_act + 0.75 * (a_bot - a_dec_tgt).pow(2).mean()
        loss_loc = ((a_local - act_b).pow(2).mean(dim=-1) * cm_b).sum() / c_den

        # 3) Official 3D [B, T+1, D] SADL anti-collapse (matching #289 / #293!)
        h_3d = torch.cat([h_seq, h_goal.unsqueeze(1)], dim=1)
        z_3d = torch.cat([z_seq, z_goal.unsqueeze(1)], dim=1)
        loss_sadl, _ = mqr_model.sadl(h_3d, z_3d)

        # 4) Gate sparsity + Idempotence (ONLY MQR-v3-Top2 uses v3 8x8 pixel Top-2; ALL v4 arms are 100% Top-2 FREE!)
        frac = float(step_i) / float(max(steps - 1, 1))
        t_all = torch.arange(t_plus1, device=device).unsqueeze(0)
        pref_m = (t_all < cs_b.unsqueeze(1)).to(z_seq.dtype)
        loss_gate = z_seq.new_zeros(())
        loss_idemp = z_seq.new_zeros(())

        if use_v3_top2:
            # Deliberately reproduces v3 visual_zero.py 8x8 pixel Top-2 novelty supervision (starts early at 0.05!)
            gate_scale = min(1.0, max(0.0, (frac - 0.05) / 0.25))
            if gate_scale > 0.0:
                rgb_norm = normalize_rgb_tensor(rgb_b, device=device, dtype=z_seq.dtype)
                peak2_m, non_top4_m = _compute_batch_pixel_top2_mask(rgb_norm, cs_b)
                l_close = ((F.relu(u_seq - 0.125) + 3.0 * g_seq) * non_top4_m).sum() / non_top4_m.sum().clamp_min(1.0)
                l_open = (F.relu(0.55 - u_seq) * peak2_m).sum() / peak2_m.sum().clamp_min(1.0)
                loss_gate = gate_scale * (0.55 * l_close + 0.35 * l_open)
                if use_idemp:
                    # Replay non-top-4 prefix frames
                    z_d = z_seq.detach()
                    dj_d = torch.zeros_like(z_d)
                    if roll["z_hat_seq"].shape[1] == t_act:
                        dj_d[:, 1:] = z_d[:, 1:] - roll["z_hat_seq"].detach()
                    idemp_terms = []
                    for r_idx, ring in enumerate(mqr_model.rings):
                        h_cur = roll["h_rings_seq"][r_idx][b_idx, cs_b].detach()
                        h_tgt = h_cur
                        for _ in range(6):
                            scores = non_top4_m + 1e-4 * torch.rand(bsz, t_plus1, generator=dev_rng, device=device)
                            ti = scores.argmax(dim=1)
                            h_cur, _ = ring.step(h_cur, z_d[b_idx, ti], dj_d[b_idx, ti])
                        idemp_terms.append(F.mse_loss(h_cur, h_tgt))
                    loss_idemp = 1.5 * gate_scale * torch.stack(idemp_terms).mean()
        else:
            # Pure self-supervised learned event-clock gate (ZERO pixel Top-2 oracle!):
            # Warmup for 30% so CNN + rings learn to recognize cues before sharpening curtain deadzone!
            gate_scale = min(1.0, max(0.0, (frac - 0.30) / 0.35))
            if gate_scale > 0.0:
                k_ex = min(6, max(2, int(cs_b.min().item()) - 2))
                scores_u = u_seq.detach().masked_fill(pref_m < 0.5, -1e9)
                topk_i = scores_u.topk(k=k_ex, dim=1).indices
                ex_m = torch.zeros_like(pref_m)
                ex_m.scatter_(1, topk_i, 1.0)
                non_top_m = (pref_m * (1.0 - ex_m)).clamp_min(0.0)
                l_close = (
                    (F.relu(u_seq - 0.11) + 1.5 * g_seq) * non_top_m
                ).sum() / non_top_m.sum().clamp_min(1.0)
                loss_gate = gate_scale * 0.18 * l_close

                if use_idemp and int(cs_b.min().item()) > k_ex + 2:
                    # Replay 8 lowest-learned-gate routine prefix frames on h_dec -> L=16->32 invariance!
                    z_d = z_seq.detach()
                    dj_d = torch.zeros_like(z_d)
                    if roll["z_hat_seq"].shape[1] == t_act:
                        dj_d[:, 1:] = z_d[:, 1:] - roll["z_hat_seq"].detach()
                    low_scores = u_seq.detach().masked_fill(non_top_m < 0.5, 1e9)
                    n_pool = min(10, max(2, int(cs_b.min().item()) - k_ex))
                    low_pool = low_scores.topk(k=n_pool, dim=1, largest=False).indices
                    idemp_terms = []
                    for r_idx, ring in enumerate(mqr_model.rings):
                        h_cur = roll["h_rings_seq"][r_idx][b_idx, cs_b].detach()
                        h_tgt = h_cur
                        for _ in range(8):
                            pick = torch.randint(0, n_pool, (bsz,), generator=dev_rng, device=device)
                            ti = low_pool[b_idx, pick]
                            h_cur, _ = ring.step(h_cur, z_d[b_idx, ti], dj_d[b_idx, ti])
                        idemp_terms.append(F.mse_loss(h_cur, h_tgt))
                    loss_idemp = 1.5 * gate_scale * torch.stack(idemp_terms).mean()

        total = 1.0 * loss_pred + 1.8 * loss_act + 0.4 * loss_loc + loss_sadl + loss_gate + loss_idemp
        total.backward()
        torch.nn.utils.clip_grad_norm_(mqr_model.parameters(), 1.5)
        opt.step()
        sched.step()

    mqr_model.eval()
    return mqr_model, {
        "param_count": int(sum(p.numel() for p in mqr_model.parameters())),
        "peak_vram_mb": _cuda_peak_vram_mb(device),
    }


def _run_study3_seed(
    seed: int,
    smoke: bool,
    device_str: str,
    code_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one complete seed of Study 3 (Shortcut-Free RGB PushCube Memory Ablation, 10 arms, L=16 & L=32)."""
    if code_dir:
        bind_jepa_code_dir(code_dir)

    from mqr.jepa.contact_benchmark_v4 import (
        PushCubeV4Config,
        PushCubeV4Env,
        audit_v4_dataset_integrity,
        eval_first_event_latch_baseline,
        eval_oracle_memory_decoder,
        eval_peak_and_ema_baselines,
        eval_pixel_top2_novelty_baseline,
        generate_pushcube_v4_dataset,
    )
    from mqr.jepa.official_baselines import FirstEventLatchBaseline, PixelTop2NoveltyBaseline

    t0 = time.perf_counter()
    dev = torch.device(device_str)

    n_train = 32 if smoke else 96
    n_eval_16 = 16 if smoke else 24
    n_eval_32 = 8 if smoke else 16
    steps = 80 if smoke else 240
    bs = 16
    lr = 2e-3

    cfg_16 = PushCubeV4Config(obs_protocol="rgb_proprio", mode="memory_v4", event_window=14, delay=16)
    cfg_32 = PushCubeV4Config(obs_protocol="rgb_proprio", mode="memory_v4", event_window=14, delay=32)

    tr_16 = generate_pushcube_v4_dataset(seed * 1000 + 201, n_train, cfg_16, paired_query=True)
    ev_16 = generate_pushcube_v4_dataset(seed * 1000 + 202, n_eval_16, cfg_16, paired_query=True)
    ev_32 = generate_pushcube_v4_dataset(seed * 1000 + 203, n_eval_32, cfg_32, paired_query=True)

    integ_16 = audit_v4_dataset_integrity(tr_16, ev_16, require_unique_paths=True)
    integ_32 = audit_v4_dataset_integrity(tr_16, ev_32, require_unique_paths=True)

    # Programmatic anti-shortcut gate audit on this seed's exact train/eval episodes!
    fel_dict = eval_first_event_latch_baseline(tr_16, ev_16, is_rgb=True)
    pix_top2 = eval_pixel_top2_novelty_baseline(tr_16, ev_16, top_k=2, give_oracle_query=True)
    pix_top4 = eval_pixel_top2_novelty_baseline(tr_16, ev_16, top_k=4, give_oracle_query=True)
    peak_ema = eval_peak_and_ema_baselines(tr_16, ev_16, is_rgb=True)
    oracle_dict = eval_oracle_memory_decoder(ev_16, is_rgb=True)

    # Also cross-check with official_baselines.py non-neural auditors
    ob_fel = FirstEventLatchBaseline(modality="rgb", readout="ridge").fit(tr_16).score_binary(ev_16)
    ob_top2 = PixelTop2NoveltyBaseline(top_k=2, readout="ridge").fit(tr_16).score_binary(ev_16)
    expert_L16 = float(np.mean([float(bool(e.meta.get("expert_reached", False))) for e in ev_16]))

    antishortcut_audit = {
        "first_event_latch_acc": float(fel_dict["max_acc"]),
        "first_event_raw_acc": float(fel_dict["first_event_raw_acc"]),
        "first_event_with_query_acc": float(fel_dict["first_event_with_query_acc"]),
        "official_first_event_latch_acc": float(ob_fel),
        "pixel_top2_1nn_acc": float(pix_top2["pixel_top2_1nn_acc"]),
        "pixel_top2_bag_1nn_acc": float(pix_top2["pixel_top2_bag_1nn_acc"]),
        "pixel_top2_ridge_acc": float(pix_top2["pixel_top2_ridge_acc"]),
        "official_pixel_top2_ridge_acc": float(ob_top2),
        "pixel_top2_cue_hit_rate": float(pix_top2["cue_frame_hit_rate"]),
        "pixel_top4_cue_hit_rate": float(pix_top4["cue_frame_hit_rate"]),
        "pixel_peak_acc": float(peak_ema["peak_1nn_acc"]),
        "pixel_ema_acc": float(peak_ema["ema_1nn_acc"]),
        "oracle_pixel_causal_acc": float(oracle_dict["oracle_regime_acc"]),
        "expert_closed_loop_L16": expert_L16,
    }

    env_16 = PushCubeV4Env(cfg_16)
    env_32 = PushCubeV4Env(cfg_32)
    arms_out: Dict[str, Any] = {}

    for arm_name in STUDY3_ARMS:
        t_arm = time.perf_counter()
        model, train_meta = _train_study3_rgb_arm(
            arm_name,
            tr_16,
            seed=seed,
            steps=steps,
            batch_size=bs,
            lr=lr,
            device=dev,
        )
        if isinstance(model, _VisualBaselineWrapper):
            fac = lambda ep, _s, _m=model: _m.make_policy(ep)
        else:
            fac = _make_grow_policy_factory(model, mode="direct")

        res_16 = _eval_v4_rollouts(env_16, ev_16, fac, seed=seed, mode_tag="pushcube")
        res_32 = _eval_v4_rollouts(env_32, ev_32, fac, seed=seed + 500, mode_tag="pushcube")
        health = _safe_grow_health(model, ev_16, seed=seed)

        arms_out[arm_name] = {
            "L16": res_16,
            "L32_extrap": res_32,
            "health": health,
            "param_count": int(train_meta["param_count"]),
            "peak_vram_mb": float(train_meta["peak_vram_mb"]),
            "arm_elapsed_s": float(time.perf_counter() - t_arm),
        }
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    env_16._close_renderer()
    env_32._close_renderer()
    return {
        "seed": int(seed),
        "elapsed_s": float(time.perf_counter() - t0),
        "integrity_L16": integ_16,
        "integrity_L32": integ_32,
        "antishortcut_audit": antishortcut_audit,
        "arms": arms_out,
    }


def _aggregate_study3(per_seed: Dict[str, Any], seeds: Sequence[int]) -> Dict[str, Any]:
    # Aggregate anti-shortcut audit across all 12 seeds (confirming <= 0.55!)
    as_keys = (
        "first_event_latch_acc",
        "official_first_event_latch_acc",
        "pixel_top2_1nn_acc",
        "pixel_top2_bag_1nn_acc",
        "pixel_top2_ridge_acc",
        "official_pixel_top2_ridge_acc",
        "pixel_top2_cue_hit_rate",
        "pixel_top4_cue_hit_rate",
        "pixel_peak_acc",
        "pixel_ema_acc",
        "oracle_pixel_causal_acc",
        "expert_closed_loop_L16",
    )
    as_summary = {
        k: _mean_std(list(_extract_metric_by_seed(per_seed, ("antishortcut_audit", k), seeds).values()))
        for k in as_keys
    }
    as_summary["gate_first_latch_le_055"] = bool(as_summary["first_event_latch_acc"]["mean"] <= 0.55)
    as_summary["gate_pixel_top2_le_055"] = bool(
        max(
            as_summary["pixel_top2_1nn_acc"]["mean"],
            as_summary["pixel_top2_bag_1nn_acc"]["mean"],
            as_summary["pixel_top2_ridge_acc"]["mean"],
        )
        <= 0.55
    )
    as_summary["gate_oracle_ge_099"] = bool(as_summary["oracle_pixel_causal_acc"]["mean"] >= 0.99)
    as_summary["all_antishortcut_gates_passed"] = bool(
        as_summary["gate_first_latch_le_055"]
        and as_summary["gate_pixel_top2_le_055"]
        and as_summary["gate_oracle_ge_099"]
    )

    arm_summaries: Dict[str, Any] = {}
    metrics = (
        "success_rate",
        "first_action_correct",
        "collision_rate",
        "mean_final_dist",
        "phase_approach",
        "phase_first_contact",
        "phase_stiction_breakaway",
        "phase_sustained_push",
        "phase_slide_and_brake",
        "step_lat_ms",
    )
    for arm in STUDY3_ARMS:
        entry: Dict[str, Any] = {}
        for split_k in ("L16", "L32_extrap"):
            entry[split_k] = {
                m: _mean_std(list(_extract_metric_by_seed(per_seed, ("arms", arm, split_k, m), seeds).values()))
                for m in metrics
            }
        for hk in ("eff_rank_H", "eff_rank_Z", "eff_rank_m"):
            entry[hk] = _mean_std(list(_extract_metric_by_seed(per_seed, ("arms", arm, "health", hk), seeds).values()))
        entry["param_count"] = _mean_std(list(_extract_metric_by_seed(per_seed, ("arms", arm, "param_count"), seeds).values()))
        entry["peak_vram_mb"] = _mean_std(list(_extract_metric_by_seed(per_seed, ("arms", arm, "peak_vram_mb"), seeds).values()))
        arm_summaries[arm] = entry

    # Exact paired comparisons: Full MQR-JEPA-Grow-RGB vs EVERY other arm (on L16 and L32_extrap!)
    comps_16: Dict[str, Dict[str, Any]] = {}
    comps_32: Dict[str, Dict[str, Any]] = {}
    full_16 = _extract_metric_by_seed(per_seed, ("arms", "Full MQR-JEPA-Grow-RGB", "L16", "success_rate"), seeds)
    full_32 = _extract_metric_by_seed(per_seed, ("arms", "Full MQR-JEPA-Grow-RGB", "L32_extrap", "success_rate"), seeds)
    for other in STUDY3_ARMS:
        if other == "Full MQR-JEPA-Grow-RGB":
            continue
        o16 = _extract_metric_by_seed(per_seed, ("arms", other, "L16", "success_rate"), seeds)
        o32 = _extract_metric_by_seed(per_seed, ("arms", other, "L32_extrap", "success_rate"), seeds)
        comps_16[f"Full_vs_{other}"] = _paired_comparison(full_16, o16, seeds)
        comps_32[f"Full_vs_{other}"] = _paired_comparison(full_32, o32, seeds)
    _add_holm_to_comparisons(comps_16)
    _add_holm_to_comparisons(comps_32)

    return {
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "antishortcut_audit_summary": as_summary,
        "arm_summaries": arm_summaries,
        "paired_stats_L16": comps_16,
        "paired_stats_L32_extrap": comps_32,
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# STUDY 4: P3 Arm3D-Reach Collision Fix & Arm3D-PickPlace 7-Stage Funnel
# ---------------------------------------------------------------------------


def _run_study4_reach_rgb_seed(
    seed: int,
    smoke: bool,
    device_str: str,
    code_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Part 4A Visual RGB Arm3D-Reach collision-fix ablation on an isolated GPU."""
    if code_dir:
        bind_jepa_code_dir(code_dir)

    from mqr.jepa.contact_benchmark_v4 import (
        Arm3DV4Config,
        Arm3DV4Env,
        audit_v4_dataset_integrity,
        generate_arm3d_v4_dataset,
    )
    from mqr.jepa.grow_world_model import MQRJEPAGrowConfig, build_grow_projector, train_grow_world_model
    from mqr.jepa.visual_zero import VisualConvEncoder

    t0 = time.perf_counter()
    dev = torch.device(device_str)

    n_train = 24 if smoke else 48
    n_eval = 10 if smoke else 20
    steps = 70 if smoke else 150
    bs = 16
    lr = 2e-3

    cfg = Arm3DV4Config(task="reach", obs_protocol="rgb_proprio", shift_name="nominal")
    tr_eps = generate_arm3d_v4_dataset(seed * 1000 + 301, n_train, cfg)
    ev_eps = generate_arm3d_v4_dataset(seed * 1000 + 302, n_eval, cfg)
    integ = audit_v4_dataset_integrity(tr_eps, ev_eps, require_unique_paths=True)
    env = Arm3DV4Env(cfg)

    arms_out: Dict[str, Any] = {}

    def _build_2x8_enc_proj(sd: int) -> Tuple[nn.Module, nn.Sequential]:
        torch.manual_seed(int(sd))
        np.random.seed(int(sd))
        enc = VisualConvEncoder(
            img_size=64, in_channels=3, proprio_dim=cfg.proprio_dim, enc_dim=64, hidden_dim=128
        )
        proj = build_grow_projector(64, 128, 32, norm="hidden_batch")
        return enc, proj

    # Arm 1: v3_legacy_2x8_membot (2x8 vertical collapse + pose-blind MemBot)
    _reset_cuda_peak(dev)
    enc1, proj1 = _build_2x8_enc_proj(seed)
    c1 = MQRJEPAGrowConfig.for_visual(
        backbone="cnn",
        proprio_dim=cfg.proprio_dim,
        action_dim=cfg.action_dim,
        use_ring=True,
        use_sadl=True,
        use_mem_bottleneck=True,
        w_mem_bot=0.75,
        w_goal_act=1.5,
    )
    m1 = train_grow_world_model(
        tr_eps, c1, seed=seed, steps=steps, batch_size=bs, lr=lr,
        encoder=enc1, projector=proj1, allow_ring_on_markov=True, device=dev,
    )
    arms_out["v3_legacy_2x8_membot"] = {
        **_eval_v4_rollouts(env, ev_eps, _make_grow_policy_factory(m1, mode="direct"), seed=seed, mode_tag="reach"),
        "peak_vram_mb": _cuda_peak_vram_mb(dev),
        "param_count": int(sum(p.numel() for p in m1.parameters())),
    }
    del m1

    # Arm 2: v4_fix_no_membot_2x8 (removes pose-blind MemBot ONLY)
    _reset_cuda_peak(dev)
    enc2, proj2 = _build_2x8_enc_proj(seed)
    c2 = MQRJEPAGrowConfig.for_visual(
        backbone="cnn",
        proprio_dim=cfg.proprio_dim,
        action_dim=cfg.action_dim,
        use_ring=True,
        use_sadl=True,
        use_mem_bottleneck=False,
        w_mem_bot=0.0,
        w_goal_act=1.5,
    )
    m2 = train_grow_world_model(
        tr_eps, c2, seed=seed, steps=steps, batch_size=bs, lr=lr,
        encoder=enc2, projector=proj2, allow_ring_on_markov=True, device=dev,
    )
    arms_out["v4_fix_no_membot_2x8"] = {
        **_eval_v4_rollouts(env, ev_eps, _make_grow_policy_factory(m2, mode="direct"), seed=seed, mode_tag="reach"),
        "peak_vram_mb": _cuda_peak_vram_mb(dev),
        "param_count": int(sum(p.numel() for p in m2.parameters())),
    }
    del m2

    # Arm 3: v4_fix_4x4_pyramid_membot (upgrades to 4x4 vertical-preserving CNN ONLY)
    _reset_cuda_peak(dev)
    c3 = MQRJEPAGrowConfig.for_visual(
        backbone="cnn",
        proprio_dim=cfg.proprio_dim,
        action_dim=cfg.action_dim,
        use_ring=True,
        use_sadl=True,
        use_mem_bottleneck=True,
        w_mem_bot=0.75,
        w_goal_act=1.5,
    )
    m3 = train_grow_world_model(
        tr_eps, c3, seed=seed, steps=steps, batch_size=bs, lr=lr,
        allow_ring_on_markov=True, device=dev,
    )
    arms_out["v4_fix_4x4_pyramid_membot"] = {
        **_eval_v4_rollouts(env, ev_eps, _make_grow_policy_factory(m3, mode="direct"), seed=seed, mode_tag="reach"),
        "peak_vram_mb": _cuda_peak_vram_mb(dev),
        "param_count": int(sum(p.numel() for p in m3.parameters())),
    }
    del m3

    # Arm 4 & 5: v4_full_collision_fix (4x4 vertical-preserving CNN + NO pose-blind MemBot + Official SADL, Direct & Guarded)
    _reset_cuda_peak(dev)
    c4 = MQRJEPAGrowConfig.for_visual(
        backbone="cnn",
        proprio_dim=cfg.proprio_dim,
        action_dim=cfg.action_dim,
        use_ring=True,
        use_sadl=True,
        use_mem_bottleneck=False,
        w_mem_bot=0.0,
        w_goal_act=1.5,
    )
    m4 = train_grow_world_model(
        tr_eps, c4, seed=seed, steps=steps, batch_size=bs, lr=lr,
        allow_ring_on_markov=True, device=dev,
    )
    vram4 = _cuda_peak_vram_mb(dev)
    p4 = int(sum(p.numel() for p in m4.parameters()))
    arms_out["v4_full_collision_fix_direct"] = {
        **_eval_v4_rollouts(env, ev_eps, _make_grow_policy_factory(m4, mode="direct"), seed=seed, mode_tag="reach"),
        "peak_vram_mb": vram4,
        "param_count": p4,
    }
    arms_out["v4_full_collision_fix_guarded"] = {
        **_eval_v4_rollouts(env, ev_eps, _make_grow_policy_factory(m4, mode="guarded"), seed=seed, mode_tag="reach"),
        "peak_vram_mb": vram4,
        "param_count": p4,
    }
    del m4
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    env._close_renderer()
    return {
        "seed": int(seed),
        "elapsed_s": float(time.perf_counter() - t0),
        "integrity": integ,
        "arms": arms_out,
    }


def _run_study4_state_seed(args: Tuple[int, bool, Optional[str]]) -> Tuple[int, Dict[str, Any]]:
    """Run Part 4A State Arm3D-Reach AND Part 4B Arm3D-PickPlace 7-Stage Funnel on CPU."""
    seed, smoke, code_dir = args
    torch.set_num_threads(1)
    if code_dir:
        bind_jepa_code_dir(code_dir)

    from mqr.jepa.contact_benchmark_v4 import (
        Arm3DV4Config,
        Arm3DV4Env,
        audit_v4_dataset_integrity,
        generate_arm3d_v4_dataset,
    )
    from mqr.jepa.grow_world_model import MQRJEPAGrowConfig, train_grow_world_model

    t0 = time.perf_counter()
    n_tr_r = 32 if smoke else 64
    n_ev_r = 12 if smoke else 24
    steps_r = 100 if smoke else 220

    # --- Part 4A State: Arm3D-Reach partial_state (no barrier info) vs full_state (barrier x,y,h exposed) ---
    r_part_cfg = Arm3DV4Config(task="reach", obs_protocol="partial_state", shift_name="nominal")
    r_full_cfg = Arm3DV4Config(task="reach", obs_protocol="full_state", shift_name="nominal")
    tr_rp = generate_arm3d_v4_dataset(seed * 1000 + 311, n_tr_r, r_part_cfg)
    ev_rp = generate_arm3d_v4_dataset(seed * 1000 + 312, n_ev_r, r_part_cfg)
    tr_rf = generate_arm3d_v4_dataset(seed * 1000 + 311, n_tr_r, r_full_cfg)
    ev_rf = generate_arm3d_v4_dataset(seed * 1000 + 312, n_ev_r, r_full_cfg)
    integ_rp = audit_v4_dataset_integrity(tr_rp, ev_rp, require_unique_paths=True)
    integ_rf = audit_v4_dataset_integrity(tr_rf, ev_rf, require_unique_paths=True)

    env_rp = Arm3DV4Env(r_part_cfg)
    env_rf = Arm3DV4Env(r_full_cfg)

    m_rp = train_grow_world_model(
        tr_rp,
        MQRJEPAGrowConfig(
            obs_mode="state", obs_dim=r_part_cfg.obs_dim, action_dim=4,
            enc_dim=40, latent_dim=20, hidden_dim=80, mem_dim=16, ring_dim=16, dyn_dim=8,
            use_ring=True, use_sadl=True, w_goal_act=1.5,
        ),
        seed=seed, steps=steps_r, batch_size=32, lr=2e-3, allow_ring_on_markov=True, device="cpu",
    )
    m_rf = train_grow_world_model(
        tr_rf,
        MQRJEPAGrowConfig(
            obs_mode="state", obs_dim=r_full_cfg.obs_dim, action_dim=4,
            enc_dim=40, latent_dim=20, hidden_dim=80, mem_dim=16, ring_dim=16, dyn_dim=8,
            use_ring=True, use_sadl=True, w_goal_act=1.5,
        ),
        seed=seed, steps=steps_r, batch_size=32, lr=2e-3, allow_ring_on_markov=True, device="cpu",
    )
    reach_state_arms = {
        "state_partial_no_barrier": _eval_v4_rollouts(env_rp, ev_rp, _make_grow_policy_factory(m_rp, mode="direct"), seed=seed, mode_tag="reach"),
        "state_full_with_barrier_direct": _eval_v4_rollouts(env_rf, ev_rf, _make_grow_policy_factory(m_rf, mode="direct"), seed=seed, mode_tag="reach"),
        "state_full_with_barrier_guarded": _eval_v4_rollouts(env_rf, ev_rf, _make_grow_policy_factory(m_rf, mode="guarded"), seed=seed, mode_tag="reach"),
        "expert_reference": _eval_v4_rollouts(
            env_rf, ev_rf, lambda ep, _s: (lambda obs, step, pa: env_rf.expert_action()), seed=seed, mode_tag="reach"
        ),
    }

    # --- Part 4B: Arm3D-PickPlace 7-Stage Funnel (6-arm surgical remediation ladder + expert) ---
    n_tr_p = 36 if smoke else 80
    n_ev_p = 12 if smoke else 24
    steps_p = 120 if smoke else 280

    p_part_cfg = Arm3DV4Config(task="pick_place", obs_protocol="partial_state", shift_name="nominal")
    p_full_cfg = Arm3DV4Config(task="pick_place", obs_protocol="full_state", shift_name="nominal")
    tr_pp = generate_arm3d_v4_dataset(seed * 1000 + 401, n_tr_p, p_part_cfg)
    ev_pp = generate_arm3d_v4_dataset(seed * 1000 + 402, n_ev_p, p_part_cfg)
    tr_pf = generate_arm3d_v4_dataset(seed * 1000 + 401, n_tr_p, p_full_cfg)
    ev_pf = generate_arm3d_v4_dataset(seed * 1000 + 402, n_ev_p, p_full_cfg)
    integ_pp = audit_v4_dataset_integrity(tr_pp, ev_pp, require_unique_paths=True)
    integ_pf = audit_v4_dataset_integrity(tr_pf, ev_pf, require_unique_paths=True)

    env_pp = Arm3DV4Env(p_part_cfg)
    env_pf = Arm3DV4Env(p_full_cfg)

    # Compute exact v3-style 29.4x inverse-variance arm/grip weights from training action variance
    all_a = np.concatenate([e.nav_actions for e in tr_pp], axis=0)
    a_var = np.maximum(all_a.var(axis=0), 0.006)
    raw_v3_w = np.clip(1.50 / a_var, 0.5, 60.0)
    v3_invvar_weights = (raw_v3_w / float(raw_v3_w.mean())).tolist()  # preserves exact ~29:1 arm-to-grip ratio!
    balanced_weights = [1.0, 1.0, 1.0, 1.0, 1.6]  # fixes gripper starvation cleanly!

    def _pp_cfg(obs_dim: int, n_rings: int) -> MQRJEPAGrowConfig:
        return MQRJEPAGrowConfig(
            obs_mode="state",
            obs_dim=obs_dim,
            action_dim=5,
            enc_dim=48,
            latent_dim=24,
            hidden_dim=96,
            mem_dim=20,
            ring_dim=20,
            dyn_dim=8,
            initial_rings=n_rings,
            init_extra_rings_nonzero=(n_rings > 1),
            use_ring=True,
            use_sadl=True,
            w_goal_act=1.8,
            w_local_act=0.5,
            w_gate_reg=0.005,
        )

    pp_specs = (
        ("v3_legacy_partial_invvar", tr_pp, ev_pp, env_pp, p_part_cfg.obs_dim, 1, False, v3_invvar_weights, 0.0),
        ("v4_fix_balanced_grip_only", tr_pp, ev_pp, env_pp, p_part_cfg.obs_dim, 1, False, balanced_weights, 3.5),
        ("v4_fix_stage_memory_only", tr_pp, ev_pp, env_pp, p_part_cfg.obs_dim, 2, True, v3_invvar_weights, 0.0),
        ("v4_partial_balanced_plus_memory", tr_pp, ev_pp, env_pp, p_part_cfg.obs_dim, 2, True, balanced_weights, 3.5),
        ("v4_fix_full_state_contacts_only", tr_pf, ev_pf, env_pf, p_full_cfg.obs_dim, 1, False, balanced_weights, 3.5),
        ("v4_full_pickplace_fix", tr_pf, ev_pf, env_pf, p_full_cfg.obs_dim, 2, True, balanced_weights, 3.5),
    )

    pickplace_arms: Dict[str, Any] = {}
    for arm_name, tr_d, ev_d, env_d, o_dim, n_r, allow_m, a_w, g_boost in pp_specs:
        m = train_grow_world_model(
            tr_d,
            _pp_cfg(o_dim, n_r),
            seed=seed,
            steps=steps_p,
            batch_size=32,
            lr=2e-3,
            allow_ring_on_markov=allow_m,
            action_weights=a_w,
            gripper_transition_boost=g_boost,
            device="cpu",
        )
        res = _eval_v4_rollouts(env_d, ev_d, _make_grow_policy_factory(m, mode="direct"), seed=seed, mode_tag="pick_place")
        res["param_count"] = int(sum(p.numel() for p in m.parameters()))
        res["health"] = _safe_grow_health(m, ev_d, seed=seed)
        pickplace_arms[arm_name] = res

    pickplace_arms["expert_reference"] = _eval_v4_rollouts(
        env_pf, ev_pf, lambda ep, _s: (lambda obs, step, pa: env_pf.expert_action()), seed=seed, mode_tag="pick_place"
    )

    return seed, {
        "seed": int(seed),
        "elapsed_s": float(time.perf_counter() - t0),
        "integrity_reach_partial": integ_rp,
        "integrity_reach_full": integ_rf,
        "integrity_pickplace_partial": integ_pp,
        "integrity_pickplace_full": integ_pf,
        "v3_invvar_weights_measured": v3_invvar_weights,
        "arm_to_grip_weight_ratio_v3": float(v3_invvar_weights[0] / max(v3_invvar_weights[-1], 1e-8)),
        "reach_state_arms": reach_state_arms,
        "pickplace_arms": pickplace_arms,
    }


def _aggregate_study4(
    per_seed_rgb: Dict[str, Any],
    per_seed_state: Dict[str, Any],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    # Part 4A RGB summaries
    r_metrics = ("success_rate", "raw_reached_rate", "collision_rate", "hit_barrier_rate", "hit_table_rate", "mean_final_dist", "mean_steps")
    rgb_summaries = {
        arm: {
            m: _mean_std(list(_extract_metric_by_seed(per_seed_rgb, ("arms", arm, m), seeds).values()))
            for m in r_metrics
        }
        for arm in STUDY4A_RGB_ARMS
    }
    rgb_comps: Dict[str, Dict[str, Any]] = {}
    leg_c = _extract_metric_by_seed(per_seed_rgb, ("arms", "v3_legacy_2x8_membot", "collision_rate"), seeds)
    leg_s = _extract_metric_by_seed(per_seed_rgb, ("arms", "v3_legacy_2x8_membot", "success_rate"), seeds)
    for cand in STUDY4A_RGB_ARMS[1:]:
        cc = _extract_metric_by_seed(per_seed_rgb, ("arms", cand, "collision_rate"), seeds)
        cs = _extract_metric_by_seed(per_seed_rgb, ("arms", cand, "success_rate"), seeds)
        # Positive collision_reduction = legacy_coll - cand_coll
        rgb_comps[f"{cand}_collision_reduction_vs_v3"] = _paired_comparison(leg_c, cc, seeds)
        rgb_comps[f"{cand}_success_gain_vs_v3"] = _paired_comparison(cs, leg_s, seeds)
    _add_holm_to_comparisons(rgb_comps)

    # Part 4A State summaries
    st_summaries = {
        arm: {
            m: _mean_std(list(_extract_metric_by_seed(per_seed_state, ("reach_state_arms", arm, m), seeds).values()))
            for m in r_metrics
        }
        for arm in STUDY4A_STATE_ARMS
    }
    st_comps = {
        "full_direct_success_vs_partial": _paired_comparison(
            _extract_metric_by_seed(per_seed_state, ("reach_state_arms", "state_full_with_barrier_direct", "success_rate"), seeds),
            _extract_metric_by_seed(per_seed_state, ("reach_state_arms", "state_partial_no_barrier", "success_rate"), seeds),
            seeds,
        ),
        "full_direct_collision_reduction_vs_partial": _paired_comparison(
            _extract_metric_by_seed(per_seed_state, ("reach_state_arms", "state_partial_no_barrier", "collision_rate"), seeds),
            _extract_metric_by_seed(per_seed_state, ("reach_state_arms", "state_full_with_barrier_direct", "collision_rate"), seeds),
            seeds,
        ),
        "full_guarded_success_vs_partial": _paired_comparison(
            _extract_metric_by_seed(per_seed_state, ("reach_state_arms", "state_full_with_barrier_guarded", "success_rate"), seeds),
            _extract_metric_by_seed(per_seed_state, ("reach_state_arms", "state_partial_no_barrier", "success_rate"), seeds),
            seeds,
        ),
    }
    _add_holm_to_comparisons(st_comps)

    # Part 4B PickPlace 7-stage funnel summaries
    pp_metrics = (
        "success_rate",
        "collision_rate",
        "mean_final_dist",
        "stage_approach",
        "stage_align",
        "stage_bilateral_grasp",
        "stage_hold_steps",
        "hold_3steps_rate",
        "stage_lift",
        "stage_transport",
        "lower_near_goal_rate",
        "stage_place",
        "dropped_during_transport_rate",
        "mean_max_stage",
        "mean_max_cube_z",
    )
    pp_summaries = {
        arm: {
            m: _mean_std(list(_extract_metric_by_seed(per_seed_state, ("pickplace_arms", arm, m), seeds).values()))
            for m in pp_metrics
        }
        for arm in STUDY4B_PICKPLACE_ARMS
    }
    pp_comps: Dict[str, Dict[str, Any]] = {}
    base_place = _extract_metric_by_seed(per_seed_state, ("pickplace_arms", "v3_legacy_partial_invvar", "stage_place"), seeds)
    base_lift = _extract_metric_by_seed(per_seed_state, ("pickplace_arms", "v3_legacy_partial_invvar", "stage_lift"), seeds)
    for arm in STUDY4B_PICKPLACE_ARMS[1:-1]:
        ap = _extract_metric_by_seed(per_seed_state, ("pickplace_arms", arm, "stage_place"), seeds)
        al = _extract_metric_by_seed(per_seed_state, ("pickplace_arms", arm, "stage_lift"), seeds)
        pp_comps[f"{arm}_place_vs_v3"] = _paired_comparison(ap, base_place, seeds)
        pp_comps[f"{arm}_lift_vs_v3"] = _paired_comparison(al, base_lift, seeds)
    _add_holm_to_comparisons(pp_comps)

    return {
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "part4a_arm3d_reach_rgb": {
            "arm_summaries": rgb_summaries,
            "paired_stats": rgb_comps,
            "per_seed": per_seed_rgb,
        },
        "part4a_arm3d_reach_state": {
            "arm_summaries": st_summaries,
            "paired_stats": st_comps,
        },
        "part4b_arm3d_pickplace_7stage": {
            "arm_summaries": pp_summaries,
            "paired_stats": pp_comps,
        },
        "per_seed_state": per_seed_state,
    }


# ---------------------------------------------------------------------------
# Isolated Single-GPU Subprocess Dispatcher (Zero Cross-GPU OOM / Warnings!)
# ---------------------------------------------------------------------------


def _run_isolated_gpu_jobs(
    jobs: Sequence[Tuple[str, int, str, Path]],
    *,
    gpus: Sequence[str],
    workers_per_gpu: int,
    smoke: bool,
    code_dir: Optional[str],
) -> None:
    """Execute visual GPU jobs in isolated single-GPU child processes via ``CUDA_VISIBLE_DEVICES``."""
    pending = [j for j in jobs if not j[3].is_file()]
    if not pending:
        return

    gpu_slots = [str(g) for g in gpus for _ in range(max(1, int(workers_per_gpu)))]
    if not gpu_slots:
        gpu_slots = ["cpu"]

    slot_queue: List[str] = list(gpu_slots)
    import queue as _q

    q: _q.Queue[str] = _q.Queue()
    for s in slot_queue:
        q.put(s)

    script_path = str(Path(__file__).resolve())

    def _exec_one(job: Tuple[str, int, str, Path]) -> str:
        task_kind, seed, extra_arg, out_ckpt = job
        gpu_id = q.get()
        try:
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MUJOCO_GL"] = "egl"
            env["LP_NUM_THREADS"] = "8"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            if os.path.exists("/usr/lib/x86_64-linux-gnu/libstdc++.so.6"):
                prev_lp = env.get("LD_PRELOAD", "")
                if "libstdc++.so.6" not in prev_lp:
                    env["LD_PRELOAD"] = (
                        f"/usr/lib/x86_64-linux-gnu/libstdc++.so.6:{prev_lp}" if prev_lp else "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
                    )
            if gpu_id == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
                dev_arg = "cpu"
            else:
                env["CUDA_VISIBLE_DEVICES"] = gpu_id.replace("cuda:", "").strip()
                dev_arg = "cuda:0"

            cmd = [
                sys.executable,
                script_path,
                "--worker-task",
                task_kind,
                "--worker-seed",
                str(seed),
                "--worker-extra",
                str(extra_arg),
                "--worker-device",
                dev_arg,
                "--worker-out",
                str(out_ckpt),
            ]
            if smoke:
                cmd.append("--smoke")
            if code_dir:
                cmd.extend(["--code-dir", code_dir])

            t0 = time.perf_counter()
            proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"GPU worker failed ({task_kind} seed={seed} gpu={gpu_id} rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
                )
            return f"[gpu:{gpu_id}] {task_kind} seed={seed} ({extra_arg}) done in {time.perf_counter() - t0:.1f}s"
        finally:
            q.put(gpu_id)

    with ThreadPoolExecutor(max_workers=len(gpu_slots)) as pool:
        futs = [pool.submit(_exec_one, j) for j in pending]
        for fut in as_completed(futs):
            print(fut.result(), flush=True)


# ---------------------------------------------------------------------------
# Main Orchestrator & Worker Entrypoint
# ---------------------------------------------------------------------------


def _run_worker_cli(args: argparse.Namespace) -> None:
    out_path = Path(args.worker_out)
    kind = str(args.worker_task)
    seed = int(args.worker_seed)
    extra = str(args.worker_extra)
    dev_str = str(args.worker_device)
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        dev_str = "cpu"

    if kind == "study2_rgb":
        payload = _run_study2_protocol_seed(seed, "rgb_proprio", args.smoke, dev_str, code_dir=args.code_dir)
    elif kind == "study3_rgb":
        payload = _run_study3_seed(seed, args.smoke, dev_str, code_dir=args.code_dir)
    elif kind == "study4_reach_rgb":
        payload = _run_study4_reach_rgb_seed(seed, args.smoke, dev_str, code_dir=args.code_dir)
    else:
        raise ValueError(f"Unknown --worker-task: {kind}")

    _atomic_write_json(out_path, payload)


def _study2_state_cpu_worker(args: Tuple[int, str, bool, Optional[str]]) -> Tuple[int, str, Dict[str, Any]]:
    seed, proto, smoke, code_dir = args
    torch.set_num_threads(1)
    return seed, proto, _run_study2_protocol_seed(seed, proto, smoke, "cpu", code_dir=code_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: Contact & Visual RGB Diagnostic Studies (12 seeds).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Explicit seed list (default: 12 seeds 9701..9723).")
    parser.add_argument("--smoke", action="store_true", help="Fast 2-seed end-to-end validation.")
    parser.add_argument("--studies", type=int, nargs="+", default=[1, 2, 3, 4], help="Studies to execute (subset of 1 2 3 4).")
    parser.add_argument("--out", type=str, default="analysis/results/mqr_jepa_v4/exp4_contact_and_rgb.json")
    parser.add_argument("--ckpt-dir", type=str, default=None)
    parser.add_argument("--cpu-workers", type=int, default=8)
    parser.add_argument("--gpus", type=str, default="0,2", help="Comma-separated physical GPU IDs (or 'cpu').")
    parser.add_argument("--gpu-workers-per-gpu", type=int, default=2)
    parser.add_argument("--code-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true", help="Re-run even if per-seed checkpoint exists.")
    # Internal single-GPU subprocess worker arguments
    parser.add_argument("--worker-task", type=str, default=None)
    parser.add_argument("--worker-seed", type=int, default=0)
    parser.add_argument("--worker-extra", type=str, default="")
    parser.add_argument("--worker-device", type=str, default="cuda:0")
    parser.add_argument("--worker-out", type=str, default="")
    args = parser.parse_args()

    if args.worker_task:
        _run_worker_cli(args)
        return

    if args.code_dir:
        bind_jepa_code_dir(args.code_dir)

    t_global = time.perf_counter()
    seeds = list(args.seeds) if args.seeds else list(EXP4_SMOKE_SEEDS if args.smoke else EXP4_DEFAULT_SEEDS)
    studies = sorted(set(int(x) for x in args.studies))
    out_path = Path(args.out)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else out_path.parent / ("_exp4_smoke_ckpt" if args.smoke else "_exp4_ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gpus = [g.strip() for g in str(args.gpus).split(",") if g.strip()]

    print(
        f"[Exp4] Starting studies={studies} seeds={len(seeds)} ({seeds[0]}..{seeds[-1]}) "
        f"smoke={args.smoke} cpu_workers={args.cpu_workers} gpus={gpus} ckpt={ckpt_dir}",
        flush=True,
    )

    result_bundle: Dict[str, Any] = {
        "experiment": "mqr_jepa_exp4_contact_and_rgb",
        "smoke": bool(args.smoke),
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "studies_executed": studies,
        "code_dir": args.code_dir,
    }

    # Preserve existing completed studies if resuming a subset
    if out_path.is_file() and not args.force:
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            for k in (
                "study1_nominal_equivalence_forgetting",
                "study2_pushcube_obs_protocols_5phase",
                "study3_shortcut_free_rgb_memory_ablation",
                "study4_arm3d_reach_and_pickplace_funnel",
            ):
                if k in prev:
                    result_bundle[k] = prev[k]
        except Exception:
            pass

    # --- STUDY 1: Nominal Equivalence & Continual Forgetting Isolation (CPU parallel) ---
    if 1 in studies:
        t1 = time.perf_counter()
        print("[Exp4] === Study 1: P0 Nominal Equivalence & Continual Forgetting Isolation ===", flush=True)
        s1_per_seed: Dict[str, Any] = {}
        todo1: List[int] = []
        for s in seeds:
            p = ckpt_dir / f"study1_seed_{s}.json"
            if p.is_file() and not args.force:
                s1_per_seed[str(s)] = json.loads(p.read_text(encoding="utf-8"))
            else:
                todo1.append(s)
        if todo1:
            n_w = min(max(1, int(args.cpu_workers)), len(todo1))
            with ProcessPoolExecutor(max_workers=n_w) as pool:
                futs = {pool.submit(_run_study1_seed, (s, args.smoke, args.code_dir)): s for s in todo1}
                for fut in as_completed(futs):
                    sd, payload = fut.result()
                    _atomic_write_json(ckpt_dir / f"study1_seed_{sd}.json", payload)
                    s1_per_seed[str(sd)] = payload
                    v4_d = payload["arms"]["v4_clean_nominal_equiv"]["nominal_action_max_diff"]
                    leg_f = payload["arms"]["legacy_zero_continual_v2v3"]["raw_r_old_drop"]
                    v4_f = payload["arms"]["v4_clean_nominal_equiv"]["raw_r_old_drop"]
                    print(
                        f"  [Study 1] seed={sd} done ({payload['elapsed_s']:.1f}s): "
                        f"legacy_drop={leg_f:+.3f} vs v4_clean_drop={v4_f:+.3f} max_diff={v4_d:.1e}",
                        flush=True,
                    )
        result_bundle["study1_nominal_equivalence_forgetting"] = _aggregate_study1(s1_per_seed, seeds)
        result_bundle["study1_nominal_equivalence_forgetting"]["wall_s"] = float(time.perf_counter() - t1)
        _atomic_write_json(out_path, result_bundle)

    # --- STUDY 2: Full-State vs Partial-State vs RGB+Proprio PushCube (5-Phase Contact) ---
    if 2 in studies:
        t2 = time.perf_counter()
        print("[Exp4] === Study 2: P1 Full-State vs Partial-State vs RGB+Proprio PushCube (5-Phase) ===", flush=True)
        from mqr.jepa.contact_benchmark_v4 import verify_pushcube_yaw_aliasing_protocol

        yaw_audit = verify_pushcube_yaw_aliasing_protocol()
        s2_per_seed: Dict[str, Any] = {str(s): {} for s in seeds}

        # 2a) CPU full_state & partial_state jobs
        todo_s2_cpu: List[Tuple[int, str]] = []
        for s in seeds:
            for proto in ("full_state", "partial_state"):
                p = ckpt_dir / f"study2_{proto}_seed_{s}.json"
                if p.is_file() and not args.force:
                    s2_per_seed[str(s)][proto] = json.loads(p.read_text(encoding="utf-8"))
                else:
                    todo_s2_cpu.append((s, proto))

        if todo_s2_cpu:
            n_w = min(max(1, int(args.cpu_workers)), len(todo_s2_cpu))
            with ProcessPoolExecutor(max_workers=n_w) as pool:
                futs = {
                    pool.submit(_study2_state_cpu_worker, (s, proto, args.smoke, args.code_dir)): (s, proto)
                    for s, proto in todo_s2_cpu
                }
                for fut in as_completed(futs):
                    sd, proto, payload = fut.result()
                    _atomic_write_json(ckpt_dir / f"study2_{proto}_seed_{sd}.json", payload)
                    s2_per_seed[str(sd)][proto] = payload
                    ms = payload["models"]["mqr_jepa_grow"]["nominal"]["success_rate"]
                    print(f"  [Study 2 CPU] {proto} seed={sd} done ({payload['elapsed_s']:.1f}s): mqr_nom={ms:.3f}", flush=True)

        # 2b) Isolated GPU rgb_proprio jobs
        s2_gpu_jobs: List[Tuple[str, int, str, Path]] = []
        for s in seeds:
            p = ckpt_dir / f"study2_rgb_proprio_seed_{s}.json"
            if args.force and p.is_file():
                p.unlink()
            s2_gpu_jobs.append(("study2_rgb", s, "rgb_proprio", p))
        _run_isolated_gpu_jobs(
            s2_gpu_jobs, gpus=gpus, workers_per_gpu=args.gpu_workers_per_gpu, smoke=args.smoke, code_dir=args.code_dir
        )
        for s in seeds:
            s2_per_seed[str(s)]["rgb_proprio"] = json.loads((ckpt_dir / f"study2_rgb_proprio_seed_{s}.json").read_text(encoding="utf-8"))

        result_bundle["study2_pushcube_obs_protocols_5phase"] = _aggregate_study2(s2_per_seed, seeds, yaw_audit)
        result_bundle["study2_pushcube_obs_protocols_5phase"]["wall_s"] = float(time.perf_counter() - t2)
        _atomic_write_json(out_path, result_bundle)

    # --- STUDY 3: Shortcut-Free Visual RGB PushCube Memory Ablation (Isolated GPU) ---
    if 3 in studies:
        t3 = time.perf_counter()
        print("[Exp4] === Study 3: P2 Shortcut-Free Visual RGB PushCube Memory Ablation ===", flush=True)
        s3_jobs: List[Tuple[str, int, str, Path]] = []
        for s in seeds:
            p = ckpt_dir / f"study3_rgb_seed_{s}.json"
            if args.force and p.is_file():
                p.unlink()
            s3_jobs.append(("study3_rgb", s, "memory_v4_10arms", p))
        _run_isolated_gpu_jobs(
            s3_jobs, gpus=gpus, workers_per_gpu=args.gpu_workers_per_gpu, smoke=args.smoke, code_dir=args.code_dir
        )
        s3_per_seed: Dict[str, Any] = {
            str(s): json.loads((ckpt_dir / f"study3_rgb_seed_{s}.json").read_text(encoding="utf-8"))
            for s in seeds
        }
        result_bundle["study3_shortcut_free_rgb_memory_ablation"] = _aggregate_study3(s3_per_seed, seeds)
        result_bundle["study3_shortcut_free_rgb_memory_ablation"]["wall_s"] = float(time.perf_counter() - t3)
        _atomic_write_json(out_path, result_bundle)

    # --- STUDY 4: Arm3D-Reach Collision Fix & Arm3D-PickPlace 7-Stage Funnel ---
    if 4 in studies:
        t4 = time.perf_counter()
        print("[Exp4] === Study 4: P3 Arm3D-Reach Collision Fix & Arm3D-PickPlace 7-Stage Funnel ===", flush=True)
        # 4a-CPU + 4b-CPU (State Reach + PickPlace 7-Stage Funnel)
        s4_state_per_seed: Dict[str, Any] = {}
        todo4_cpu: List[int] = []
        for s in seeds:
            p = ckpt_dir / f"study4_state_seed_{s}.json"
            if p.is_file() and not args.force:
                s4_state_per_seed[str(s)] = json.loads(p.read_text(encoding="utf-8"))
            else:
                todo4_cpu.append(s)

        if todo4_cpu:
            n_w = min(max(1, int(args.cpu_workers)), len(todo4_cpu))
            with ProcessPoolExecutor(max_workers=n_w) as pool:
                futs = {pool.submit(_run_study4_state_seed, (s, args.smoke, args.code_dir)): s for s in todo4_cpu}
                for fut in as_completed(futs):
                    sd, payload = fut.result()
                    _atomic_write_json(ckpt_dir / f"study4_state_seed_{sd}.json", payload)
                    s4_state_per_seed[str(sd)] = payload
                    v3_pl = payload["pickplace_arms"]["v3_legacy_partial_invvar"]["stage_place"]
                    v4_pl = payload["pickplace_arms"]["v4_full_pickplace_fix"]["stage_place"]
                    print(
                        f"  [Study 4 State] seed={sd} done ({payload['elapsed_s']:.1f}s): "
                        f"PickPlace v3_place={v3_pl:.3f} -> v4_full_place={v4_pl:.3f}",
                        flush=True,
                    )

        # 4a-GPU (Visual RGB Arm3D-Reach Collision Fix)
        s4_gpu_jobs: List[Tuple[str, int, str, Path]] = []
        for s in seeds:
            p = ckpt_dir / f"study4_reach_rgb_seed_{s}.json"
            if args.force and p.is_file():
                p.unlink()
            s4_gpu_jobs.append(("study4_reach_rgb", s, "reach_rgb_5arms", p))
        _run_isolated_gpu_jobs(
            s4_gpu_jobs, gpus=gpus, workers_per_gpu=args.gpu_workers_per_gpu, smoke=args.smoke, code_dir=args.code_dir
        )
        s4_rgb_per_seed: Dict[str, Any] = {
            str(s): json.loads((ckpt_dir / f"study4_reach_rgb_seed_{s}.json").read_text(encoding="utf-8"))
            for s in seeds
        }

        result_bundle["study4_arm3d_reach_and_pickplace_funnel"] = _aggregate_study4(
            s4_rgb_per_seed, s4_state_per_seed, seeds
        )
        result_bundle["study4_arm3d_reach_and_pickplace_funnel"]["wall_s"] = float(time.perf_counter() - t4)
        _atomic_write_json(out_path, result_bundle)

    result_bundle["total_wall_s"] = float(time.perf_counter() - t_global)
    _atomic_write_json(out_path, result_bundle)
    print(f"[Exp4] COMPLETE -> {out_path} (total_wall_s={result_bundle['total_wall_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
