"""Phase 4 Official-Aligned Head-to-Head SOTA Showdown (16 Independent Seeds).

Compares ``MQR-JEPA-Grow`` head-to-head against official-aligned ``Usedcode/JEPA/``
baselines across 4 complementary embodied robotics pillars aligned to the Phase 4
mission (anti-collapse via Official SADL + orthogonal rings, zero-expert sim-to-real
dynamics transfer on strictly held-out unseen shifts, unbounded autonomous multi-ring
scaling with zero pre-built banks / zero task IDs, and real 64x64x3 MuJoCo 3.3.7 EGL
RGB+Proprio shortcut-free working memory):

  - **Pillar O1 (Official Anti-Collapse & Shortcut-Free Working Memory, State)**:
    ``PushCube-v4`` (``full_state`` AND ``partial_state`` physical aliasing,
    ``mode="memory_v4"``, ``delay=16`` + zero-shot ``delay=32`` extrapolation).
    Verifies anti-shortcut gates (``First-Event-Latch <= 0.55``,
    ``State Top-2 Novelty <= 0.55``, ``Peak/EMA <= 0.55``, ``Oracle == 1.0``)
    on the exact split and compares:
      1. ``mqr_jepa_grow_sadl`` (``MQRJEPAGrowWorldModel``, ``use_sadl=True``)
      2. ``mqr_jepa_grow_no_sadl`` (direct Official SADL collapse ablation)
      3. ``official_intact_sadl_direct`` (``OfficialINTACTModel``, Direct)
      4. ``official_intact_sadl_guarded`` (``OfficialINTACTModel``, Guarded-A)
      5. ``official_intact_noreg_direct`` (``OfficialINTACTModel``, No-Reg collapse control)
      6. ``official_lewm_sigreg_cem`` (``OfficialLeWMModel``, ``MSE + 0.09*SIGReg``, Pure-CEM)
      7. ``official_vjepa2_ac_cem`` (``OfficialVJEPA2ACModel``, frozen pretrained enc, L1 CEM)
      8. ``official_memjepa_rssm_cem`` (``OfficialMemJEPARSSMModel``, balanced KL + suffix erasure + CEM)
      9. ``matched_non_orthogonal_sadl`` (``UnifiedParityWorldModel``, isolates ``SO(d)``)
     10. ``matched_gru_sadl`` & ``matched_lstm_sadl`` (param-matched ``>= MQR`` controls)

  - **Pillar O2 (Official Zero-Expert ``K_expert=0`` Dynamics Transfer on Held-Out Unseen Shifts)**:
    ``PushCube-v4`` AND ``Arm3D-Push-v4`` across ALL 4 strictly held-out unseen physical
    shifts (``diagonal_aniso_drag``, ``viscous_plus_bias``, ``asymmetric_stiction_mass``,
    ``mixed_yaw_friction``) under ONE frozen checkpoint + ONE NaN-scrubbed unlabeled batch
    (``K_unlab=4``, equal wall-clock cap ``<= 500 ms``, ``max_backbone_diff == 0.0``):
      - ``frozen_direct``, ``frozen_guarded``, ``official_predictor_ttt_guarded``,
        ``jepa_ttt_sec14_action_mlp``, ``plain_ols_sysid``, ``mqr_gauge_only``,
        ``mqr_full_calibration``, plus end-to-end ``official_intact_sadl_zs_direct``,
        ``official_intact_sadl_zs_guarded``, and ``official_intact_predictor_ttt_guarded``.

  - **Pillar O3 (Official Unbounded Online Continual Stream & Autonomous Ring Growth)**:
    ``ContinualStreamV4`` (``A -> B -> C -> D -> N(noise) -> A_revisit -> D_revisit -> E``
    + live mid-episode physics switching; ZERO pre-built banks, ZERO task IDs, ZERO boundaries):
      - ``mqr_jepa_grow_autonomous`` (``AutonomousMQRJEPAController``: online OGD + admission + grow_ring)
      - ``official_predictor_ttt_multislot`` (``EqualBudgetMultiSlotRouter`` + ``OnlinePredictorTTTSlotBackend``)
      - ``online_lora_multislot``, ``plain_ols_multislot``
      - ``fixed_1ring_monolithic``, ``fixed_multiring_monolithic``, ``matched_gru_monolithic``,
        ``matched_lstm_monolithic``.
    Persists raw signed untruncated ``R_old_drop``, exact ``nominal_action_max_diff``,
    ``noise_false_growth_rate``, ``total_runtime_bytes``, ``gain_per_added_capacity``,
    ``forward_transfer_E``, ``backward_transfer_AD``, and ``mid_episode_switch_success``.

  - **Pillar O4 (Official Real 64x64x3 MuJoCo EGL RGB+Proprio Shortcut-Free Showdown)**:
    ``PushCube-v4`` (``obs_protocol="rgb_proprio"``, ``mode="memory_v4"``, ``delay=16`` +
    zero-shot ``delay=32`` extrapolation) with identical 4x4 SpatialSoftmax CNN backbone
    shared across all neural arms, executed in isolated single-GPU ``CUDA_VISIBLE_DEVICES``
    subprocesses (logical ``cuda:0``, 0 cross-GPU OOM, 0 CUDA Graph warnings, ``< 2 GB``/GPU).

Statistical Rigor:
  - Canonical Phase 4 disjoint splits (zero overlap with v1/v2/v3 ``9101..9315``):
      ``dev``: 6 seeds ``[9401..9411]``
      ``holdout``: 8 seeds ``[9501..9515]``
      ``fresh``: 16 seeds ``[9901..9931]`` (strictly ONE-SHOT behind ``--allow-oneshot-fresh``)
  - Exact ``2^N`` (``65,536`` at ``N=16``) paired sign-flip permutation test + step-down
    Holm-Bonferroni + 10,000-resample 95% bootstrap CI + full ``per_seed`` persistence.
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
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Ensure repository root is importable before binding mqr.jepa
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mqr_jepa_v4_eval import (
    HELD_OUT_UNSEEN_SHIFT_TYPES,
    SPLIT_SEEDS,
    assert_no_retired_seeds,
    bind_jepa_code_dir,
    exact_seed_clustered_stats,
    holm_bonferroni_adjust,
)

# Dedicated 16-seed Wave-2 baseline showdown pool (strictly disjoint from exp1 7101..7231,
# exp3 7301..7331, v1-v3 8101..9315, dev/holdout 9401..9515, retired 9601..9631,
# exp2/exp4 9701..9731, and sealed fresh 9901..9931!)
WAVE2_SHOWDOWN_SEEDS: Tuple[int, ...] = tuple(7401 + 2 * i for i in range(16))  # 7401..7431


# ---------------------------------------------------------------------------
# Experiment Budgets & Atomic IO Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShowdownBudget:
    """Explicit fair compute & sample budgets for normal (16-seed) vs smoke runs."""

    smoke: bool = False
    # Pillar O1 (State memory_v4: full_state & partial_state)
    o1_n_train: int = 96
    o1_n_eval: int = 20
    o1_n_eval_extrap: int = 16
    o1_steps: int = 220
    o1_official_steps: int = 260
    o1_batch_size: int = 24
    o1_cem_samples: int = 64
    o1_cem_steps: int = 3
    o1_cem_topk: int = 12
    o1_guarded_samples: int = 48
    o1_guarded_steps: int = 2
    o1_guarded_topk: int = 10
    # Pillar O2 (Zero-expert transfer on 4 held-out unseen shifts x 2 domains)
    o2_n_train_pc: int = 96
    o2_n_train_arm: int = 96
    o2_n_init: int = 8
    o2_n_eval: int = 16
    o2_steps_pc: int = 300
    o2_steps_arm: int = 280
    o2_official_steps: int = 320
    o2_k_unlab: int = 4
    o2_wall_clock_ms: float = 480.0
    o2_ttt_steps: int = 32
    o2_cem_samples: int = 64
    o2_cem_iters: int = 3
    # Pillar O3 (Unbounded continual stream + mid-episode switching)
    o3_n_train_nom: int = 96
    o3_steps_nom: int = 260
    o3_episodes_per_phase: int = 10
    o3_switch_per_pair: int = 3
    # Pillar O4 (64x64x3 RGB+Proprio shortcut-free memory)
    o4_n_train: int = 80
    o4_n_eval: int = 20
    o4_n_eval_extrap: int = 16
    o4_steps: int = 180
    o4_official_steps: int = 200
    o4_batch_size: int = 16
    o4_cem_samples: int = 48
    o4_cem_steps: int = 3
    o4_cem_topk: int = 10
    o4_guarded_samples: int = 48
    o4_guarded_steps: int = 2
    o4_guarded_topk: int = 10

    @classmethod
    def for_mode(cls, *, smoke: bool) -> "ShowdownBudget":
        if not smoke:
            return cls(smoke=False)
        return cls(
            smoke=True,
            o1_n_train=20,
            o1_n_eval=6,
            o1_n_eval_extrap=4,
            o1_steps=20,
            o1_official_steps=20,
            o1_batch_size=10,
            o1_cem_samples=24,
            o1_cem_steps=2,
            o1_cem_topk=6,
            o1_guarded_samples=24,
            o1_guarded_steps=2,
            o1_guarded_topk=6,
            o2_n_train_pc=20,
            o2_n_train_arm=20,
            o2_n_init=4,
            o2_n_eval=4,
            o2_steps_pc=20,
            o2_steps_arm=20,
            o2_official_steps=20,
            o2_k_unlab=2,
            o2_wall_clock_ms=480.0,
            o2_ttt_steps=8,
            o2_cem_samples=24,
            o2_cem_iters=2,
            o3_n_train_nom=20,
            o3_steps_nom=20,
            o3_episodes_per_phase=4,
            o3_switch_per_pair=1,
            o4_n_train=16,
            o4_n_eval=4,
            o4_n_eval_extrap=4,
            o4_steps=12,
            o4_official_steps=12,
            o4_batch_size=8,
            o4_cem_samples=20,
            o4_cem_steps=2,
            o4_cem_topk=6,
            o4_guarded_samples=20,
            o4_guarded_steps=2,
            o4_guarded_topk=6,
        )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_json_if_valid(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _summarize_scalar_per_seed(per_seed: Mapping[str, float]) -> Dict[str, Any]:
    keys = sorted(per_seed.keys(), key=lambda k: int(k))
    vals = np.asarray([float(per_seed[k]) for k in keys], dtype=np.float64)
    return {
        "mean": float(vals.mean()) if vals.size else 0.0,
        "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "p50": float(np.percentile(vals, 50)) if vals.size else 0.0,
        "p95": float(np.percentile(vals, 95)) if vals.size else 0.0,
        "min": float(vals.min()) if vals.size else 0.0,
        "max": float(vals.max()) if vals.size else 0.0,
        "n_seeds": int(vals.size),
        "per_seed": {k: float(per_seed[k]) for k in keys},
    }


def _paired_vs_baselines(
    arm_per_seed: Mapping[str, Mapping[str, float]],
    anchor_arm: str,
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """Compare ``anchor_arm`` minus every other arm with exact 2^N sign-flip + Holm."""
    if anchor_arm not in arm_per_seed:
        return {}
    skeys = [str(int(s)) for s in seeds]
    anchor_map = arm_per_seed[anchor_arm]
    comps: Dict[str, Dict[str, Any]] = {}
    p1_map: Dict[str, float] = {}
    p2_map: Dict[str, float] = {}
    for other, omap in arm_per_seed.items():
        if other == anchor_arm:
            continue
        if not all(k in omap and k in anchor_map for k in skeys):
            continue
        diffs = [float(anchor_map[k]) - float(omap[k]) for k in skeys]
        st = exact_seed_clustered_stats(diffs, n_boot=10000, boot_seed=0)
        st["anchor_arm"] = anchor_arm
        st["baseline_arm"] = other
        st["anchor_mean"] = float(np.mean([float(anchor_map[k]) for k in skeys]))
        st["baseline_mean"] = float(np.mean([float(omap[k]) for k in skeys]))
        comps[other] = st
        p1_map[other] = st["p_one_sided"]
        p2_map[other] = st["p_two_sided"]
    if comps:
        h1 = holm_bonferroni_adjust(p1_map)
        h2 = holm_bonferroni_adjust(p2_map)
        for other in comps:
            comps[other]["p_holm_one_sided"] = h1[other]
            comps[other]["p_holm_two_sided"] = h2[other]
    return comps


# ---------------------------------------------------------------------------
# Shared Official Model Helpers (MemJEPA RSSM, Fair Rollout, Health)
# ---------------------------------------------------------------------------


def _count_params_and_bytes(module: Any) -> Tuple[int, int]:
    import torch

    if not isinstance(module, torch.nn.Module):
        return 0, 0
    seen: set[int] = set()
    params = 0
    nbytes = 0
    for t in list(module.parameters()) + list(module.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        nbytes += int(t.numel() * t.element_size())
    seen.clear()
    for p in module.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        params += int(p.numel())
    return params, nbytes


def _effective_rank_np(mat: np.ndarray) -> float:
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 1:
        return 0.0
    x = mat.astype(np.float64) - mat.astype(np.float64).mean(axis=0, keepdims=True)
    try:
        s = np.linalg.svd(x, compute_uv=False)
    except Exception:
        return 0.0
    p = s * s
    tot = float(p.sum())
    if tot <= 1e-18:
        return 0.0
    p = p / tot
    p = p[p > 1e-15]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _train_official_memjepa_rssm(
    encoder: Any,
    projector: Any,
    train_episodes: Sequence[Any],
    *,
    modality: str,
    action_dim: int,
    proprio_dim: int,
    latent_dim: int,
    steps: int,
    batch_size: int,
    lr: float = 1e-3,
    seed: int = 0,
    device: str = "cpu",
) -> Tuple[Any, Dict[str, float]]:
    """Train ``OfficialMemJEPARSSMModel`` on cloned frozen pretrained (encoder, projector)."""
    import torch
    import mqr.jepa.official_baselines as ob
    from mqr.jepa.visual_zero import collate_visual_trajectories
    from mqr.jepa.zero_fusion import collate_full_trajectories

    t0 = time.perf_counter()
    dev = torch.device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    enc = copy.deepcopy(encoder).to(dev).eval()
    proj = copy.deepcopy(projector).to(dev).eval()
    for p in (*enc.parameters(), *proj.parameters()):
        p.requires_grad_(False)

    rssm = ob.OfficialMemJEPARSSMModel(
        latent_dim=int(latent_dim),
        action_dim=int(action_dim),
        deter_dim=32,
        stoch_dim=16,
        hidden_dim=64,
        kl_alpha=0.8,
        free_bits=1.0,
    ).to(dev)

    if modality == "rgb":
        data = collate_visual_trajectories(train_episodes, action_dim=int(action_dim), proprio_dim=int(proprio_dim))
        obs_all = data["rgb_seq"]
        prop_all = data["proprio_seq"]
        act_all = data["act_seq"]
    else:
        data = collate_full_trajectories(train_episodes, action_dim=int(action_dim), device=dev)
        obs_all = data["obs_seq"]
        prop_all = None
        act_all = data["act_seq"]

    # Pre-encode frozen clean latents in chunks (keeps GPU VRAM tiny!)
    n_eps = int(obs_all.size(0))
    t_len = int(obs_all.size(1))
    z_list: List[torch.Tensor] = []
    with torch.no_grad():
        for i0 in range(0, n_eps, 8):
            i1 = min(n_eps, i0 + 8)
            if modality == "rgb":
                rgb_chw = ob.normalize_rgb_tensor(obs_all[i0:i1], device=dev, dtype=torch.float32)
                bs, tl, ch, h_im, w_im = rgb_chw.shape
                p_b = prop_all[i0:i1].to(dev, dtype=torch.float32).reshape(bs * tl, -1)
                h_f = enc(rgb_chw.reshape(bs * tl, ch, h_im, w_im), p_b)
                z_f = proj(h_f).view(bs, tl, -1)
            else:
                o_b = obs_all[i0:i1].to(dev, dtype=torch.float32)
                bs, tl, od = o_b.shape
                h_f = enc(o_b.reshape(bs * tl, od))
                z_f = proj(h_f).view(bs, tl, -1)
            z_list.append(z_f.detach())
    z_all = torch.cat(z_list, dim=0)
    a_all = act_all.to(dev, dtype=torch.float32)

    opt = torch.optim.AdamW(rssm.parameters(), lr=float(lr), weight_decay=1e-4)
    n_steps = max(1, int(steps))
    mb = min(max(2, int(batch_size)), n_eps)
    rng = torch.Generator(device=dev).manual_seed(int(seed) + 31337)
    rssm.train()
    last_met: Dict[str, float] = {}
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, n_eps, (mb,), generator=rng, device=dev) if mb < n_eps else torch.arange(n_eps, device=dev)
        loss, last_met = rssm.compute_loss(z_all[idx], a_all[idx], k_vis=2, p_full=0.5, kl_weight=1.0, rng=rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rssm.parameters(), 2.0)
        opt.step()

    rssm.eval()
    bundle = {
        "encoder": enc,
        "projector": proj,
        "rssm": rssm,
        "modality": modality,
        "action_dim": int(action_dim),
        "device": dev,
    }
    p_cnt = sum(_count_params_and_bytes(m)[0] for m in (enc, proj, rssm))
    b_cnt = sum(_count_params_and_bytes(m)[1] for m in (enc, proj, rssm))
    last_met["elapsed_s"] = float(time.perf_counter() - t0)
    last_met["param_count"] = float(p_cnt)
    last_met["runtime_bytes"] = float(b_cnt)
    return bundle, last_met


def _make_memjepa_rssm_policy(
    bundle: Mapping[str, Any],
    ep: Any,
    *,
    horizon: int = 4,
    num_samples: int = 96,
    n_steps: int = 3,
    topk: int = 16,
    seed: int = 0,
) -> Callable[..., np.ndarray]:
    """Build closed-loop MuJoCo policy for OfficialMemJEPARSSMModel (state or rgb_proprio)."""
    import torch
    import mqr.jepa.official_baselines as ob
    from mqr.jepa.zero_fusion import _ep_field

    enc = bundle["encoder"]
    proj = bundle["projector"]
    rssm = bundle["rssm"]
    is_rgb = bundle["modality"] == "rgb"
    act_dim = int(bundle["action_dim"])
    dev = bundle["device"]

    def _enc_single(obs_np: np.ndarray, prop_np: Optional[np.ndarray] = None) -> torch.Tensor:
        if is_rgb:
            rgb_chw = ob.normalize_rgb_tensor(torch.as_tensor(np.asarray(obs_np)), device=dev, dtype=torch.float32)
            p_t = torch.as_tensor(prop_np, device=dev, dtype=torch.float32).unsqueeze(0) if prop_np is not None else None
            return proj(enc(rgb_chw, p_t))
        o_t = torch.as_tensor(np.asarray(obs_np), device=dev, dtype=torch.float32).unsqueeze(0)
        return proj(enc(o_t))

    with torch.no_grad():
        if is_rgb:
            z_goal = _enc_single(_ep_field(ep, "goal_rgb"), _ep_field(ep, "goal_proprio", default=None))
            pre_o = _ep_field(ep, "rgb_seq", None)
            pre_p = _ep_field(ep, "proprio_seq", None)
        else:
            z_goal = _enc_single(_ep_field(ep, "goal_obs"))
            pre_o = _ep_field(ep, "obs_seq", None)
            pre_p = None
        pre_a = _ep_field(ep, "hist_actions", None)
        h_cur, s_cur = rssm.init_belief(1, dev, torch.float32)
        if pre_o is not None and len(pre_o) > 1:
            for t in range(len(pre_o) - 1):
                pa_np = (
                    pre_a[min(t - 1, len(pre_a) - 1)]
                    if (pre_a is not None and t > 0 and len(pre_a) > 0)
                    else np.zeros(act_dim, dtype=np.float32)
                )
                pa_t = torch.as_tensor(pa_np, device=dev, dtype=torch.float32).unsqueeze(0)
                pr_t = pre_p[t] if (is_rgb and pre_p is not None) else None
                z_t = _enc_single(pre_o[t], pr_t)
                out = rssm.observe_step(h_cur, s_cur, pa_t, z_t, sample=False)
                h_cur, s_cur = out["h"], out["s"]

    state_box = {"h": h_cur, "s": s_cur}

    @torch.no_grad()
    def _pol(*args: Any) -> np.ndarray:
        if len(args) == 4:
            obs_np, prop_np, step_idx, prev_a_np = args
        else:
            obs_np, step_idx, prev_a_np = args
            prop_np = None
        pa_t = torch.as_tensor(prev_a_np, device=dev, dtype=torch.float32).unsqueeze(0)
        z_t = _enc_single(obs_np, prop_np if is_rgb else None)
        out = rssm.observe_step(state_box["h"], state_box["s"], pa_t, z_t, sample=False)
        state_box["h"], state_box["s"] = out["h"], out["s"]
        plan, _ = rssm.act_cem(
            state_box["h"],
            state_box["s"],
            z_goal,
            horizon=int(horizon),
            num_samples=int(num_samples),
            n_steps=int(n_steps),
            topk=int(topk),
            seed=int(seed) + int(step_idx) * 17,
        )
        return plan[0, 0].detach().cpu().numpy().astype(np.float32)

    return _pol


def _evaluate_policy_suite(
    env: Any,
    eval_episodes: Sequence[Any],
    policy_factory: Callable[[Any, int], Callable[..., np.ndarray]],
    *,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run closed-loop live MuJoCo 3.3.7 rollouts + 5-phase contact breakdown + policy Hz."""
    from mqr.jepa.contact_benchmark_v4 import summarize_contact_phases

    rollouts: List[Dict[str, Any]] = []
    step_lat_ms: List[float] = []
    for i, ep in enumerate(eval_episodes):
        pol = policy_factory(ep, int(seed) + i * 31)

        def _timed(*args: Any, _p: Callable[..., np.ndarray] = pol) -> np.ndarray:
            t0 = time.perf_counter()
            a = _p(*args)
            step_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            return a

        r = env.rollout_policy(ep, _timed)
        rollouts.append(r)

    n = max(1, len(rollouts))
    succ = float(np.mean([1.0 if r.get("success", False) else 0.0 for r in rollouts]))
    raw_r = float(np.mean([1.0 if r.get("raw_reached", r.get("reached", r.get("success", False))) else 0.0 for r in rollouts]))
    coll = float(np.mean([
        1.0 if r.get("collided", r.get("contact_violation", r.get("collision", False))) else 0.0
        for r in rollouts
    ]))
    mem_acc = float(np.mean([1.0 if r.get("first_action_correct", r.get("success", False)) else 0.0 for r in rollouts]))
    dist = float(np.mean([_safe_float(r.get("final_dist", 0.0)) for r in rollouts]))
    lat = float(np.mean(step_lat_ms)) if step_lat_ms else 0.0
    hz = float(1000.0 / lat) if lat > 1e-9 else 0.0
    phases = summarize_contact_phases(rollouts) if rollouts and "phase_diagnostics" in rollouts[0] else {}
    return {
        "success_rate": succ,
        "raw_reached_rate": raw_r,
        "collision_rate": coll,
        "memory_decision_acc": mem_acc,
        "mean_final_dist": dist,
        "step_lat_ms": lat,
        "policy_hz": hz,
        "contact_phases": phases,
        "n_episodes": n,
    }


def _measure_official_model_health(
    model: Any,
    eval_episodes: Sequence[Any],
    *,
    is_rgb: bool,
    action_dim: int,
    proprio_dim: int,
    seed: int = 0,
    device: str = "cpu",
) -> Dict[str, float]:
    """Uniform held-out representation health (eff_rank_H, eff_rank_Z, transmission_HZ, linear probe)."""
    import torch
    import mqr.jepa.official_baselines as ob
    from mqr.jepa.grow_world_model import MQRJEPAGrowWorldModel, official_transmission
    from mqr.jepa.visual_zero import collate_visual_trajectories
    from mqr.jepa.zero_fusion import collate_full_trajectories

    dev = torch.device(device)
    eps = list(eval_episodes[: min(32, len(eval_episodes))])
    labels = np.asarray([float(getattr(ep, "regime", 0)) for ep in eps], dtype=np.float64)
    has_labels = len(np.unique(labels)) >= 2

    if is_rgb:
        data = collate_visual_trajectories(eps, action_dim=int(action_dim), proprio_dim=int(proprio_dim))
        obs_t = data["rgb_seq"].to(dev)
        prop_t: Optional[torch.Tensor] = data["proprio_seq"].to(dev, dtype=torch.float32)
        act_t = data["act_seq"].to(dev, dtype=torch.float32)
    else:
        data = collate_full_trajectories(eps, action_dim=int(action_dim), device=dev)
        obs_t = data["obs_seq"].to(dev, dtype=torch.float32)
        prop_t = None
        act_t = data["act_seq"].to(dev, dtype=torch.float32)

    if isinstance(model, MQRJEPAGrowWorldModel):
        hdict = model.measure_full_representation_health(
            obs_t,
            act_t,
            proprio_seq=prop_t,
            history_targets=labels if has_labels else None,
            n_shuffles=16,
            seed=int(seed),
        )
        eff_rings = hdict.get("eff_rank_rings", [0.0])
        oe = model.orthogonality_error()
        oe_val = _safe_float(oe.get("max_ortho_err", 0.0) if isinstance(oe, dict) else oe)
        return {
            "eff_rank_H": _safe_float(hdict.get("eff_rank_H", hdict.get("eff_rank_h", 0.0))),
            "eff_rank_Z": _safe_float(hdict.get("eff_rank_Z", hdict.get("eff_rank_z", 0.0))),
            "transmission_HZ": _safe_float(hdict.get("transmission_HZ", hdict.get("transmission_obs", 0.0))),
            "eff_rank_m": _safe_float(hdict.get("eff_rank_m", hdict.get("eff_rank_m_t", 0.0))),
            "eff_rank_ring0": _safe_float(eff_rings[0] if eff_rings else 0.0),
            "ortho_err": oe_val,
            "linear_history_decodability": _safe_float(hdict.get("linear_history_decodability", 0.5)),
        }

    if isinstance(model, ob.UnifiedParityWorldModel):
        hdict = ob.measure_representation_health(
            model,
            obs_t,
            act_t,
            proprio_seq=prop_t,
            labels=labels if has_labels else None,
        )
        return {
            "eff_rank_H": _safe_float(hdict.get("eff_rank_h", 0.0)),
            "eff_rank_Z": _safe_float(hdict.get("eff_rank_z", 0.0)),
            "transmission_HZ": _safe_float(hdict.get("transmission_hz", 0.0)),
            "eff_rank_m": _safe_float(hdict.get("eff_rank_m", 0.0)),
            "eff_rank_ring0": _safe_float(hdict.get("eff_rank_h_raw", 0.0)),
            "ortho_err": _safe_float(hdict.get("ortho_err", 0.0)),
            "linear_history_decodability": _safe_float(hdict.get("linear_history_decodability", 0.5)),
        }

    with torch.no_grad():
        if isinstance(model, dict) and "rssm" in model:
            enc, proj, rssm = model["encoder"], model["projector"], model["rssm"]
            bs, tl = int(obs_t.size(0)), int(obs_t.size(1))
            if is_rgb:
                rgb_chw = ob.normalize_rgb_tensor(obs_t, device=dev, dtype=torch.float32)
                h_f = enc(rgb_chw.reshape(bs * tl, 3, rgb_chw.size(-2), rgb_chw.size(-1)), prop_t.reshape(bs * tl, -1))
            else:
                h_f = enc(obs_t.reshape(bs * tl, -1))
            z_f = proj(h_f)
            z_seq = z_f.view(bs, tl, -1)
            h_cur, s_cur = rssm.init_belief(bs, dev, torch.float32)
            pa0 = torch.zeros(bs, int(action_dim), device=dev, dtype=torch.float32)
            bel_list = []
            for t in range(tl):
                pa = pa0 if t == 0 else act_t[:, t - 1]
                out = rssm.observe_step(h_cur, s_cur, pa, z_seq[:, t], sample=False)
                h_cur, s_cur = out["h"], out["s"]
                bel_list.append(torch.cat([h_cur, s_cur], dim=-1))
            bel_seq = torch.stack(bel_list, dim=1)
            feats_np = bel_seq[:, -1].detach().cpu().numpy()
            eff_m = _effective_rank_np(bel_seq.reshape(-1, bel_seq.size(-1)).detach().cpu().numpy())
            tr_val = float(official_transmission(h_f, z_f.detach()).item())
            probe = 0.5
            if has_labels and bs >= 4:
                mid = bs // 2
                probe = float(ob.linear_probe_accuracy(feats_np[:mid], labels[:mid], feats_np[mid:], labels[mid:]))
            return {
                "eff_rank_H": _effective_rank_np(h_f.detach().cpu().numpy()),
                "eff_rank_Z": _effective_rank_np(z_f.detach().cpu().numpy()),
                "transmission_HZ": tr_val,
                "eff_rank_m": eff_m,
                "eff_rank_ring0": 0.0,
                "ortho_err": 0.0,
                "linear_history_decodability": probe,
            }

        if isinstance(model, ob.OfficialVJEPA2ACModel):
            model.eval()
            z_seq = model.encode_frozen(obs_t, proprio=prop_t)
            z_f = z_seq.reshape(-1, z_seq.size(-1))
            feats_np = z_seq[:, -1].detach().cpu().numpy()
            probe = 0.5
            if has_labels and z_seq.size(0) >= 4:
                mid = z_seq.size(0) // 2
                probe = float(ob.linear_probe_accuracy(feats_np[:mid], labels[:mid], feats_np[mid:], labels[mid:]))
            return {
                "eff_rank_H": _effective_rank_np(z_f.detach().cpu().numpy()),
                "eff_rank_Z": _effective_rank_np(z_f.detach().cpu().numpy()),
                "transmission_HZ": 1.0,
                "eff_rank_m": 0.0,
                "eff_rank_ring0": 0.0,
                "ortho_err": 0.0,
                "linear_history_decodability": probe,
            }

        # OfficialINTACTModel / OfficialLeWMModel
        model.eval()
        h_seq, z_seq = model.encode(obs_t, proprio=prop_t)
        h_f = h_seq.reshape(-1, h_seq.size(-1))
        z_f = z_seq.reshape(-1, z_seq.size(-1))
        tr_val = float(official_transmission(h_f, z_f.detach()).item())
        feats_np = z_seq[:, -1].detach().cpu().numpy()
        probe = 0.5
        if has_labels and z_seq.size(0) >= 4:
            mid = z_seq.size(0) // 2
            probe = float(ob.linear_probe_accuracy(feats_np[:mid], labels[:mid], feats_np[mid:], labels[mid:]))
        return {
            "eff_rank_H": _effective_rank_np(h_f.detach().cpu().numpy()),
            "eff_rank_Z": _effective_rank_np(z_f.detach().cpu().numpy()),
            "transmission_HZ": tr_val,
            "eff_rank_m": 0.0,
            "eff_rank_ring0": 0.0,
            "ortho_err": 0.0,
            "linear_history_decodability": probe,
        }


# ---------------------------------------------------------------------------
# Pillar O1: Official Anti-Collapse & Shortcut-Free Working Memory (State)
# ---------------------------------------------------------------------------


def _run_o1_protocol(
    seed: int,
    obs_protocol: str,
    budget: ShowdownBudget,
    *,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run all 11 Pillar O1 arms on one PushCube-v4 memory_v4 observation protocol."""
    import torch
    import mqr.jepa.contact_benchmark_v4 as cb4
    import mqr.jepa.grow_world_model as gwm
    import mqr.jepa.official_baselines as ob

    cfg_16 = cb4.PushCubeV4Config(obs_protocol=obs_protocol, mode="memory_v4", delay=16, task_id=0)
    cfg_32 = cb4.PushCubeV4Config(obs_protocol=obs_protocol, mode="memory_v4", delay=32, task_id=0)
    env_16 = cb4.PushCubeV4Env(cfg_16)
    env_32 = cb4.PushCubeV4Env(cfg_32)

    proto_off = 0 if obs_protocol == "full_state" else 50000
    tr_eps = cb4.generate_pushcube_v4_dataset(seed + proto_off, budget.o1_n_train, cfg_16)
    ev_16 = cb4.generate_pushcube_v4_dataset(seed + proto_off + 10000, budget.o1_n_eval, cfg_16)
    ev_32 = cb4.generate_pushcube_v4_dataset(seed + proto_off + 20000, budget.o1_n_eval_extrap, cfg_32)

    # Built-in dataset integrity & anti-shortcut gate on the exact split
    integ = cb4.audit_v4_dataset_integrity(tr_eps, ev_16, require_unique_paths=True)
    fl = cb4.eval_first_event_latch_baseline(tr_eps, ev_16, is_rgb=False)
    ll = cb4.eval_last_event_latch_baseline(tr_eps, ev_16, is_rgb=False)
    sn = cb4.eval_state_top2_novelty_baseline(tr_eps, ev_16, top_k=2, give_oracle_query=True)
    pe = cb4.eval_peak_and_ema_baselines(tr_eps, ev_16, is_rgb=False)
    oc = cb4.eval_oracle_memory_decoder(ev_16, is_rgb=False)
    anti_shortcut = {
        "integrity_overlap": int(integ.get("exact_overlap", -1)),
        "first_event_latch": _safe_float(fl.get("max_acc", fl.get("first_event_raw_acc", 0.5))),
        "last_event_latch": _safe_float(ll.get("max_acc", ll.get("last_event_raw_acc", 0.5))),
        "state_top2_novelty": _safe_float(sn.get("max_acc", sn.get("state_top2_1nn_acc", 0.5))),
        "peak_baseline": _safe_float(pe.get("peak_1nn_acc", 0.5)),
        "ema_baseline": _safe_float(pe.get("ema_1nn_acc", 0.5)),
        "query_only": _safe_float(pe.get("query_only_acc", 0.5)),
        "history_only": _safe_float(pe.get("history_only_acc", 0.5)),
        "oracle_causal": _safe_float(oc.get("oracle_regime_acc", 1.0)),
    }

    arms: Dict[str, Dict[str, Any]] = {}

    def _record_arm(name: str, model_obj: Any, ev16: Dict[str, Any], ev32: Dict[str, Any], health: Dict[str, float], train_s: float) -> None:
        if isinstance(model_obj, dict) and "rssm" in model_obj:
            p_cnt = sum(_count_params_and_bytes(m)[0] for m in (model_obj["encoder"], model_obj["projector"], model_obj["rssm"]))
            b_cnt = sum(_count_params_and_bytes(m)[1] for m in (model_obj["encoder"], model_obj["projector"], model_obj["rssm"]))
        else:
            p_cnt, b_cnt = _count_params_and_bytes(model_obj)
        arms[name] = {
            "success_rate": float(ev16["success_rate"]),
            "raw_reached_rate": float(ev16["raw_reached_rate"]),
            "collision_rate": float(ev16["collision_rate"]),
            "memory_decision_acc": float(ev16.get("memory_decision_acc", ev16["success_rate"])),
            "mean_final_dist": float(ev16["mean_final_dist"]),
            "delay32_extrap_success": float(ev32["success_rate"]),
            "delay32_memory_decision_acc": float(ev32.get("memory_decision_acc", ev32["success_rate"])),
            "delay32_collision_rate": float(ev32["collision_rate"]),
            "step_lat_ms": float(ev16["step_lat_ms"]),
            "policy_hz": float(ev16["policy_hz"]),
            "param_count": int(p_cnt),
            "runtime_bytes": int(b_cnt),
            "train_elapsed_s": float(train_s),
            **health,
        }

    # 1. MQR-JEPA-Grow (Official SADL + Orthogonal Cyclic-Givens Ring)
    t0 = time.perf_counter()
    mcfg_sadl = gwm.MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=cfg_16.obs_dim,
        action_dim=cfg_16.action_dim,
        enc_dim=32,
        latent_dim=16,
        hidden_dim=64,
        mem_dim=16,
        ring_dim=16,
        use_ring=True,
        use_sadl=True,
        sadl_mode="official",
        lambda_d=0.015,
        lambda_s=0.01,
        w_gate_reg=0.015,
    )
    m_grow = gwm.train_grow_world_model(
        tr_eps, mcfg_sadl, seed=seed, steps=budget.o1_steps, batch_size=budget.o1_batch_size, lr=2.5e-3, device=device
    )
    dt_grow = time.perf_counter() - t0
    mqr_params, _ = _count_params_and_bytes(m_grow)
    ev16_g = _evaluate_policy_suite(
        env_16,
        ev_16,
        lambda ep, s: m_grow.make_live_closed_loop_policy(
            ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions, mode="direct", seed=s
        ),
        seed=seed,
    )
    ev32_g = _evaluate_policy_suite(
        env_32,
        ev_32,
        lambda ep, s: m_grow.make_live_closed_loop_policy(
            ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions, mode="direct", seed=s
        ),
        seed=seed + 7,
    )
    h_grow = _measure_official_model_health(
        m_grow, ev_16, is_rgb=False, action_dim=cfg_16.action_dim, proprio_dim=0, seed=seed, device=device
    )
    _record_arm("mqr_jepa_grow_sadl", m_grow, ev16_g, ev32_g, h_grow, dt_grow)

    # 2. MQR-JEPA-Grow (No-SADL collapse ablation)
    t0 = time.perf_counter()
    mcfg_nosadl = gwm.MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=cfg_16.obs_dim,
        action_dim=cfg_16.action_dim,
        enc_dim=32,
        latent_dim=16,
        hidden_dim=64,
        mem_dim=16,
        ring_dim=16,
        use_ring=True,
        use_sadl=False,
        w_gate_reg=0.015,
    )
    m_grow_ns = gwm.train_grow_world_model(
        tr_eps, mcfg_nosadl, seed=seed, steps=budget.o1_steps, batch_size=budget.o1_batch_size, lr=2.5e-3, device=device
    )
    dt_ns = time.perf_counter() - t0
    ev16_ns = _evaluate_policy_suite(
        env_16,
        ev_16,
        lambda ep, s: m_grow_ns.make_live_closed_loop_policy(
            ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions, mode="direct", seed=s
        ),
        seed=seed,
    )
    ev32_ns = _evaluate_policy_suite(
        env_32,
        ev_32,
        lambda ep, s: m_grow_ns.make_live_closed_loop_policy(
            ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions, mode="direct", seed=s
        ),
        seed=seed + 7,
    )
    h_ns = _measure_official_model_health(
        m_grow_ns, ev_16, is_rgb=False, action_dim=cfg_16.action_dim, proprio_dim=0, seed=seed, device=device
    )
    _record_arm("mqr_jepa_grow_no_sadl", m_grow_ns, ev16_ns, ev32_ns, h_ns, dt_ns)

    # 3 & 4. Official INTACT + Official SADL (Direct & Guarded-A)
    ocfg_sadl = ob.OfficialWorldModelConfig(
        obs_dim=cfg_16.obs_dim,
        action_dim=cfg_16.action_dim,
        enc_dim=32,
        latent_dim=16,
        hidden_dim=64,
        regularizer="official_sadl",
        plan_horizon=4,
        guarded_samples=budget.o1_guarded_samples,
        guarded_steps=budget.o1_guarded_steps,
        guarded_topk=budget.o1_guarded_topk,
        cem_samples=budget.o1_cem_samples,
        cem_steps=budget.o1_cem_steps,
        cem_topk=budget.o1_cem_topk,
    )
    t0 = time.perf_counter()
    m_intact, _ = ob.train_official_model(
        ob.OfficialINTACTModel(ocfg_sadl),
        tr_eps,
        steps=budget.o1_official_steps,
        batch_size=budget.o1_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    dt_int = time.perf_counter() - t0
    h_int = _measure_official_model_health(
        m_intact, ev_16, is_rgb=False, action_dim=cfg_16.action_dim, proprio_dim=0, seed=seed, device=device
    )
    ev16_id = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="direct", seed=s), seed=seed)
    ev32_id = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="direct", seed=s), seed=seed + 7)
    _record_arm("official_intact_sadl_direct", m_intact, ev16_id, ev32_id, h_int, dt_int)

    ev16_ig = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="guarded", seed=s), seed=seed)
    ev32_ig = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="guarded", seed=s), seed=seed + 7)
    _record_arm("official_intact_sadl_guarded", m_intact, ev16_ig, ev32_ig, h_int, dt_int)

    # 5. Official INTACT (No Regularizer — Collapse Control)
    ocfg_noreg = copy.deepcopy(ocfg_sadl)
    ocfg_noreg.regularizer = "none"
    t0 = time.perf_counter()
    m_int_nr, _ = ob.train_official_model(
        ob.OfficialINTACTModel(ocfg_noreg),
        tr_eps,
        steps=budget.o1_official_steps,
        batch_size=budget.o1_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    dt_nr = time.perf_counter() - t0
    h_nr = _measure_official_model_health(
        m_int_nr, ev_16, is_rgb=False, action_dim=cfg_16.action_dim, proprio_dim=0, seed=seed, device=device
    )
    ev16_nr = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_int_nr, ep, inference_mode="direct", seed=s), seed=seed)
    ev32_nr = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_int_nr, ep, inference_mode="direct", seed=s), seed=seed + 7)
    _record_arm("official_intact_noreg_direct", m_int_nr, ev16_nr, ev32_nr, h_nr, dt_nr)

    # 6. Official LeWM (MSE + 0.09*SIGReg + Pure-CEM)
    ocfg_lewm = copy.deepcopy(ocfg_sadl)
    ocfg_lewm.w_sigreg = 0.09
    t0 = time.perf_counter()
    m_lewm, _ = ob.train_official_model(
        ob.OfficialLeWMModel(ocfg_lewm),
        tr_eps,
        steps=budget.o1_official_steps,
        batch_size=budget.o1_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    dt_lewm = time.perf_counter() - t0
    h_lewm = _measure_official_model_health(
        m_lewm, ev_16, is_rgb=False, action_dim=cfg_16.action_dim, proprio_dim=0, seed=seed, device=device
    )
    ev16_lw = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_lewm, ep, inference_mode="pure_cem", seed=s), seed=seed)
    ev32_lw = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_lewm, ep, inference_mode="pure_cem", seed=s), seed=seed + 7)
    _record_arm("official_lewm_sigreg_cem", m_lewm, ev16_lw, ev32_lw, h_lewm, dt_lewm)

    # 7. Official V-JEPA 2-AC (Cloned Pretrained Official SADL Encoder Frozen + L1 Interleaved CEM)
    t0 = time.perf_counter()
    m_vjepa = ob.OfficialVJEPA2ACModel(
        ocfg_sadl,
        state_cond_dim=cfg_16.obs_dim,
        auto_steps=2,
        encoder=copy.deepcopy(m_intact.encoder),
        projector=copy.deepcopy(m_intact.projector),
        freeze_encoder=True,
    )
    m_vjepa, _ = ob.train_official_model(
        m_vjepa,
        tr_eps,
        steps=budget.o1_official_steps,
        batch_size=budget.o1_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    dt_vj = time.perf_counter() - t0
    h_vj = _measure_official_model_health(
        m_vjepa, ev_16, is_rgb=False, action_dim=cfg_16.action_dim, proprio_dim=0, seed=seed, device=device
    )
    ev16_vj = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_vjepa, ep, inference_mode="pure_cem", seed=s), seed=seed)
    ev32_vj = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_vjepa, ep, inference_mode="pure_cem", seed=s), seed=seed + 7)
    _record_arm("official_vjepa2_ac_cem", m_vjepa, ev16_vj, ev32_vj, h_vj, dt_vj)

    # 8. Official MemJEPA (RSSM + DreamerV2/V3 Balanced KL + Suffix Erasure + Imagined CEM)
    mem_bundle, mem_met = _train_official_memjepa_rssm(
        m_intact.encoder,
        m_intact.projector,
        tr_eps,
        modality="state",
        action_dim=cfg_16.action_dim,
        proprio_dim=0,
        latent_dim=16,
        steps=budget.o1_official_steps,
        batch_size=budget.o1_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    h_mem = _measure_official_model_health(
        mem_bundle, ev_16, is_rgb=False, action_dim=cfg_16.action_dim, proprio_dim=0, seed=seed, device=device
    )
    ev16_mj = _evaluate_policy_suite(
        env_16,
        ev_16,
        lambda ep, s: _make_memjepa_rssm_policy(
            mem_bundle, ep, horizon=4, num_samples=budget.o1_cem_samples, n_steps=budget.o1_cem_steps, topk=budget.o1_cem_topk, seed=s
        ),
        seed=seed,
    )
    ev32_mj = _evaluate_policy_suite(
        env_32,
        ev_32,
        lambda ep, s: _make_memjepa_rssm_policy(
            mem_bundle, ep, horizon=4, num_samples=budget.o1_cem_samples, n_steps=budget.o1_cem_steps, topk=budget.o1_cem_topk, seed=s
        ),
        seed=seed + 7,
    )
    _record_arm("official_memjepa_rssm_cem", mem_bundle, ev16_mj, ev32_mj, h_mem, mem_met["elapsed_s"])

    # 9-11. Matched-Parameter Controls under Shared Parity Loop + Official SADL
    base_pcfg = ob.SharedParityTrainConfig(
        obs_dim=cfg_16.obs_dim,
        action_dim=cfg_16.action_dim,
        enc_dim=32,
        latent_dim=16,
        mem_dim=16,
        hidden_dim=64,
        regularizer="official_sadl",
        steps=budget.o1_steps,
        batch_size=budget.o1_batch_size,
        lr=2.5e-3,
    )
    for arm_name, mkind in (
        ("matched_non_orthogonal_sadl", "non_orthogonal_recurrent"),
        ("matched_gru_sadl", "gru"),
        ("matched_lstm_sadl", "lstm"),
    ):
        pcfg = ob.match_baseline_param_budget(mkind, mqr_params, base_pcfg)
        t0 = time.perf_counter()
        mp, _ = ob.train_parity_world_model(ob.UnifiedParityWorldModel(pcfg), tr_eps, pcfg, seed=seed, device=device)
        dt_p = time.perf_counter() - t0
        h_p = _measure_official_model_health(
            mp, ev_16, is_rgb=False, action_dim=cfg_16.action_dim, proprio_dim=0, seed=seed, device=device
        )
        ev16_p = _evaluate_policy_suite(env_16, ev_16, lambda ep, s, _m=mp: ob.make_closed_loop_policy(_m, ep, inference_mode="direct", seed=s), seed=seed)
        ev32_p = _evaluate_policy_suite(env_32, ev_32, lambda ep, s, _m=mp: ob.make_closed_loop_policy(_m, ep, inference_mode="direct", seed=s), seed=seed + 7)
        _record_arm(arm_name, mp, ev16_p, ev32_p, h_p, dt_p)

    return {
        "obs_protocol": obs_protocol,
        "obs_dim": int(cfg_16.obs_dim),
        "anti_shortcut": anti_shortcut,
        "arms": arms,
    }


def run_pillar_o1_seed(seed: int, budget: ShowdownBudget) -> Dict[str, Any]:
    """Execute Pillar O1 for one independent seed across full_state & partial_state."""
    t0 = time.perf_counter()
    full_res = _run_o1_protocol(seed, "full_state", budget, device="cpu")
    part_res = _run_o1_protocol(seed, "partial_state", budget, device="cpu")
    return {
        "pillar": "O1",
        "seed": int(seed),
        "elapsed_s": float(time.perf_counter() - t0),
        "protocols": {
            "full_state": full_res,
            "partial_state": part_res,
        },
    }


# ---------------------------------------------------------------------------
# Pillar O2: Official Zero-Expert Transfer on Strictly Held-Out Unseen Shifts
# ---------------------------------------------------------------------------


def _run_o2_domain(
    seed: int,
    domain: str,
    budget: ShowdownBudget,
    *,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run Pillar O2 on all 4 held-out unseen shifts for PushCube-v4 or Arm3D-Push-v4."""
    import torch
    import mqr.jepa.calibration_v4 as cal4
    import mqr.jepa.contact_benchmark_v4 as cb4
    import mqr.jepa.grow_world_model as gwm
    import mqr.jepa.official_baselines as ob

    dom_off = 0 if domain == "pushcube_v4" else 100000
    if domain == "pushcube_v4":
        cfg_nom = cb4.PushCubeV4Config(obs_protocol="full_state", mode="markov")
        env_nom = cb4.PushCubeV4Env(cfg_nom)
        tr_nom = cb4.generate_pushcube_v4_dataset(seed + dom_off, budget.o2_n_train_pc, cfg_nom)
        ev_nom = cb4.generate_pushcube_v4_dataset(seed + dom_off + 10000, budget.o2_n_eval, cfg_nom)
        n_steps_grow = budget.o2_steps_pc
    else:
        cfg_nom = cb4.Arm3DV4Config(task="push", obs_protocol="full_state")
        env_nom = cb4.Arm3DV4Env(cfg_nom)
        tr_nom = cb4.generate_arm3d_v4_dataset(seed + dom_off, budget.o2_n_train_arm, cfg_nom)
        ev_nom = cb4.generate_arm3d_v4_dataset(seed + dom_off + 10000, budget.o2_n_eval, cfg_nom)
        n_steps_grow = budget.o2_steps_arm

    # 1. Train ONE nominal MQR-JEPA-Grow checkpoint (frozen across all held-out shifts!)
    mcfg = gwm.MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=cfg_nom.obs_dim,
        action_dim=cfg_nom.action_dim,
        enc_dim=32,
        latent_dim=16,
        hidden_dim=64,
        mem_dim=16,
        ring_dim=16,
        use_ring=True,
        use_sadl=True,
        sadl_mode="official",
    )
    m_grow = gwm.train_grow_world_model(
        tr_nom, mcfg, seed=seed, steps=n_steps_grow, batch_size=32 if not budget.smoke else 10, lr=2.5e-3, device=device
    )
    nom_grow = gwm.evaluate_grow_world_model(m_grow, env_nom, ev_nom, mode="direct", seed=seed)

    # 2. Train ONE nominal Official INTACT + Official SADL checkpoint on the EXACT same nominal set
    ocfg = ob.OfficialWorldModelConfig(
        obs_dim=cfg_nom.obs_dim,
        action_dim=cfg_nom.action_dim,
        enc_dim=32,
        latent_dim=16,
        hidden_dim=64,
        regularizer="official_sadl",
        plan_horizon=4,
        guarded_samples=budget.o2_cem_samples,
        guarded_steps=budget.o2_cem_iters,
        guarded_topk=min(12, budget.o2_cem_samples // 4),
    )
    m_intact, _ = ob.train_official_model(
        ob.OfficialINTACTModel(ocfg),
        tr_nom,
        steps=budget.o2_official_steps,
        batch_size=32 if not budget.smoke else 10,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    nom_intact_dir = _evaluate_policy_suite(
        env_nom, ev_nom, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="direct", seed=s), seed=seed
    )
    nom_intact_grd = _evaluate_policy_suite(
        env_nom, ev_nom, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="guarded", seed=s), seed=seed
    )

    cal_arms = (
        "frozen_direct",
        "frozen_guarded",
        "official_predictor_ttt_guarded",
        "plain_ols_sysid",
        "jepa_ttt_sec14_action_mlp",
        "mqr_gauge_only",
        "mqr_full_calibration",
    )
    cal_cfg = cal4.CalibrationV4Config(
        k_unlab=budget.o2_k_unlab,
        wall_clock_budget_ms=budget.o2_wall_clock_ms,
        ttt_max_steps=budget.o2_ttt_steps,
        sec14_max_steps=budget.o2_ttt_steps,
        cem_samples=budget.o2_cem_samples,
        cem_elites=max(4, budget.o2_cem_samples // 5),
        cem_iters=budget.o2_cem_iters,
    )

    per_shift: Dict[str, Dict[str, Any]] = {}
    for sh_idx, shift_name in enumerate(HELD_OUT_UNSEEN_SHIFT_TYPES):
        sh_seed_init = seed + dom_off + 20000 + sh_idx * 1000
        sh_seed_eval = seed + dom_off + 30000 + sh_idx * 1000
        if domain == "pushcube_v4":
            cfg_sh = cb4.PushCubeV4Config(obs_protocol="full_state", mode="markov", shift_name=shift_name)
            env_sh = cb4.PushCubeV4Env(cfg_sh)
            sh_init = cb4.generate_pushcube_v4_dataset(sh_seed_init, budget.o2_n_init, cfg_sh)
            sh_eval = cb4.generate_pushcube_v4_dataset(sh_seed_eval, budget.o2_n_eval, cfg_sh)
        else:
            cfg_sh = cb4.Arm3DV4Config(task="push", obs_protocol="full_state", shift_name=shift_name)
            env_sh = cb4.Arm3DV4Env(cfg_sh)
            sh_init = cb4.generate_arm3d_v4_dataset(sh_seed_init, budget.o2_n_init, cfg_sh)
            sh_eval = cb4.generate_arm3d_v4_dataset(sh_seed_eval, budget.o2_n_eval, cfg_sh)

        # Shared NaN-scrubbed unlabeled rollout batch (K_expert = 0!)
        shared_batch = cal4.collect_shared_unlabeled_batch_v4(
            m_grow, env_sh, sh_init, k_unlab=budget.o2_k_unlab, seed=sh_seed_init + 1009
        )
        suite = cal4.run_9arm_calibration_suite(
            m_grow,
            env_sh,
            sh_init,
            sh_eval,
            arms=cal_arms,
            k_unlab=budget.o2_k_unlab,
            shared_unlabeled_batch=shared_batch,
            cfg=cal_cfg,
            seed=sh_seed_eval,
        )

        shift_arms: Dict[str, Dict[str, Any]] = {}
        for aname, adata in suite["arms"].items():
            shift_arms[aname] = {
                "success_rate": _safe_float(adata.get("success_rate", 0.0)),
                "collision_rate": _safe_float(adata.get("collision_rate", 0.0)),
                "mean_final_dist": _safe_float(adata.get("final_dist", adata.get("mean_final_dist", 0.0))),
                "adapt_ms": _safe_float(adata.get("adapt_ms", 0.0)),
                "param_count": int(adata.get("param_count", 0)),
                "pred_mse_before": _safe_float(adata.get("pred_mse_before", 0.0)),
                "pred_mse_after": _safe_float(adata.get("pred_mse_after", 0.0)),
            }

        # End-to-end Official INTACT+SADL zero-shot (Direct & Guarded-A) on the exact same held-out shift
        ev_iz_d = _evaluate_policy_suite(
            env_sh, sh_eval, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="direct", seed=s), seed=sh_seed_eval
        )
        ev_iz_g = _evaluate_policy_suite(
            env_sh, sh_eval, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="guarded", seed=s), seed=sh_seed_eval
        )
        intact_p, _ = _count_params_and_bytes(m_intact)
        shift_arms["official_intact_sadl_zs_direct"] = {
            "success_rate": float(ev_iz_d["success_rate"]),
            "collision_rate": float(ev_iz_d["collision_rate"]),
            "mean_final_dist": float(ev_iz_d["mean_final_dist"]),
            "adapt_ms": 0.0,
            "param_count": int(intact_p),
        }
        shift_arms["official_intact_sadl_zs_guarded"] = {
            "success_rate": float(ev_iz_g["success_rate"]),
            "collision_rate": float(ev_iz_g["collision_rate"]),
            "mean_final_dist": float(ev_iz_g["mean_final_dist"]),
            "adapt_ms": 0.0,
            "param_count": int(intact_p),
        }

        # End-to-end Official Persistent-Replay Predictor-TTT wrapping OfficialINTACTModel directly
        ttt_cfg = ob.PersistentTTTConfig(
            batch_steps=budget.o2_ttt_steps,
            plan_horizon=3,
            guarded_samples=budget.o2_cem_samples,
            guarded_steps=budget.o2_cem_iters,
            guarded_topk=max(4, budget.o2_cem_samples // 5),
        )
        ttt_intact = ob.OfficialPersistentReplayPredictorTTT(
            copy.deepcopy(m_intact), cfg=ttt_cfg, seed=sh_seed_eval, device=device
        )
        t_adapt = time.perf_counter()
        ttt_batch_dict = {
            "obs": shared_batch.o,
            "action": shared_batch.a,
            "next_obs": shared_batch.on,
            "ep_idx": shared_batch.ep_idx,
        }
        ttt_intact.fit_unlabeled_batch(
            ttt_batch_dict, steps=budget.o2_ttt_steps, max_wall_ms=budget.o2_wall_clock_ms
        )
        adapt_ms_it = (time.perf_counter() - t_adapt) * 1000.0
        ev_ittt = _evaluate_policy_suite(
            env_sh, sh_eval, lambda ep, s: ob.make_closed_loop_policy(ttt_intact, ep, inference_mode="guarded", seed=s), seed=sh_seed_eval
        )
        shift_arms["official_intact_predictor_ttt_guarded"] = {
            "success_rate": float(ev_ittt["success_rate"]),
            "collision_rate": float(ev_ittt["collision_rate"]),
            "mean_final_dist": float(ev_ittt["mean_final_dist"]),
            "adapt_ms": float(adapt_ms_it),
            "param_count": int(ttt_intact.param_count()),
        }

        per_shift[shift_name] = {
            "max_backbone_diff": _safe_float(suite.get("max_backbone_diff", 0.0)),
            "arms": shift_arms,
        }

    return {
        "domain": domain,
        "obs_dim": int(cfg_nom.obs_dim),
        "action_dim": int(cfg_nom.action_dim),
        "nominal": {
            "mqr_jepa_grow_direct": float(nom_grow["success_rate"]),
            "official_intact_sadl_direct": float(nom_intact_dir["success_rate"]),
            "official_intact_sadl_guarded": float(nom_intact_grd["success_rate"]),
        },
        "shifts": per_shift,
    }


def run_pillar_o2_seed(seed: int, budget: ShowdownBudget) -> Dict[str, Any]:
    """Execute Pillar O2 (zero-expert transfer on 4 unseen shifts) across PushCube-v4 & Arm3D-Push-v4."""
    t0 = time.perf_counter()
    pc_res = _run_o2_domain(seed, "pushcube_v4", budget, device="cpu")
    arm_res = _run_o2_domain(seed, "arm3d_push_v4", budget, device="cpu")
    return {
        "pillar": "O2",
        "seed": int(seed),
        "elapsed_s": float(time.perf_counter() - t0),
        "domains": {
            "pushcube_v4": pc_res,
            "arm3d_push_v4": arm_res,
        },
    }


# ---------------------------------------------------------------------------
# Pillar O3: Official Unbounded Online Continual Stream & Autonomous Scaling
# ---------------------------------------------------------------------------


def _build_autonomous_grow_controller(base_model: Any, *, seed: int) -> Any:
    """Instantiate AutonomousMQRJEPAController from mqr.jepa.grow_admission."""
    import mqr.jepa.grow_admission as ga

    cls = getattr(ga, "AutonomousMQRJEPAController", None)
    if cls is None:
        raise ImportError("mqr.jepa.grow_admission.AutonomousMQRJEPAController not found")
    cfg_cls = (
        getattr(ga, "AutonomousAdmissionConfig", None)
        or getattr(ga, "GrowAdmissionConfig", None)
        or getattr(ga, "AutonomousControllerConfig", None)
    )
    if cfg_cls is not None:
        cfg = cfg_cls(seed=int(seed))
        return cls(copy.deepcopy(base_model), cfg=cfg)
    return cls(copy.deepcopy(base_model))


def run_pillar_o3_seed(seed: int, budget: ShowdownBudget) -> Dict[str, Any]:
    """Execute Pillar O3: unbounded continual stream (A->B->C->D->N->A_rev->D_rev->E) + mid-episode switch."""
    import dataclasses
    import mqr.jepa.contact_benchmark_v4 as cb4
    import mqr.jepa.continual_stream_v4 as cs4
    import mqr.jepa.grow_world_model as gwm
    import mqr.jepa.official_baselines as ob

    t0 = time.perf_counter()
    stream_cfg = cs4.ContinualStreamConfig(
        domain="pushcube",
        obs_protocol="full_state",
        episodes_per_phase=budget.o3_episodes_per_phase,
    )
    stream = cs4.build_continual_stream_v4(seed, stream_cfg)
    sw_suite = cs4.build_mid_episode_switch_suite(seed + 40000, stream_cfg, n_per_pair=budget.o3_switch_per_pair)

    # Train base nominal MQR-JEPA-Grow model on matching Phase-A stream episodes (exact obs_seq len=17 & goal_obs!)
    phase_a_train = cs4.build_continual_stream_v4(
        seed + 70000,
        stream_cfg,
        phases=[cs4.StreamPhaseSpec(name="A", n_episodes=budget.o3_n_train_nom)],
    )
    tr_nom = phase_a_train.episodes
    mcfg = gwm.MQRJEPAGrowConfig(
        obs_mode="state",
        obs_dim=stream.obs_dim,
        action_dim=stream.action_dim,
        enc_dim=32,
        latent_dim=16,
        hidden_dim=64,
        mem_dim=16,
        ring_dim=16,
        use_ring=True,
        use_sadl=True,
        sadl_mode="official",
    )
    base_grow = gwm.train_grow_world_model(
        tr_nom, mcfg, seed=seed, steps=budget.o3_steps_nom, batch_size=32 if not budget.smoke else 10, lr=2.5e-3, device="cpu"
    )
    mqr_params, _ = _count_params_and_bytes(base_grow)

    # Train matched monolithic parity bases (Fixed Multi-Ring, GRU, LSTM) on the EXACT same nominal set
    base_pcfg = ob.SharedParityTrainConfig(
        obs_dim=stream.obs_dim,
        action_dim=stream.action_dim,
        enc_dim=32,
        latent_dim=16,
        mem_dim=16,
        hidden_dim=64,
        regularizer="official_sadl",
        steps=budget.o3_steps_nom,
        batch_size=32 if not budget.smoke else 10,
        lr=2.5e-3,
    )
    parity_bases: Dict[str, Any] = {}
    for aname, mkind in (
        ("fixed_multiring_monolithic", "mqr_fixed_multiring"),
        ("matched_gru_monolithic", "gru"),
        ("matched_lstm_monolithic", "lstm"),
    ):
        pcfg = ob.match_baseline_param_budget(mkind, mqr_params, base_pcfg)
        mp, _ = ob.train_parity_world_model(ob.UnifiedParityWorldModel(pcfg), tr_nom, pcfg, seed=seed, device="cpu")
        parity_bases[aname] = mp

    router_cfg = cs4.EqualBudgetRouterConfig(seed=seed)

    agents: List[Tuple[str, Any, Any]] = []
    # 1. Autonomous MQR-JEPA-Grow (requires grow_admission.py)
    agents.append(("mqr_jepa_grow_autonomous", _build_autonomous_grow_controller(base_grow, seed=seed), base_grow))
    # 2-4. Equal-Budget Multi-Slot Routers (Official Predictor-TTT, Online LoRA, Plain OLS)
    agents.append((
        "official_predictor_ttt_multislot",
        cs4.EqualBudgetMultiSlotRouter(copy.deepcopy(base_grow), cs4.OnlinePredictorTTTSlotBackend(seed=seed), router_cfg),
        base_grow,
    ))
    agents.append((
        "online_lora_multislot",
        cs4.EqualBudgetMultiSlotRouter(copy.deepcopy(base_grow), cs4.OnlineLoRASlotBackend(), router_cfg),
        base_grow,
    ))
    agents.append((
        "plain_ols_multislot",
        cs4.EqualBudgetMultiSlotRouter(copy.deepcopy(base_grow), cs4.PlainOLSSlotBackend(), router_cfg),
        base_grow,
    ))
    # 5. Fixed 1-Ring Monolithic Online
    agents.append((
        "fixed_1ring_monolithic",
        cs4.MonolithicOnlineStreamWrapper(copy.deepcopy(base_grow), seed=seed),
        base_grow,
    ))
    # 6-8. Fixed Multi-Ring, Matched GRU, Matched LSTM Monolithic Online
    for aname, mp in parity_bases.items():
        agents.append((
            aname,
            cs4.MonolithicOnlineStreamWrapper(copy.deepcopy(mp), seed=seed),
            mp,
        ))

    cal_eps = tr_nom[: min(16, len(tr_nom))]
    arms_out: Dict[str, Dict[str, Any]] = {}
    for aname, agent, ref_base in agents:
        t_a = time.perf_counter()
        if hasattr(agent, "calibrate_nominal"):
            agent.calibrate_nominal(cal_eps)
        met = cs4.run_continual_stream_v4(
            stream,
            agent,
            ref_base,
            enforce_zero_prebuilt_bank=True,
            base_reference_cache=None,
            seed=seed,
        )
        if hasattr(agent, "reset_episode_prior"):
            agent.reset_episode_prior(0)
        sw_res = cs4.evaluate_mid_episode_switching(sw_suite, agent, stream_cfg)
        d = dataclasses.asdict(met)
        # Drop verbose per-episode trace from compact summary (keep per_phase & scalar metrics!)
        d.pop("episode_trace", None)
        d["mid_episode_switch_success"] = _safe_float(
            sw_res.get("overall_success_rate", sw_res.get("success_rate", 0.0))
        )
        d["mid_episode_switch_post_recovery"] = _safe_float(
            sw_res.get("post_switch_success_rate", sw_res.get("overall_success_rate", 0.0))
        )
        d["elapsed_s"] = float(time.perf_counter() - t_a)
        arms_out[aname] = d

    return {
        "pillar": "O3",
        "seed": int(seed),
        "elapsed_s": float(time.perf_counter() - t0),
        "stream_integrity": dict(stream.integrity),
        "arms": arms_out,
    }


# ---------------------------------------------------------------------------
# Pillar O4: Real 64x64x3 MuJoCo EGL RGB+Proprio Shortcut-Free Showdown
# ---------------------------------------------------------------------------


def run_pillar_o4_seed(seed: int, budget: ShowdownBudget, *, device: str = "cuda:0") -> Dict[str, Any]:
    """Execute Pillar O4 (real 64x64x3 RGB+Proprio) inside an isolated single-GPU process."""
    import torch
    import mqr.jepa.contact_benchmark_v4 as cb4
    import mqr.jepa.grow_world_model as gwm
    import mqr.jepa.official_baselines as ob

    t0 = time.perf_counter()
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    cfg_16 = cb4.PushCubeV4Config(obs_protocol="rgb_proprio", mode="memory_v4", delay=16, task_id=0)
    cfg_32 = cb4.PushCubeV4Config(obs_protocol="rgb_proprio", mode="memory_v4", delay=32, task_id=0)
    env_16 = cb4.PushCubeV4Env(cfg_16)
    env_32 = cb4.PushCubeV4Env(cfg_32)

    tr_eps = cb4.generate_pushcube_v4_dataset(seed + 200000, budget.o4_n_train, cfg_16)
    ev_16 = cb4.generate_pushcube_v4_dataset(seed + 210000, budget.o4_n_eval, cfg_16)
    ev_32 = cb4.generate_pushcube_v4_dataset(seed + 220000, budget.o4_n_eval_extrap, cfg_32)

    # Built-in RGB anti-shortcut gate on the exact generated dataset
    integ = cb4.audit_v4_dataset_integrity(tr_eps, ev_16, require_unique_paths=True)
    fl = cb4.eval_first_event_latch_baseline(tr_eps, ev_16, is_rgb=True)
    ll = cb4.eval_last_event_latch_baseline(tr_eps, ev_16, is_rgb=True)
    px = cb4.eval_pixel_top2_novelty_baseline(tr_eps, ev_16, top_k=2, give_oracle_query=True)
    pe = cb4.eval_peak_and_ema_baselines(tr_eps, ev_16, is_rgb=True)
    oc = cb4.eval_oracle_memory_decoder(ev_16, is_rgb=True)
    anti_shortcut = {
        "integrity_overlap": int(integ.get("exact_overlap", -1)),
        "min_rgb_std": _safe_float(integ.get("min_rgb_std", 0.0)),
        "first_event_latch": _safe_float(fl.get("max_acc", fl.get("first_event_raw_acc", 0.5))),
        "last_event_latch": _safe_float(ll.get("max_acc", ll.get("last_event_raw_acc", 0.5))),
        "pixel_top2_1nn": _safe_float(px.get("pixel_top2_1nn_acc", 0.5)),
        "pixel_top2_bag_1nn": _safe_float(px.get("pixel_top2_bag_1nn_acc", 0.5)),
        "pixel_top2_ridge": _safe_float(px.get("pixel_top2_ridge_acc", 0.5)),
        "pixel_top2_max": _safe_float(px.get("max_acc", 0.5)),
        "pixel_peak": _safe_float(pe.get("peak_1nn_acc", 0.5)),
        "pixel_ema": _safe_float(pe.get("ema_1nn_acc", 0.5)),
        "oracle_pixel_causal": _safe_float(oc.get("oracle_regime_acc", 1.0)),
    }

    # Identical 4x4 SpatialSoftmax CNN + Official hidden_batch projector factory across ALL arms
    base_vcfg = gwm.MQRJEPAGrowConfig(
        obs_mode="visual",
        visual_backbone="cnn",
        img_size=64,
        in_channels=3,
        obs_dim=cfg_16.obs_dim,
        proprio_dim=cfg_16.proprio_dim,
        action_dim=cfg_16.action_dim,
        enc_dim=64,
        latent_dim=16,
        hidden_dim=64,
        mem_dim=16,
        ring_dim=16,
        use_ring=True,
        use_sadl=True,
        sadl_mode="official",
    )

    def _fresh_shared_cnn() -> Tuple[Any, Any]:
        return gwm.build_grow_visual_encoder_projector(base_vcfg, seed=seed)

    arms: Dict[str, Dict[str, Any]] = {}

    def _record_rgb_arm(name: str, model_obj: Any, ev16: Dict[str, Any], ev32: Dict[str, Any], health: Dict[str, float], train_s: float) -> None:
        if isinstance(model_obj, dict) and "rssm" in model_obj:
            p_cnt = sum(_count_params_and_bytes(m)[0] for m in (model_obj["encoder"], model_obj["projector"], model_obj["rssm"]))
            b_cnt = sum(_count_params_and_bytes(m)[1] for m in (model_obj["encoder"], model_obj["projector"], model_obj["rssm"]))
        else:
            p_cnt, b_cnt = _count_params_and_bytes(model_obj)
        arms[name] = {
            "success_rate": float(ev16["success_rate"]),
            "raw_reached_rate": float(ev16["raw_reached_rate"]),
            "collision_rate": float(ev16["collision_rate"]),
            "memory_decision_acc": float(ev16.get("memory_decision_acc", ev16["success_rate"])),
            "mean_final_dist": float(ev16["mean_final_dist"]),
            "delay32_extrap_success": float(ev32["success_rate"]),
            "delay32_memory_decision_acc": float(ev32.get("memory_decision_acc", ev32["success_rate"])),
            "delay32_collision_rate": float(ev32["collision_rate"]),
            "step_lat_ms": float(ev16["step_lat_ms"]),
            "policy_hz": float(ev16["policy_hz"]),
            "param_count": int(p_cnt),
            "runtime_bytes": int(b_cnt),
            "train_elapsed_s": float(train_s),
            **health,
        }

    # 1. MQR-JEPA-Grow-RGB (4x4 CNN + Official SADL)
    t0_a = time.perf_counter()
    enc0, proj0 = _fresh_shared_cnn()
    m_grow = gwm.train_grow_world_model(
        tr_eps,
        base_vcfg,
        seed=seed,
        steps=budget.o4_steps,
        batch_size=budget.o4_batch_size,
        lr=1.5e-3,
        encoder=enc0,
        projector=proj0,
        device=device,
    )
    dt_g = time.perf_counter() - t0_a
    mqr_params, _ = _count_params_and_bytes(m_grow)
    ev16_g = _evaluate_policy_suite(
        env_16,
        ev_16,
        lambda ep, s: m_grow.make_live_closed_loop_policy(
            ep.goal_rgb,
            goal_proprio=getattr(ep, "goal_proprio", None),
            pre_obs_seq=ep.rgb_seq,
            pre_proprio_seq=ep.proprio_seq,
            pre_act_seq=ep.hist_actions,
            mode="direct",
            seed=s,
        ),
        seed=seed,
    )
    ev32_g = _evaluate_policy_suite(
        env_32,
        ev_32,
        lambda ep, s: m_grow.make_live_closed_loop_policy(
            ep.goal_rgb,
            goal_proprio=getattr(ep, "goal_proprio", None),
            pre_obs_seq=ep.rgb_seq,
            pre_proprio_seq=ep.proprio_seq,
            pre_act_seq=ep.hist_actions,
            mode="direct",
            seed=s,
        ),
        seed=seed + 7,
    )
    h_g = _measure_official_model_health(
        m_grow, ev_16, is_rgb=True, action_dim=cfg_16.action_dim, proprio_dim=cfg_16.proprio_dim, seed=seed, device=device
    )
    _record_rgb_arm("mqr_jepa_grow_rgb_sadl", m_grow, ev16_g, ev32_g, h_g, dt_g)

    # 2. MQR-JEPA-Grow-RGB (No-SADL pixel collapse ablation)
    t0_a = time.perf_counter()
    vcfg_ns = copy.deepcopy(base_vcfg)
    vcfg_ns = gwm.MQRJEPAGrowConfig(**{**vcfg_ns.__dict__, "use_sadl": False})
    enc_ns, proj_ns = _fresh_shared_cnn()
    m_grow_ns = gwm.train_grow_world_model(
        tr_eps,
        vcfg_ns,
        seed=seed,
        steps=budget.o4_steps,
        batch_size=budget.o4_batch_size,
        lr=1.5e-3,
        encoder=enc_ns,
        projector=proj_ns,
        device=device,
    )
    dt_ns = time.perf_counter() - t0_a
    ev16_ns = _evaluate_policy_suite(
        env_16,
        ev_16,
        lambda ep, s: m_grow_ns.make_live_closed_loop_policy(
            ep.goal_rgb,
            goal_proprio=getattr(ep, "goal_proprio", None),
            pre_obs_seq=ep.rgb_seq,
            pre_proprio_seq=ep.proprio_seq,
            pre_act_seq=ep.hist_actions,
            mode="direct",
            seed=s,
        ),
        seed=seed,
    )
    ev32_ns = _evaluate_policy_suite(
        env_32,
        ev_32,
        lambda ep, s: m_grow_ns.make_live_closed_loop_policy(
            ep.goal_rgb,
            goal_proprio=getattr(ep, "goal_proprio", None),
            pre_obs_seq=ep.rgb_seq,
            pre_proprio_seq=ep.proprio_seq,
            pre_act_seq=ep.hist_actions,
            mode="direct",
            seed=s,
        ),
        seed=seed + 7,
    )
    h_ns = _measure_official_model_health(
        m_grow_ns, ev_16, is_rgb=True, action_dim=cfg_16.action_dim, proprio_dim=cfg_16.proprio_dim, seed=seed, device=device
    )
    _record_rgb_arm("mqr_jepa_grow_rgb_no_sadl", m_grow_ns, ev16_ns, ev32_ns, h_ns, dt_ns)

    # 3 & 4. Official INTACT + Official SADL RGB (Direct & Guarded-A)
    ocfg_rgb = ob.OfficialWorldModelConfig(
        obs_dim=cfg_16.obs_dim,
        action_dim=cfg_16.action_dim,
        enc_dim=64,
        latent_dim=16,
        hidden_dim=64,
        modality="rgb",
        regularizer="official_sadl",
        plan_horizon=4,
        guarded_samples=budget.o4_guarded_samples,
        guarded_steps=budget.o4_guarded_steps,
        guarded_topk=budget.o4_guarded_topk,
        cem_samples=budget.o4_cem_samples,
        cem_steps=budget.o4_cem_steps,
        cem_topk=budget.o4_cem_topk,
    )
    t0_a = time.perf_counter()
    enc_i, proj_i = _fresh_shared_cnn()
    m_intact, _ = ob.train_official_model(
        ob.OfficialINTACTModel(ocfg_rgb, encoder=enc_i, projector=proj_i),
        tr_eps,
        steps=budget.o4_official_steps,
        batch_size=budget.o4_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    dt_i = time.perf_counter() - t0_a
    h_i = _measure_official_model_health(
        m_intact, ev_16, is_rgb=True, action_dim=cfg_16.action_dim, proprio_dim=cfg_16.proprio_dim, seed=seed, device=device
    )
    ev16_id = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="direct", seed=s), seed=seed)
    ev32_id = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="direct", seed=s), seed=seed + 7)
    _record_rgb_arm("official_intact_sadl_rgb_direct", m_intact, ev16_id, ev32_id, h_i, dt_i)

    ev16_ig = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="guarded", seed=s), seed=seed)
    ev32_ig = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_intact, ep, inference_mode="guarded", seed=s), seed=seed + 7)
    _record_rgb_arm("official_intact_sadl_rgb_guarded", m_intact, ev16_ig, ev32_ig, h_i, dt_i)

    # 5. Official INTACT No-Reg RGB (Collapse control)
    ocfg_nr = copy.deepcopy(ocfg_rgb)
    ocfg_nr.regularizer = "none"
    t0_a = time.perf_counter()
    enc_nr, proj_nr = _fresh_shared_cnn()
    m_int_nr, _ = ob.train_official_model(
        ob.OfficialINTACTModel(ocfg_nr, encoder=enc_nr, projector=proj_nr),
        tr_eps,
        steps=budget.o4_official_steps,
        batch_size=budget.o4_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    dt_nr = time.perf_counter() - t0_a
    h_nr = _measure_official_model_health(
        m_int_nr, ev_16, is_rgb=True, action_dim=cfg_16.action_dim, proprio_dim=cfg_16.proprio_dim, seed=seed, device=device
    )
    ev16_nr = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_int_nr, ep, inference_mode="direct", seed=s), seed=seed)
    ev32_nr = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_int_nr, ep, inference_mode="direct", seed=s), seed=seed + 7)
    _record_rgb_arm("official_intact_noreg_rgb_direct", m_int_nr, ev16_nr, ev32_nr, h_nr, dt_nr)

    # 6. Official LeWM RGB (SIGReg + Pure-CEM)
    ocfg_lw = copy.deepcopy(ocfg_rgb)
    ocfg_lw.w_sigreg = 0.09
    t0_a = time.perf_counter()
    enc_lw, proj_lw = _fresh_shared_cnn()
    m_lewm, _ = ob.train_official_model(
        ob.OfficialLeWMModel(ocfg_lw, encoder=enc_lw, projector=proj_lw),
        tr_eps,
        steps=budget.o4_official_steps,
        batch_size=budget.o4_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    dt_lw = time.perf_counter() - t0_a
    h_lw = _measure_official_model_health(
        m_lewm, ev_16, is_rgb=True, action_dim=cfg_16.action_dim, proprio_dim=cfg_16.proprio_dim, seed=seed, device=device
    )
    ev16_lw = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_lewm, ep, inference_mode="pure_cem", seed=s), seed=seed)
    ev32_lw = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_lewm, ep, inference_mode="pure_cem", seed=s), seed=seed + 7)
    _record_rgb_arm("official_lewm_sigreg_rgb_cem", m_lewm, ev16_lw, ev32_lw, h_lw, dt_lw)

    # 7. Official V-JEPA 2-AC RGB (Cloned Pretrained Official SADL CNN Frozen + L1 CEM)
    t0_a = time.perf_counter()
    m_vj = ob.OfficialVJEPA2ACModel(
        ocfg_rgb,
        state_cond_dim=cfg_16.proprio_dim,
        auto_steps=2,
        encoder=copy.deepcopy(m_intact.encoder),
        projector=copy.deepcopy(m_intact.projector),
        freeze_encoder=True,
    )
    m_vj, _ = ob.train_official_model(
        m_vj,
        tr_eps,
        steps=budget.o4_official_steps,
        batch_size=budget.o4_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    dt_vj = time.perf_counter() - t0_a
    h_vj = _measure_official_model_health(
        m_vj, ev_16, is_rgb=True, action_dim=cfg_16.action_dim, proprio_dim=cfg_16.proprio_dim, seed=seed, device=device
    )
    ev16_vj = _evaluate_policy_suite(env_16, ev_16, lambda ep, s: ob.make_closed_loop_policy(m_vj, ep, inference_mode="pure_cem", seed=s), seed=seed)
    ev32_vj = _evaluate_policy_suite(env_32, ev_32, lambda ep, s: ob.make_closed_loop_policy(m_vj, ep, inference_mode="pure_cem", seed=s), seed=seed + 7)
    _record_rgb_arm("official_vjepa2_ac_rgb_cem", m_vj, ev16_vj, ev32_vj, h_vj, dt_vj)

    # 8. Official MemJEPA RGB (RSSM + Balanced KL + Suffix Erasure + Imagined CEM)
    mem_bundle, mem_met = _train_official_memjepa_rssm(
        m_intact.encoder,
        m_intact.projector,
        tr_eps,
        modality="rgb",
        action_dim=cfg_16.action_dim,
        proprio_dim=cfg_16.proprio_dim,
        latent_dim=16,
        steps=budget.o4_official_steps,
        batch_size=budget.o4_batch_size,
        lr=1e-3,
        seed=seed,
        device=device,
    )
    h_mem = _measure_official_model_health(
        mem_bundle, ev_16, is_rgb=True, action_dim=cfg_16.action_dim, proprio_dim=cfg_16.proprio_dim, seed=seed, device=device
    )
    ev16_mj = _evaluate_policy_suite(
        env_16,
        ev_16,
        lambda ep, s: _make_memjepa_rssm_policy(
            mem_bundle, ep, horizon=4, num_samples=budget.o4_cem_samples, n_steps=budget.o4_cem_steps, topk=budget.o4_cem_topk, seed=s
        ),
        seed=seed,
    )
    ev32_mj = _evaluate_policy_suite(
        env_32,
        ev_32,
        lambda ep, s: _make_memjepa_rssm_policy(
            mem_bundle, ep, horizon=4, num_samples=budget.o4_cem_samples, n_steps=budget.o4_cem_steps, topk=budget.o4_cem_topk, seed=s
        ),
        seed=seed + 7,
    )
    _record_rgb_arm("official_memjepa_rssm_rgb_cem", mem_bundle, ev16_mj, ev32_mj, h_mem, mem_met["elapsed_s"])

    # 9-10. Matched Non-Orthogonal & Matched GRU RGB with Identical 4x4 CNN + Official SADL
    base_pcfg = ob.SharedParityTrainConfig(
        obs_dim=cfg_16.obs_dim,
        action_dim=cfg_16.action_dim,
        enc_dim=64,
        latent_dim=16,
        mem_dim=16,
        hidden_dim=64,
        modality="rgb",
        regularizer="official_sadl",
        steps=budget.o4_steps,
        batch_size=budget.o4_batch_size,
        lr=1.5e-3,
    )
    for arm_name, mkind in (
        ("matched_non_orthogonal_rgb_sadl", "non_orthogonal_recurrent"),
        ("matched_gru_rgb_sadl", "gru"),
    ):
        pcfg = ob.match_baseline_param_budget(mkind, mqr_params, base_pcfg)
        enc_p, proj_p = _fresh_shared_cnn()
        t0_a = time.perf_counter()
        mp, _ = ob.train_parity_world_model(
            ob.UnifiedParityWorldModel(pcfg, encoder=enc_p, projector=proj_p),
            tr_eps,
            pcfg,
            seed=seed,
            device=device,
        )
        dt_p = time.perf_counter() - t0_a
        h_p = _measure_official_model_health(
            mp, ev_16, is_rgb=True, action_dim=cfg_16.action_dim, proprio_dim=cfg_16.proprio_dim, seed=seed, device=device
        )
        ev16_p = _evaluate_policy_suite(env_16, ev_16, lambda ep, s, _m=mp: ob.make_closed_loop_policy(_m, ep, inference_mode="direct", seed=s), seed=seed)
        ev32_p = _evaluate_policy_suite(env_32, ev_32, lambda ep, s, _m=mp: ob.make_closed_loop_policy(_m, ep, inference_mode="direct", seed=s), seed=seed + 7)
        _record_rgb_arm(arm_name, mp, ev16_p, ev32_p, h_p, dt_p)

    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
    return {
        "pillar": "O4",
        "seed": int(seed),
        "device": str(device),
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": float(time.perf_counter() - t0),
        "anti_shortcut": anti_shortcut,
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# Subprocess Orchestration (CPU Parallel + Isolated Single-GPU Subprocesses)
# ---------------------------------------------------------------------------


def _run_o1_worker(args_tuple: Tuple[int, bool, Optional[str], str]) -> str:
    seed, smoke, code_dir, ckpt_path = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    bind_jepa_code_dir(code_dir)
    p = Path(ckpt_path)
    if _load_json_if_valid(p) is None:
        res = run_pillar_o1_seed(seed, ShowdownBudget.for_mode(smoke=smoke))
        _atomic_write_json(p, res)
    return ckpt_path


def _run_o2_worker(args_tuple: Tuple[int, bool, Optional[str], str]) -> str:
    seed, smoke, code_dir, ckpt_path = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    bind_jepa_code_dir(code_dir)
    p = Path(ckpt_path)
    if _load_json_if_valid(p) is None:
        res = run_pillar_o2_seed(seed, ShowdownBudget.for_mode(smoke=smoke))
        _atomic_write_json(p, res)
    return ckpt_path


def _run_o3_worker(args_tuple: Tuple[int, bool, Optional[str], str]) -> str:
    seed, smoke, code_dir, ckpt_path = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    bind_jepa_code_dir(code_dir)
    p = Path(ckpt_path)
    if _load_json_if_valid(p) is None:
        res = run_pillar_o3_seed(seed, ShowdownBudget.for_mode(smoke=smoke))
        _atomic_write_json(p, res)
    return ckpt_path


def _launch_isolated_o4_subtask(
    seed: int,
    *,
    smoke: bool,
    code_dir: Optional[str],
    ckpt_path: Path,
    phys_gpu: str,
) -> str:
    """Spawn a fresh single-GPU CUDA_VISIBLE_DEVICES process for Pillar O4."""
    if _load_json_if_valid(ckpt_path) is not None:
        return str(ckpt_path)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_subtask",
        "o4_seed",
        "--_seed",
        str(int(seed)),
        "--_out",
        str(ckpt_path),
    ]
    if smoke:
        cmd.append("--smoke")
    if code_dir:
        cmd.extend(["--code-dir", str(code_dir)])

    env = os.environ.copy()
    gpu_id = phys_gpu.replace("cuda:", "").strip()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["LP_NUM_THREADS"] = "8"
    env["MUJOCO_GL"] = "egl"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    libstd = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
    if os.path.isfile(libstd) and libstd not in env.get("LD_PRELOAD", ""):
        env["LD_PRELOAD"] = f"{libstd}:{env['LD_PRELOAD']}" if env.get("LD_PRELOAD") else libstd

    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Isolated O4 subtask failed for seed={seed} on GPU {gpu_id} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return str(ckpt_path)


# ---------------------------------------------------------------------------
# Multi-Seed Aggregation (Exact 2^N Sign-Flip + Holm + per_seed Everywhere)
# ---------------------------------------------------------------------------


def _aggregate_o1(seed_records: Mapping[int, Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"protocols": {}}
    skeys = [str(int(s)) for s in seeds]
    metric_keys = (
        "success_rate",
        "raw_reached_rate",
        "collision_rate",
        "memory_decision_acc",
        "mean_final_dist",
        "delay32_extrap_success",
        "delay32_memory_decision_acc",
        "step_lat_ms",
        "policy_hz",
        "eff_rank_H",
        "eff_rank_Z",
        "transmission_HZ",
        "eff_rank_m",
        "eff_rank_ring0",
        "ortho_err",
        "linear_history_decodability",
        "param_count",
        "runtime_bytes",
    )
    for proto in ("full_state", "partial_state"):
        anti_per_seed: Dict[str, Dict[str, float]] = {}
        arm_names = list(seed_records[seeds[0]]["protocols"][proto]["arms"].keys())
        arm_summaries: Dict[str, Dict[str, Any]] = {}
        succ_ps: Dict[str, Dict[str, float]] = {}
        extrap_ps: Dict[str, Dict[str, float]] = {}
        effz_ps: Dict[str, Dict[str, float]] = {}

        for s in seeds:
            asc = seed_records[s]["protocols"][proto]["anti_shortcut"]
            for k, v in asc.items():
                anti_per_seed.setdefault(k, {})[str(s)] = float(v)

        for aname in arm_names:
            arm_summaries[aname] = {}
            for mk in metric_keys:
                ps = {
                    str(s): _safe_float(seed_records[s]["protocols"][proto]["arms"][aname].get(mk, 0.0))
                    for s in seeds
                }
                arm_summaries[aname][mk] = _summarize_scalar_per_seed(ps)
            succ_ps[aname] = arm_summaries[aname]["success_rate"]["per_seed"]
            extrap_ps[aname] = arm_summaries[aname]["delay32_extrap_success"]["per_seed"]
            effz_ps[aname] = arm_summaries[aname]["eff_rank_Z"]["per_seed"]

        out["protocols"][proto] = {
            "anti_shortcut": {k: _summarize_scalar_per_seed(v) for k, v in anti_per_seed.items()},
            "arms": arm_summaries,
            "paired_vs_baselines_success": _paired_vs_baselines(succ_ps, "mqr_jepa_grow_sadl", seeds),
            "paired_vs_baselines_delay32": _paired_vs_baselines(extrap_ps, "mqr_jepa_grow_sadl", seeds),
            "paired_vs_baselines_eff_rank_Z": _paired_vs_baselines(effz_ps, "mqr_jepa_grow_sadl", seeds),
        }

    # Macro average across full_state + partial_state per seed
    arm_names = list(seed_records[seeds[0]]["protocols"]["full_state"]["arms"].keys())
    macro_ps: Dict[str, Dict[str, float]] = {}
    for aname in arm_names:
        macro_ps[aname] = {
            k: 0.5
            * (
                out["protocols"]["full_state"]["arms"][aname]["success_rate"]["per_seed"][k]
                + out["protocols"]["partial_state"]["arms"][aname]["success_rate"]["per_seed"][k]
            )
            for k in skeys
        }
    out["macro_success"] = {a: _summarize_scalar_per_seed(ps) for a, ps in macro_ps.items()}
    out["paired_macro_vs_baselines"] = _paired_vs_baselines(macro_ps, "mqr_jepa_grow_sadl", seeds)
    return out


def _aggregate_o2(seed_records: Mapping[int, Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"domains": {}}
    skeys = [str(int(s)) for s in seeds]
    all_dom_macro_ps: Dict[str, Dict[str, List[float]]] = {}

    for dom in ("pushcube_v4", "arm3d_push_v4"):
        dom_out: Dict[str, Any] = {"nominal": {}, "shifts": {}}
        # Nominal summary
        nom_keys = list(seed_records[seeds[0]]["domains"][dom]["nominal"].keys())
        for nk in nom_keys:
            dom_out["nominal"][nk] = _summarize_scalar_per_seed(
                {str(s): float(seed_records[s]["domains"][dom]["nominal"][nk]) for s in seeds}
            )

        first_sh = HELD_OUT_UNSEEN_SHIFT_TYPES[0]
        arm_names = list(seed_records[seeds[0]]["domains"][dom]["shifts"][first_sh]["arms"].keys())
        dom_arm_per_seed: Dict[str, Dict[str, List[float]]] = {a: {k: [] for k in skeys} for a in arm_names}
        dom_adapt_ms: Dict[str, List[float]] = {a: [] for a in arm_names}
        max_bb_diff = 0.0

        for sh in HELD_OUT_UNSEEN_SHIFT_TYPES:
            sh_arms_summary: Dict[str, Any] = {}
            sh_succ_ps: Dict[str, Dict[str, float]] = {}
            for s in seeds:
                max_bb_diff = max(max_bb_diff, _safe_float(seed_records[s]["domains"][dom]["shifts"][sh].get("max_backbone_diff", 0.0)))
            for aname in arm_names:
                sh_arms_summary[aname] = {}
                for mk in ("success_rate", "collision_rate", "mean_final_dist", "adapt_ms", "param_count"):
                    ps = {
                        str(s): _safe_float(seed_records[s]["domains"][dom]["shifts"][sh]["arms"][aname].get(mk, 0.0))
                        for s in seeds
                    }
                    sh_arms_summary[aname][mk] = _summarize_scalar_per_seed(ps)
                    if mk == "success_rate":
                        sh_succ_ps[aname] = ps
                        for k, v in ps.items():
                            dom_arm_per_seed[aname][k].append(v)
                    elif mk == "adapt_ms":
                        dom_adapt_ms[aname].extend(ps.values())
            dom_out["shifts"][sh] = {
                "arms": sh_arms_summary,
                "paired_vs_baselines_full": _paired_vs_baselines(sh_succ_ps, "mqr_full_calibration", seeds),
                "paired_vs_baselines_gauge": _paired_vs_baselines(sh_succ_ps, "mqr_gauge_only", seeds),
            }

        dom_macro_ps = {
            a: {k: float(np.mean(vals)) for k, vals in kmap.items()}
            for a, kmap in dom_arm_per_seed.items()
        }
        for a, ps in dom_macro_ps.items():
            all_dom_macro_ps.setdefault(a, {k: [] for k in skeys})
            for k, v in ps.items():
                all_dom_macro_ps[a][k].append(v)

        dom_out["max_backbone_diff"] = float(max_bb_diff)
        dom_out["macro_unseen_shifts"] = {a: _summarize_scalar_per_seed(ps) for a, ps in dom_macro_ps.items()}
        dom_out["adapt_ms_all_shifts"] = {
            a: {
                "mean": float(np.mean(vs)) if vs else 0.0,
                "p50": float(np.percentile(vs, 50)) if vs else 0.0,
                "p95": float(np.percentile(vs, 95)) if vs else 0.0,
                "max": float(np.max(vs)) if vs else 0.0,
            }
            for a, vs in dom_adapt_ms.items()
        }
        dom_out["paired_macro_vs_baselines_full"] = _paired_vs_baselines(dom_macro_ps, "mqr_full_calibration", seeds)
        dom_out["paired_macro_vs_baselines_gauge"] = _paired_vs_baselines(dom_macro_ps, "mqr_gauge_only", seeds)
        out["domains"][dom] = dom_out

    overall_ps = {
        a: {k: float(np.mean(vals)) for k, vals in kmap.items()}
        for a, kmap in all_dom_macro_ps.items()
    }
    out["overall_unseen_shift_success"] = {a: _summarize_scalar_per_seed(ps) for a, ps in overall_ps.items()}
    out["paired_overall_vs_baselines_full"] = _paired_vs_baselines(overall_ps, "mqr_full_calibration", seeds)
    out["paired_overall_vs_baselines_gauge"] = _paired_vs_baselines(overall_ps, "mqr_gauge_only", seeds)
    return out


def _aggregate_o3(seed_records: Mapping[int, Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    arm_names = list(seed_records[seeds[0]]["arms"].keys())
    metric_keys = (
        "R_old",
        "R_old_ref",
        "R_old_drop",
        "R_old_initial_A",
        "R_old_drop_vs_A",
        "new_task_success",
        "forward_transfer",
        "forward_transfer_E",
        "forward_transfer_E_early",
        "backward_transfer",
        "backward_transfer_AD",
        "cumulative_feedback",
        "mean_active_rings",
        "final_active_rings",
        "peak_active_rings",
        "mean_active_slots",
        "final_active_slots",
        "total_runtime_bytes",
        "added_capacity_bytes",
        "added_params",
        "gain_per_added_capacity",
        "noise_false_growth_rate",
        "nominal_action_max_diff",
        "nominal_false_route_rate",
        "D_revisit_new_growth_count",
        "D_revisit_wake_rate",
        "mid_episode_switch_success",
    )
    arms_summary: Dict[str, Dict[str, Any]] = {}
    new_ps: Dict[str, Dict[str, float]] = {}
    rold_ps: Dict[str, Dict[str, float]] = {}
    drop_ps: Dict[str, Dict[str, float]] = {}
    sw_ps: Dict[str, Dict[str, float]] = {}

    for aname in arm_names:
        arms_summary[aname] = {}
        for mk in metric_keys:
            ps = {str(s): _safe_float(seed_records[s]["arms"][aname].get(mk, 0.0)) for s in seeds}
            arms_summary[aname][mk] = _summarize_scalar_per_seed(ps)
        new_ps[aname] = arms_summary[aname]["new_task_success"]["per_seed"]
        rold_ps[aname] = arms_summary[aname]["R_old"]["per_seed"]
        drop_ps[aname] = arms_summary[aname]["R_old_drop"]["per_seed"]
        sw_ps[aname] = arms_summary[aname]["mid_episode_switch_success"]["per_seed"]

    return {
        "arms": arms_summary,
        "paired_vs_baselines_new_task": _paired_vs_baselines(new_ps, "mqr_jepa_grow_autonomous", seeds),
        "paired_vs_baselines_R_old": _paired_vs_baselines(rold_ps, "mqr_jepa_grow_autonomous", seeds),
        "paired_vs_baselines_R_old_drop": _paired_vs_baselines(drop_ps, "mqr_jepa_grow_autonomous", seeds),
        "paired_vs_baselines_mid_switch": _paired_vs_baselines(sw_ps, "mqr_jepa_grow_autonomous", seeds),
    }


def _aggregate_o4(seed_records: Mapping[int, Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    arm_names = list(seed_records[seeds[0]]["arms"].keys())
    metric_keys = (
        "success_rate",
        "raw_reached_rate",
        "collision_rate",
        "memory_decision_acc",
        "mean_final_dist",
        "delay32_extrap_success",
        "delay32_memory_decision_acc",
        "step_lat_ms",
        "policy_hz",
        "eff_rank_H",
        "eff_rank_Z",
        "transmission_HZ",
        "eff_rank_m",
        "eff_rank_ring0",
        "ortho_err",
        "linear_history_decodability",
        "param_count",
        "runtime_bytes",
    )
    anti_ps: Dict[str, Dict[str, float]] = {}
    for s in seeds:
        for k, v in seed_records[s]["anti_shortcut"].items():
            anti_ps.setdefault(k, {})[str(s)] = float(v)

    arms_summary: Dict[str, Dict[str, Any]] = {}
    succ_ps: Dict[str, Dict[str, float]] = {}
    extrap_ps: Dict[str, Dict[str, float]] = {}
    effz_ps: Dict[str, Dict[str, float]] = {}
    for aname in arm_names:
        arms_summary[aname] = {}
        for mk in metric_keys:
            ps = {str(s): _safe_float(seed_records[s]["arms"][aname].get(mk, 0.0)) for s in seeds}
            arms_summary[aname][mk] = _summarize_scalar_per_seed(ps)
        succ_ps[aname] = arms_summary[aname]["success_rate"]["per_seed"]
        extrap_ps[aname] = arms_summary[aname]["delay32_extrap_success"]["per_seed"]
        effz_ps[aname] = arms_summary[aname]["eff_rank_Z"]["per_seed"]

    return {
        "anti_shortcut": {k: _summarize_scalar_per_seed(v) for k, v in anti_ps.items()},
        "peak_vram_mb_max": max(_safe_float(seed_records[s].get("peak_vram_mb", 0.0)) for s in seeds),
        "arms": arms_summary,
        "paired_vs_baselines_success": _paired_vs_baselines(succ_ps, "mqr_jepa_grow_rgb_sadl", seeds),
        "paired_vs_baselines_delay32": _paired_vs_baselines(extrap_ps, "mqr_jepa_grow_rgb_sadl", seeds),
        "paired_vs_baselines_eff_rank_Z": _paired_vs_baselines(effz_ps, "mqr_jepa_grow_rgb_sadl", seeds),
    }


# ---------------------------------------------------------------------------
# Main Driver & CLI
# ---------------------------------------------------------------------------


def _parse_pillars(raw: str) -> List[str]:
    if raw.strip().lower() == "all":
        return ["O1", "O2", "O3", "O4"]
    valid = {"O1", "O2", "O3", "O4"}
    out = []
    for tok in raw.split(","):
        t = tok.strip().upper()
        if t:
            if t not in valid:
                raise ValueError(f"Unknown pillar {t!r}; expected subset of {sorted(valid)} or 'all'")
            if t not in out:
                out.append(t)
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Phase 4 Official-Aligned Head-to-Head SOTA Showdown (16-Seed Protocol)"
    )
    ap.add_argument("--split", choices=("dev", "holdout", "wave2", "fresh"), default="wave2")
    ap.add_argument(
        "--allow-oneshot-fresh",
        action="store_true",
        help="Required interlock for sealed 16-seed fresh split (9901..9931).",
    )
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed dev verification smoke run.")
    ap.add_argument("--pillars", default="all", help="Comma-separated subset of O1,O2,O3,O4 or 'all'.")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional seed override (disallowed on fresh).")
    ap.add_argument("--code-dir", default=None, help="Zero-TOCTOU mqr.jepa code directory binding.")
    ap.add_argument("--workers", type=int, default=8, help="Parallel single-thread CPU workers for O1/O2/O3.")
    ap.add_argument("--gpus", default="0,2", help="Physical GPU ids for isolated O4 subprocesses (or 'cpu').")
    ap.add_argument("--workers-per-gpu", type=int, default=2, help="Concurrent isolated O4 workers per physical GPU.")
    ap.add_argument("--checkpoint-dir", default=None, help="Directory for atomic per-(pillar,seed) checkpoints.")
    ap.add_argument("--out", default=None, help="Output aggregated JSON path.")
    # Internal isolated GPU subtask flags
    ap.add_argument("--_subtask", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_seed", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    # Internal isolated single-GPU child process entrypoint
    if args._subtask == "o4_seed":
        bind_jepa_code_dir(args.code_dir)
        import torch

        dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        res = run_pillar_o4_seed(int(args._seed), ShowdownBudget.for_mode(smoke=bool(args.smoke)), device=dev_str)
        _atomic_write_json(Path(args._out), res)
        return

    if args.split == "fresh" and not args.allow_oneshot_fresh:
        raise SystemExit(
            "BLOCKED: --split fresh (16 seeds 9901..9931) is strictly ONE-SHOT! "
            "Pass --allow-oneshot-fresh ONLY when running the final locked Phase 4 showdown."
        )
    if args.split == "fresh" and (args.smoke or args.seeds):
        raise SystemExit("BLOCKED: --smoke and --seeds overrides are forbidden on --split fresh.")

    pillars = _parse_pillars(args.pillars)
    if args.smoke:
        seeds = [9401, 9403]
        split_tag = "smoke"
    elif args.seeds:
        seeds = [int(s) for s in args.seeds]
        split_tag = f"{args.split}_custom"
    elif args.split == "wave2":
        seeds = list(WAVE2_SHOWDOWN_SEEDS)
        split_tag = "wave2"
    else:
        seeds = list(SPLIT_SEEDS[args.split])
        split_tag = args.split
    assert_no_retired_seeds(seeds)

    budget = ShowdownBudget.for_mode(smoke=bool(args.smoke))
    ckpt_dir = Path(
        args.checkpoint_dir
        or (REPO_ROOT / "analysis" / "results" / "mqr_jepa_v4" / f"checkpoints_official_showdown_{split_tag}")
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if args.out:
        out_path = Path(args.out)
    elif args.split in ("fresh", "wave2"):
        out_path = REPO_ROOT / "analysis" / "results" / "mqr_jepa_v4" / "official_showdown_v4.json"
    else:
        out_path = REPO_ROOT / "analysis" / "results" / "mqr_jepa_v4" / f"official_showdown_v4_{split_tag}.json"

    bound_dir = bind_jepa_code_dir(args.code_dir)
    t_all = time.perf_counter()
    print(
        f"[v4-official-showdown] split={split_tag} seeds={seeds} (N={len(seeds)}) "
        f"pillars={pillars} workers={args.workers} gpus={args.gpus} ckpt_dir={ckpt_dir}",
        flush=True,
    )

    pillar_results: Dict[str, Any] = {}

    # Execute CPU Pillars O1, O2, O3 with atomic per-seed checkpointing
    cpu_dispatch = {
        "O1": (_run_o1_worker, _aggregate_o1),
        "O2": (_run_o2_worker, _aggregate_o2),
        "O3": (_run_o3_worker, _aggregate_o3),
    }
    for pil in pillars:
        if pil not in cpu_dispatch:
            continue
        worker_fn, agg_fn = cpu_dispatch[pil]
        t_p = time.perf_counter()
        tasks = [
            (s, bool(args.smoke), bound_dir, str(ckpt_dir / f"{pil}_seed_{s}.json"))
            for s in seeds
        ]
        n_w = max(1, min(int(args.workers), len(tasks)))
        print(f"[v4-official-showdown] Launching Pillar {pil} ({len(tasks)} seeds, {n_w} CPU workers)...", flush=True)
        if n_w == 1:
            for item in tasks:
                worker_fn(item)
                print(f"  [{pil}] seed {item[0]} done", flush=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
                futs = {ex.submit(worker_fn, item): item[0] for item in tasks}
                for fut in concurrent.futures.as_completed(futs):
                    s_done = futs[fut]
                    fut.result()
                    print(f"  [{pil}] seed {s_done} done", flush=True)

        seed_recs = {s: _load_json_if_valid(ckpt_dir / f"{pil}_seed_{s}.json") for s in seeds}
        assert all(v is not None for v in seed_recs.values()), f"Missing checkpoint(s) for {pil}"
        pillar_results[pil] = agg_fn(seed_recs, seeds)  # type: ignore[arg-type]
        pillar_results[pil]["wall_elapsed_s"] = float(time.perf_counter() - t_p)
        print(f"[v4-official-showdown] Pillar {pil} COMPLETE ({pillar_results[pil]['wall_elapsed_s']:.1f}s)", flush=True)

    # Execute Pillar O4 (RGB+Proprio) in isolated single-GPU CUDA_VISIBLE_DEVICES subprocesses
    if "O4" in pillars:
        t_p = time.perf_counter()
        gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
        if not gpu_list or gpu_list == ["cpu"]:
            gpu_list = [""]
        max_conc = max(1, len(gpu_list) * max(1, int(args.workers_per_gpu)))
        print(
            f"[v4-official-showdown] Launching Pillar O4 ({len(seeds)} seeds, gpus={gpu_list}, conc={max_conc})...",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_conc) as ex:
            futs = {}
            for i, s in enumerate(seeds):
                phys_g = gpu_list[i % len(gpu_list)]
                ck = ckpt_dir / f"O4_seed_{s}.json"
                futs[
                    ex.submit(
                        _launch_isolated_o4_subtask,
                        s,
                        smoke=bool(args.smoke),
                        code_dir=bound_dir,
                        ckpt_path=ck,
                        phys_gpu=phys_g,
                    )
                ] = (s, phys_g)
            for fut in concurrent.futures.as_completed(futs):
                s_done, pg = futs[fut]
                fut.result()
                print(f"  [O4] seed {s_done} (gpu={pg or 'cpu'}) done", flush=True)

        seed_recs_o4 = {s: _load_json_if_valid(ckpt_dir / f"O4_seed_{s}.json") for s in seeds}
        assert all(v is not None for v in seed_recs_o4.values()), "Missing checkpoint(s) for O4"
        pillar_results["O4"] = _aggregate_o4(seed_recs_o4, seeds)  # type: ignore[arg-type]
        pillar_results["O4"]["wall_elapsed_s"] = float(time.perf_counter() - t_p)
        print(f"[v4-official-showdown] Pillar O4 COMPLETE ({pillar_results['O4']['wall_elapsed_s']:.1f}s)", flush=True)

    # Also include any other fully-completed pillars present in ckpt_dir (enables safe parallel O1/O2 + O4 + O3 merges)
    agg_map = {"O1": _aggregate_o1, "O2": _aggregate_o2, "O3": _aggregate_o3, "O4": _aggregate_o4}
    for pil in ("O1", "O2", "O3", "O4"):
        if pil in pillar_results:
            continue
        recs = {s: _load_json_if_valid(ckpt_dir / f"{pil}_seed_{s}.json") for s in seeds}
        if all(v is not None for v in recs.values()):
            pillar_results[pil] = agg_map[pil](recs, seeds)  # type: ignore[arg-type]

    # Record cryptographic provenance of Phase 4 modules
    mod_dir = Path(bound_dir) if bound_dir else (REPO_ROOT / "mqr" / "jepa")
    module_hashes = {}
    for stem in (
        "official_baselines",
        "grow_world_model",
        "grow_online",
        "grow_admission",
        "contact_benchmark_v4",
        "continual_stream_v4",
        "continual_v4",
        "calibration_v4",
    ):
        mp = mod_dir / f"{stem}.py"
        if mp.is_file():
            module_hashes[stem] = _sha256_file(mp)

    report: Dict[str, Any] = {
        "schema_version": "mqr_jepa_v4_official_showdown_v1",
        "split": split_tag,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "pillars_executed": sorted(pillar_results.keys()),
        "budget": budget.__dict__,
        "code_dir": str(mod_dir),
        "module_sha256": module_hashes,
        "total_wall_elapsed_s": float(time.perf_counter() - t_all),
        "pillars": pillar_results,
    }
    _atomic_write_json(out_path, report)
    print(f"[v4-official-showdown] SAVED -> {out_path} ({report['total_wall_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
