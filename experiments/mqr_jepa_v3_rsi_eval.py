"""Phase 3 (Route 1) Hard Visual RGB, 3D Gripper Arm, Contact-LoRA & Reacher-v3 RSI Evaluator.

Evaluates Phase 3 Route 1 modules (``visual_zero.py``, ``zero_fusion_v3.py``,
``contact_lora.py``, ``zero_adapt_v3.py``) across real MuJoCo 3.3.7 offscreen ``64x64x3``
RGB occlusion, 3D articulated 4/5-DoF gripper manipulation, non-affine contact transfer
(``heavy_rubber``, ``slippery_ice``, ``biased_asymmetric`` with ``F_old < 2%`` and
``< 500 ms`` adaptation), and the fixed ``Reacher-v2`` Markov base under ``dual-swarm-rsi``
v1.4 governance:

- **Zero-TOCTOU Cryptographic Code Binding**:
  ``--code-dir`` re-binds ``mqr.jepa.__path__`` in both the main process and every ``spawn``
  worker BEFORE importing any ``mqr.jepa.*`` module, guaranteeing that the exact directory
  hashed by ``bootstrap_dual_swarm.py hash-tree`` is evaluated.
- **Strictly Disjoint Splits & IRONCLAD ONE-SHOT FRESH GUARD**:
  - ``dev``:     4 seeds ``[9101, 9103, 9105, 9107]``
  - ``holdout``: 6 seeds ``[9201, 9203, 9205, 9207, 9209, 9211]``
  - ``fresh``:   8 seeds ``[9301, 9303, 9305, 9307, 9309, 9311, 9313, 9315]``
    Running ``--split fresh`` requires explicit ``--allow-oneshot-fresh`` and MUST ONLY be
    invoked ONCE at final RSI v3 HEAD lock!
- **100% Bit-Exact Seeding (Lesson #68)**:
  Every model factory & trainer seeds ``torch.manual_seed`` + ``np.random.seed`` (+ CUDA seed)
  BEFORE instantiating any ``nn.Module``.
- **12 Non-Saturated Route 1 Robotics Families (4 Pillars x N Seeds) + 4 Deterministic Anchors**:
  1. Pillar 1 (Direct ``64x64x3`` Visual RGB Occlusion + Pixel SADL + CNN/Tiny-ViT): 4 families
  2. Pillar 2 (3D Articulated 4/5-DoF Gripper Arm Reach/Push/PickPlace + Shifts): 3 families
  3. Pillar 3 (Strong Non-Affine Contact LoRA + ``K=0`` Residual + ``<500ms`` v3 + Bank): 3 families
  4. Pillar 4 (Fixed ``Reacher-v2`` Base & Transfer + ``TwoRoom-v2 PO`` Zero-Regression): 2 families
- **Exact Seed-Clustered Statistics**:
  Computes exact ``2^N`` seed-clustered sign-flip permutation p-values, 95% seed bootstrap
  CIs, and Holm-Bonferroni per-pillar & per-family adjusted p-values.

Environment requirement for headless EGL RGB rendering:
  ``LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 MUJOCO_GL=egl LP_NUM_THREADS=2 OMP_NUM_THREADS=1``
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
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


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


def _worker_init(code_dir: Optional[str]) -> None:
    torch.set_num_threads(1)
    if code_dir:
        bind_jepa_code_dir(code_dir)


def _worker_init_visual(code_dir: Optional[str], lp_threads: int = 4) -> None:
    os.environ["LP_NUM_THREADS"] = str(int(lp_threads))
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if code_dir:
        bind_jepa_code_dir(code_dir)


# ---------------------------------------------------------------------------
# Split Definitions & Route 1 Family Registry
# ---------------------------------------------------------------------------

SPLIT_SEEDS: Dict[str, List[int]] = {
    "dev": [9101, 9103, 9105, 9107],
    "holdout": [9201, 9203, 9205, 9207, 9209, 9211],
    "fresh": [9301, 9303, 9305, 9307, 9309, 9311, 9313, 9315],
}

ANCHOR_CASES: Tuple[str, ...] = (
    "anchor_v3_visual_rgb_sadl_ortho",
    "anchor_v3_arm3d_lift_dedup_saturation",
    "anchor_v3_fast_adapt_500ms_and_k0_clean",
    "anchor_v3_contact_anchor_guard_and_blindness",
)

PILLAR_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "visual_rgb_occlusion": (
        "vis_pushcube_rgb_cnn_L16_48",
        "vis_arm3d_reach_rgb_cnn_L16_48",
        "vis_arm3d_reach_rgb_vit_L16",
        "vis_arm3d_pickplace_rgb_cnn_L16",
    ),
    "arm3d_manipulation": (
        "arm3d_base_reach_push_pick",
        "arm3d_push_contact_adapt",
        "arm3d_pickplace_shift_adapt",
    ),
    "contact_lora_fast_adapt": (
        "contact_pushcube_lora_k4",
        "contact_pushcube_k0_residual",
        "contact_pushcube_fast_v3_and_bank",
    ),
    "reacher_fix_and_po_guard": (
        "reacher_v3_base_and_transfer",
        "tworoom_v3_po_zero_reg",
    ),
}

ALL_FAMILIES: Tuple[str, ...] = tuple(
    fam for fams in PILLAR_FAMILIES.values() for fam in fams
)


# ---------------------------------------------------------------------------
# Strict Shared-Recipe Model Builders, Scrubbers & Exploratory Samplers
# ---------------------------------------------------------------------------


def _build_parity_v3_model_kwargs(
    obs_dim: int,
    action_dim: int,
    seed: int,
) -> Tuple[Any, torch.nn.Module, torch.nn.Module]:
    """Deterministically seed BEFORE building shared encoder/projector + ``MQRJEPAZeroV3Config``."""
    from mqr.jepa.sota_baselines_v2 import SharedBackboneConfig, build_shared_encoder_projector
    from mqr.jepa.zero_fusion_v3 import MQRJEPAZeroV3Config

    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))
    recipe = SharedBackboneConfig(obs_dim=int(obs_dim), action_dim=int(action_dim))
    enc, proj = build_shared_encoder_projector(recipe)
    cfg = MQRJEPAZeroV3Config.from_shared_recipe(recipe)
    return cfg, enc, proj


def _scrub_expert_labels(episodes: Sequence[Any]) -> List[Any]:
    """Overwrite ALL expert actions/next-obs with ``NaN`` to structurally enforce ``K_expert=0``."""
    out: List[Any] = []
    for ep in episodes:
        c = copy.deepcopy(ep)
        for attr in ("first_action_target", "next_obs_target", "nav_actions", "nav_obs"):
            val = getattr(c, attr, None)
            if isinstance(val, np.ndarray):
                setattr(c, attr, np.full_like(val, np.nan, dtype=np.float32))
        out.append(c)
    return out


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


def _collect_exploratory_arm3d(task: str, seed: int, n_resets: int = 24, horizon: int = 16) -> Dict[str, np.ndarray]:
    from mqr.jepa.mujoco_arm3d import Arm3DConfig, Arm3DEnv, arm3d_analytical_ik

    cfg = Arm3DConfig(task=task)
    env = Arm3DEnv(cfg)
    rng = np.random.default_rng(int(seed))
    obs_l, act_l, next_l = [], [], []
    for _ in range(n_resets):
        s_xyz = (float(rng.uniform(-0.12, 0.12)), float(rng.uniform(0.00, 0.10)), float(rng.uniform(0.06, 0.16)))
        g_xyz = np.array([float(rng.uniform(-0.16, 0.16)), float(rng.uniform(0.00, 0.14)), 0.08], dtype=np.float32)
        c_xy = (float(rng.uniform(-0.08, 0.08)), float(rng.uniform(0.00, 0.08)))
        o = env.reset(arm_qpos=arm3d_analytical_ik(s_xyz), cube_xy=c_xy, goal_xyz=g_xyz)
        for _ in range(horizon):
            a = rng.uniform(-0.85, 0.85, size=cfg.action_dim).astype(np.float32)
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


def _eval_adapter_any(adapter: Any, env: Any, eval_eps: Sequence[Any]) -> Dict[str, float]:
    """Evaluate any ``ZeroExpertDynamicsAdapter`` or ``AnchorProtectedContactLoRA`` in closed loop."""
    succs, colls, lifts, dists = [], [], [], []
    for ep in eval_eps:
        obs_seq = getattr(ep, "obs_seq", None)
        hist_a = getattr(ep, "hist_actions", None)
        pre_obs = obs_seq if (obs_seq is not None and len(obs_seq) > 1) else None
        pre_act = hist_a if (pre_obs is not None and hist_a is not None and len(hist_a) > 0) else None
        pol = adapter.make_closed_loop_policy(ep.goal_obs, pre_obs_seq=pre_obs, pre_act_seq=pre_act)
        res = env.rollout_policy(ep, pol)
        coll = bool(res.get("contact_violation", res.get("collided", False)))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        succs.append(float(ok))
        colls.append(float(coll))
        lifts.append(float(res.get("lifted", False)))
        dists.append(float(res.get("final_dist", 0.0)))
    return {
        "success_rate": float(np.mean(succs)) if succs else 0.0,
        "collision_rate": float(np.mean(colls)) if colls else 0.0,
        "lifted_rate": float(np.mean(lifts)) if lifts else 0.0,
        "final_dist": float(np.mean(dists)) if dists else 0.0,
    }


# ---------------------------------------------------------------------------
# Content-Addressed Deterministic Visual Dataset Cache (Locked Benchmark Only!)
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
    from mqr.jepa.visual_benchmark_v3 import (
        VisualBenchmarkV3Config,
        audit_visual_integrity,
        generate_visual_v3_dataset,
    )

    key = f"{digest}_{domain}_s{seed}_tr{n_train}_ev{n_eval}_L48{int(include_L48)}.pkl"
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
    tr = generate_visual_v3_dataset(seed * 1000 + dom_off + 1, n_train, cfg16)
    ev16 = generate_visual_v3_dataset(seed * 1000 + dom_off + 2, n_eval, cfg16)
    audit_visual_integrity(tr, ev16, require_unique_paths=True)
    bundle: Dict[str, Any] = {"tr": tr, "ev16": ev16}
    if include_L48:
        cfg48 = VisualBenchmarkV3Config(domain=domain, delay=48, t_vis=4, task_id=0)
        ev48 = generate_visual_v3_dataset(seed * 1000 + dom_off + 3, n_eval, cfg48)
        audit_visual_integrity(tr, ev48, require_unique_paths=True)
        bundle["ev48"] = ev48

    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(f".tmp.{os.getpid()}")
        with tmp.open("wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, cpath)
    return bundle


def _prebuild_visual_cache_worker(args: Tuple[str, str, str, int, int, int, bool]) -> str:
    cache_dir, digest, domain, seed, n_train, n_eval, inc48 = args
    _load_or_generate_visual_bundle(cache_dir, digest, domain, seed, n_train, n_eval, inc48)
    return f"{domain}@{seed}"


# ---------------------------------------------------------------------------
# 4 Strict Deterministic Route 1 Structural Anchors
# ---------------------------------------------------------------------------


def run_deterministic_anchors(
    visual_device: str = "cuda:0",
    visual_cache_dir: Optional[str] = ".rsi_workspace_v3/_visual_dataset_cache",
    cache_digest: str = "live",
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Verify RGB+curtain+SADL+fp64 ortho, 3D lift+dedup+Pixel-saturation, <500ms+K0 clean, and anchor-guard+blindness."""
    from mqr.jepa.benchmark_v2 import PUSHCUBE_V2_SHIFTS, PushCubeV2Config, PushCubeV2Env, generate_pushcube_v2_dataset
    from mqr.jepa.contact_lora import adapt_contact_lora, adapt_contact_zero_expert, extract_nominal_anchors
    from mqr.jepa.mujoco_arm3d import (
        ARM3D_CUBE_HALF,
        ARM3D_SHIFTS,
        Arm3DConfig,
        Arm3DEnv,
        audit_arm3d_integrity,
        generate_arm3d_dataset,
    )
    from mqr.jepa.sota_baselines_v2 import count_parameters
    from mqr.jepa.visual_benchmark_v3 import (
        RGBA_BLUE,
        RGBA_CYAN,
        RGBA_GOLD,
        RGBA_NEUTRAL,
        VisualBenchmarkV3Config,
        audit_visual_integrity,
        eval_pixel_lookup_baseline,
        generate_visual_v3_dataset,
        make_visual_v3_env,
    )
    from mqr.jepa.visual_zero import VisualMQRJEPAZeroWorldModel, VisualSharedConfig, build_visual_encoder_projector
    from mqr.jepa.zero_adapt_v3 import (
        adapt_fewshot_v3,
        adapt_zero_expert_v3,
        collect_unlabeled_target_rollouts_v3,
    )
    from mqr.jepa.zero_continual import SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion_v3 import MQRJEPAZeroV3WorldModel

    scores: Dict[str, float] = {}
    details: Dict[str, Any] = {}

    # 1) Real RGB Render, Exact 0px Closed-Curtain Occlusion, Dual-Ring fp64 Ortho & Causality Parity
    curtain_leaks: Dict[str, int] = {}
    rgb_stds: Dict[str, float] = {}
    for dom in ("pushcube_rgb", "arm3d_reach_rgb"):
        vcfg = VisualBenchmarkV3Config(domain=dom, delay=16)
        venv = make_visual_v3_env(vcfg)
        venv.reset(regime=1)
        venv.set_visual_state(
            pad_l_rgba=RGBA_GOLD, pad_r_rgba=RGBA_BLUE, lamp_rgba=RGBA_CYAN,
            curtain_closed=1.0, bar_rgba=RGBA_NEUTRAL,
        )
        img_a = venv.render_rgb()
        venv.set_visual_state(
            pad_l_rgba=RGBA_BLUE, pad_r_rgba=RGBA_GOLD, lamp_rgba=RGBA_CYAN,
            curtain_closed=1.0, bar_rgba=RGBA_NEUTRAL,
        )
        img_b = venv.render_rgb()
        venv._close_renderer()
        curtain_leaks[dom] = int(np.any(img_a != img_b, axis=-1).sum())
        rgb_stds[dom] = float(img_a.astype(np.float32).std())

    vdev = torch.device(visual_device if (visual_device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    vc_cnn = VisualSharedConfig(backbone="cnn", proprio_dim=17, action_dim=4, use_sadl=True)
    enc_c, proj_c = build_visual_encoder_projector(vc_cnn, seed=99001)
    vm_cnn = VisualMQRJEPAZeroWorldModel(vc_cnn, encoder=enc_c, projector=proj_c).to(vdev).eval()
    vc_vit = VisualSharedConfig(backbone="vit", proprio_dim=17, action_dim=4, use_sadl=True)
    enc_v, proj_v = build_visual_encoder_projector(vc_vit, seed=99002)
    vm_vit = VisualMQRJEPAZeroWorldModel(vc_vit, encoder=enc_v, projector=proj_v).to(vdev).eval()
    o_cnn = vm_cnn.orthogonality_error()
    o_vit = vm_vit.orthogonality_error()

    # Live-vs-sequence causality parity on visual CNN
    torch.manual_seed(99003)
    rgb_t = torch.randint(0, 256, (1, 6, 64, 64, 3), dtype=torch.uint8)
    prop_t = torch.randn(1, 6, 17)
    act_t = torch.randn(1, 6, 4).clamp(-1.0, 1.0)
    with torch.no_grad():
        seq_o = vm_cnn.forward_sequence(rgb_t, prop_t, act_t.to(vdev))
        st = vm_cnn.reset_episode_memory(1, device=vdev)
        hm_l = []
        zeros_a = torch.zeros(1, 4, device=vdev)
        for t in range(6):
            pa = zeros_a if t == 0 else act_t[:, t - 1].to(vdev)
            _, _, st, _ = vm_cnn.step_online_rings(rgb_t[:, t], prop_t[:, t].to(vdev), pa, st)
            hm_l.append(st.h_mem)
        vis_live_seq_err = float((torch.stack(hm_l, dim=1) - seq_o["h_mem_seq"]).abs().max().item())

    # MQRJEPAZeroV3WorldModel fp64 ortho & <= 32k param parity
    mcfg13, enc13, proj13 = _build_parity_v3_model_kwargs(13, 2, seed=99004)
    m_v3 = MQRJEPAZeroV3WorldModel(mcfg13, encoder=enc13, projector=proj13).eval()
    o_v3 = m_v3.orthogonality_error()
    p_v3 = count_parameters(m_v3)

    a1_ok = (
        all(v == 0 for v in curtain_leaks.values())
        and all(v > 15.0 for v in rgb_stds.values())
        and o_cnn["max_ortho_err"] < 1e-12
        and o_vit["max_ortho_err"] < 1e-12
        and o_v3["max_ortho_err"] < 1e-12
        and vis_live_seq_err < 5e-5
        and p_v3 <= 32000
    )
    scores["anchor_v3_visual_rgb_sadl_ortho"] = 1.0 if a1_ok else 0.0
    details["anchor_v3_visual_rgb_sadl_ortho"] = {
        "curtain_leaks": curtain_leaks,
        "rgb_stds": rgb_stds,
        "cnn_ortho": o_cnn["max_ortho_err"],
        "vit_ortho": o_vit["max_ortho_err"],
        "v3_ortho": o_v3["max_ortho_err"],
        "vis_live_seq_err": vis_live_seq_err,
        "v3_params_obs13": p_v3,
        "passed": a1_ok,
    }

    # 2) Real 3D Gripper Lift Contact + Dedup + Pixel Peak/EMA <= 0.55 Saturation Gate
    pp_cfg = Arm3DConfig(task="pick_place")
    pp_tr = generate_arm3d_dataset(99101, 12, pp_cfg)
    pp_ev = generate_arm3d_dataset(99102, 8, pp_cfg)
    audit_arm3d_integrity(pp_tr, pp_ev, require_unique_paths=True)
    pp_lift_rate = float(np.mean([e.meta["expert_lifted"] for e in pp_tr + pp_ev]))
    pp_max_z = float(np.mean([e.meta["expert_max_cube_z"] for e in pp_tr + pp_ev]))

    sat_stats: Dict[str, Any] = {}
    sat_ok = True
    reg_rates: List[float] = []
    for d_idx, dom in enumerate(("pushcube_rgb", "arm3d_reach_rgb")):
        vcfg = VisualBenchmarkV3Config(domain=dom, delay=16)
        venv = make_visual_v3_env(vcfg)
        anc_key = f"{cache_digest}_anchor_sat_{dom}_n32.pkl"
        anc_path = (Path(visual_cache_dir) / anc_key) if visual_cache_dir else None
        if anc_path is not None and anc_path.is_file():
            with anc_path.open("rb") as f:
                vtr, vev = pickle.load(f)
        else:
            vtr = generate_visual_v3_dataset(99110 + d_idx * 2, 32, vcfg)
            vev = generate_visual_v3_dataset(99111 + d_idx * 2, 32, vcfg)
            if anc_path is not None:
                anc_path.parent.mkdir(parents=True, exist_ok=True)
                with anc_path.open("wb") as f:
                    pickle.dump((vtr, vev), f, protocol=pickle.HIGHEST_PROTOCOL)
        audit_visual_integrity(vtr, vev, require_unique_paths=True)
        pk = eval_pixel_lookup_baseline(venv, vtr, vev, feature_kind="peak", run_closed_loop=True)
        em = eval_pixel_lookup_baseline(venv, vtr, vev, feature_kind="ema_latch", run_closed_loop=True)
        venv._close_renderer()
        sat_stats[dom] = {"peak": pk, "ema": em}
        reg_rates.extend([float(pk["regime_match_rate"]), float(em["regime_match_rate"])])
        if max(float(pk["success_rate"]), float(em["success_rate"])) > 0.55:
            sat_ok = False
        if max(float(pk["regime_match_rate"]), float(em["regime_match_rate"])) > 0.625:
            sat_ok = False
    if float(np.mean(reg_rates)) > 0.58:
        sat_ok = False

    a2_ok = (pp_lift_rate >= 0.90) and (pp_max_z >= ARM3D_CUBE_HALF + 0.04) and sat_ok
    scores["anchor_v3_arm3d_lift_dedup_saturation"] = 1.0 if a2_ok else 0.0
    details["anchor_v3_arm3d_lift_dedup_saturation"] = {
        "pickplace_lift_rate": pp_lift_rate,
        "pickplace_mean_max_z": pp_max_z,
        "pixel_saturation": sat_stats,
        "passed": a2_ok,
    }

    # 3) < 500 ms CPU Wall-Clock Adaptation across K=0,4,16 (PushCube 2D & Arm3D-Push 4D) + NaN-Scrubbed K=0 Clean
    mcfg_p, enc_p, proj_p = _build_parity_v3_model_kwargs(PushCubeV2Config().obs_dim, 2, seed=99201)
    mp = MQRJEPAZeroV3WorldModel(mcfg_p, encoder=enc_p, projector=proj_p).eval()
    before_p = [p.detach().clone() for p in mp.parameters()]
    pc_nom = generate_pushcube_v2_dataset(99202, 12, PushCubeV2Config(mode="markov"))
    pc_hr_cfg = PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS["heavy_rubber"])
    pc_hr_env = PushCubeV2Env(pc_hr_cfg)
    pc_hr_16 = generate_pushcube_v2_dataset(99203, 16, pc_hr_cfg)

    unlab_pc = collect_unlabeled_target_rollouts_v3(mp, pc_hr_env, _scrub_expert_labels(pc_hr_16[:6]), seed=99204)
    ad_pc_k0 = adapt_zero_expert_v3(mp, unlab_pc, seed=99205)
    ad_pc_k4 = adapt_fewshot_v3(mp, pc_hr_16[:4], seed=99206)
    ad_pc_k16 = adapt_fewshot_v3(mp, pc_hr_16, seed=99207)
    anc_pc = extract_nominal_anchors(mp, pc_nom, seed=99208)
    ad_cl_k0 = adapt_contact_zero_expert(mp, unlab_pc, anc_pc, seed=99209)

    a3_cfg = Arm3DConfig(task="push", **ARM3D_SHIFTS["heavy_rubber"])
    a3_env = Arm3DEnv(a3_cfg)
    a3_16 = generate_arm3d_dataset(99210, 16, a3_cfg)
    mcfg_a, enc_a, proj_a = _build_parity_v3_model_kwargs(a3_cfg.obs_dim, a3_cfg.action_dim, seed=99211)
    ma = MQRJEPAZeroV3WorldModel(mcfg_a, encoder=enc_a, projector=proj_a).eval()
    unlab_a3 = collect_unlabeled_target_rollouts_v3(ma, a3_env, _scrub_expert_labels(a3_16[:4]), seed=99212)
    ad_a3_k0 = adapt_zero_expert_v3(ma, unlab_a3, seed=99213)
    ad_a3_k16 = adapt_fewshot_v3(ma, a3_16, seed=99214)

    ms_map = {
        "pushcube_k0": float(ad_pc_k0.diagnostics()["adapt_ms"]),
        "pushcube_k4": float(ad_pc_k4.diagnostics()["adapt_ms"]),
        "pushcube_k16": float(ad_pc_k16.diagnostics()["adapt_ms"]),
        "arm3d_push_k0": float(ad_a3_k0.diagnostics()["adapt_ms"]),
        "arm3d_push_k16": float(ad_a3_k16.diagnostics()["adapt_ms"]),
    }
    max_pdiff = max(float((p0 - p1).abs().max().item()) for p0, p1 in zip(before_p, mp.parameters()))
    finite_ok = bool(
        torch.isfinite(ad_pc_k0.m_mat).all()
        and torch.isfinite(ad_pc_k0.d_vec).all()
        and torch.isfinite(ad_a3_k0.m_mat).all()
        and np.isfinite(float(ad_cl_k0.diagnostics()["adapt_ms"]))
    )
    a3_ok = (max(ms_map.values()) < 500.0) and (max_pdiff < 1e-9) and finite_ok
    scores["anchor_v3_fast_adapt_500ms_and_k0_clean"] = 1.0 if a3_ok else 0.0
    details["anchor_v3_fast_adapt_500ms_and_k0_clean"] = {
        "adapt_ms": ms_map,
        "max_backbone_diff": max_pdiff,
        "k0_nan_scrubbed_finite": finite_ok,
        "passed": a3_ok,
    }

    # 4) Contact-LoRA Halfspace Anchor-Ball Protection + <=128p Export + Task-ID-Free Blindness
    cl_pc = adapt_contact_lora(mp, pc_hr_16[:4], anc_pc, seed=99301)
    anc_dev_pc = float(cl_pc.diagnostics()["final_anchor_max_dev"])
    comp_pc = cl_pc.to_compact_adapter("heavy_rubber")

    mcfg_pp, enc_pp, proj_pp = _build_parity_v3_model_kwargs(pp_cfg.obs_dim, pp_cfg.action_dim, seed=99302)
    mpp = MQRJEPAZeroV3WorldModel(mcfg_pp, encoder=enc_pp, projector=proj_pp).eval()
    anc_pp = extract_nominal_anchors(mpp, pp_tr[:8], seed=99303)
    pp_sh_cfg = Arm3DConfig(task="pick_place", **ARM3D_SHIFTS["heavy_cube_3x"])
    pp_sh_4 = generate_arm3d_dataset(99304, 4, pp_sh_cfg)
    cl_pp = adapt_contact_lora(mpp, pp_sh_4, anc_pp, seed=99305)
    comp_pp = cl_pp.to_compact_adapter("heavy_cube_3x")
    anc_dev_pp = float(cl_pp.diagnostics()["final_anchor_max_dev"])

    bank = SurpriseRoutedContinualBank(mp)
    bank.calibrate_nominal_surprise(pc_nom[:8])
    bank.register_adapter("heavy_rubber", comp_pc)
    pc_nom_env = PushCubeV2Env(PushCubeV2Config(mode="markov"))
    r_nom = bank.rollout_task_id_free(pc_nom_env, pc_nom[0], true_regime="nominal", seed=77)
    r_sh = bank.rollout_task_id_free(pc_nom_env, pc_nom[0], true_regime="heavy_rubber", seed=77)
    blind_ok = (
        r_nom["routed_name"] == r_sh["routed_name"]
        and abs(r_nom["final_dist"] - r_sh["final_dist"]) < 1e-9
        and r_nom["steps"] == r_sh["steps"]
        and r_nom["surprises"] == r_sh["surprises"]
    )
    a4_ok = (
        anc_dev_pc <= 0.035
        and anc_dev_pp <= 0.035
        and comp_pc.param_count() <= 128
        and comp_pp.param_count() <= 128
        and blind_ok
    )
    scores["anchor_v3_contact_anchor_guard_and_blindness"] = 1.0 if a4_ok else 0.0
    details["anchor_v3_contact_anchor_guard_and_blindness"] = {
        "pushcube_anchor_dev": anc_dev_pc,
        "pickplace_anchor_dev": anc_dev_pp,
        "pushcube_compact_params": comp_pc.param_count(),
        "pickplace_compact_params": comp_pp.param_count(),
        "task_id_free_blind": blind_ok,
        "passed": a4_ok,
    }
    return scores, details


# ---------------------------------------------------------------------------
# CPU Parallel Per-Seed Job Workers (Pillars 2, 3, 4 — 8 Families / Seed)
# ---------------------------------------------------------------------------


def _job_arm3d_suite(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    """Pillar 2: Arm3D-Reach, Arm3D-Push (+ Contact-LoRA & K=0), Arm3D-PickPlace (+ Shifts)."""
    from mqr.jepa.contact_lora import adapt_contact_lora, extract_nominal_anchors
    from mqr.jepa.mujoco_arm3d import ARM3D_SHIFTS, Arm3DConfig, Arm3DEnv, audit_arm3d_integrity, generate_arm3d_dataset
    from mqr.jepa.zero_adapt_v3 import adapt_fewshot_v3, adapt_zero_expert_v3, collect_unlabeled_target_rollouts_v3
    from mqr.jepa.zero_continual import SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion_v3 import evaluate_zero_v3_world_model, train_zero_v3_world_model

    t0 = time.perf_counter()

    # 1) Arm3D-Reach nominal
    r_cfg = Arm3DConfig(task="reach")
    r_tr = generate_arm3d_dataset(seed * 1000 + 101, 48, r_cfg)
    r_ev = generate_arm3d_dataset(seed * 1000 + 102, 16, r_cfg)
    audit_arm3d_integrity(r_tr, r_ev, require_unique_paths=True)
    rc, re, rp = _build_parity_v3_model_kwargs(r_cfg.obs_dim, r_cfg.action_dim, seed=seed * 10 + 1)
    m_reach = train_zero_v3_world_model(
        r_tr, rc, seed=seed * 10 + 1, steps=240, batch_size=24, lr=3e-3,
        exploratory_transitions=_collect_exploratory_arm3d("reach", seed * 1000 + 103, 18, 14),
        encoder=re, projector=rp,
    )
    res_reach = evaluate_zero_v3_world_model(m_reach, Arm3DEnv(r_cfg), r_ev, seed=seed + 10)

    # 2) Arm3D-Push nominal + Contact-LoRA K=4 (standalone F_old) + v3 K=0 + Continual Bank
    p_cfg = Arm3DConfig(task="push")
    p_tr = generate_arm3d_dataset(seed * 1000 + 111, 56, p_cfg)
    p_ev = generate_arm3d_dataset(seed * 1000 + 112, 16, p_cfg)
    audit_arm3d_integrity(p_tr, p_ev, require_unique_paths=True)
    pc, pe, pp = _build_parity_v3_model_kwargs(p_cfg.obs_dim, p_cfg.action_dim, seed=seed * 10 + 2)
    m_push = train_zero_v3_world_model(
        p_tr, pc, seed=seed * 10 + 2, steps=260, batch_size=24, lr=3e-3,
        exploratory_transitions=_collect_exploratory_arm3d("push", seed * 1000 + 113, 24, 14),
        encoder=pe, projector=pp,
    )
    p_nom_env = Arm3DEnv(p_cfg)
    res_push_nom = evaluate_zero_v3_world_model(m_push, p_nom_env, p_ev, seed=seed + 20)
    anc_push = extract_nominal_anchors(m_push, p_tr[:24], seed=seed * 100 + 21)

    push_shifts = ("heavy_rubber", "mass_4x", "actuator_drift")
    push_cl_succ, push_cl_fold, push_k0_succ = [], [], []
    push_shift_det: Dict[str, Any] = {}
    bank = SurpriseRoutedContinualBank(m_push)
    bank.calibrate_nominal_surprise(p_tr[:24])
    bank_sets: Dict[str, Tuple[Any, Sequence[Any]]] = {"nominal": (Arm3DEnv(p_cfg), p_ev)}

    for idx, sname in enumerate(push_shifts):
        scfg = Arm3DConfig(task="push", **ARM3D_SHIFTS[sname])
        senv = Arm3DEnv(scfg)
        sup = generate_arm3d_dataset(seed * 1000 + 120 + idx * 2, 4, scfg)
        qry = generate_arm3d_dataset(seed * 1000 + 121 + idx * 2, 16, scfg)
        audit_arm3d_integrity(sup, qry, require_unique_paths=True)

        ad_cl = adapt_contact_lora(m_push, sup, anc_push, seed=seed * 100 + 30 + idx)
        ev_t = _eval_adapter_any(ad_cl, senv, qry)
        ev_o = _eval_adapter_any(ad_cl, Arm3DEnv(p_cfg), p_ev)
        f_old = max(0.0, float(res_push_nom["success_rate"]) - float(ev_o["success_rate"]))
        push_cl_succ.append(float(ev_t["success_rate"]))
        push_cl_fold.append(f_old)

        unlab = collect_unlabeled_target_rollouts_v3(m_push, senv, _scrub_expert_labels(sup), seed=seed * 100 + 40 + idx)
        ad_k0 = adapt_zero_expert_v3(m_push, unlab, seed=seed * 100 + 50 + idx)
        ev_k0 = _eval_adapter_any(ad_k0, senv, qry)
        push_k0_succ.append(float(ev_k0["success_rate"]))

        bank.register_adapter(sname, ad_cl.to_compact_adapter(sname))
        bank_sets[sname] = (senv, qry)
        push_shift_det[sname] = {
            "cl_target": float(ev_t["success_rate"]),
            "cl_old": float(ev_o["success_rate"]),
            "cl_f_old": f_old,
            "cl_ms": float(ad_cl.diagnostics()["adapt_ms"]),
            "k0_target": float(ev_k0["success_rate"]),
            "k0_ms": float(ad_k0.diagnostics()["adapt_ms"]),
        }

    bank_res = bank.evaluate_mixed_continual_stream(
        bank_sets, nominal_key="nominal", nominal_solo_success=float(res_push_nom["success_rate"]), seed=seed * 100 + 60
    )
    mean_cl_fold = float(np.mean(push_cl_fold))
    arm3d_push_score = (
        0.45 * float(np.mean(push_cl_succ))
        + 0.20 * float(np.mean(push_k0_succ))
        + 0.20 * max(0.0, 1.0 - 5.0 * mean_cl_fold)
        + 0.15 * (0.5 * float(bank_res["shifted_success_mean"]) + 0.5 * max(0.0, 1.0 - float(bank_res["true_task_id_free_f_old"]) - float(bank_res["old_false_activation_rate"])))
    )

    # 3) Arm3D-PickPlace nominal + heavy_cube_3x / slippery_grip / actuator_drift shifts
    pp_cfg = Arm3DConfig(task="pick_place")
    pp_tr = generate_arm3d_dataset(seed * 1000 + 141, 56, pp_cfg)
    pp_ev = generate_arm3d_dataset(seed * 1000 + 142, 16, pp_cfg)
    audit_arm3d_integrity(pp_tr, pp_ev, require_unique_paths=True)
    ppc, ppe, ppp = _build_parity_v3_model_kwargs(pp_cfg.obs_dim, pp_cfg.action_dim, seed=seed * 10 + 3)
    m_pp = train_zero_v3_world_model(
        pp_tr, ppc, seed=seed * 10 + 3, steps=260, batch_size=24, lr=3e-3,
        exploratory_transitions=_collect_exploratory_arm3d("pick_place", seed * 1000 + 143, 20, 14),
        encoder=ppe, projector=ppp,
    )
    res_pp_nom = evaluate_zero_v3_world_model(m_pp, Arm3DEnv(pp_cfg), pp_ev, seed=seed + 30)
    anc_pp = extract_nominal_anchors(m_pp, pp_tr[:24], seed=seed * 100 + 71)

    pp_shifts = ("heavy_cube_3x", "slippery_grip", "actuator_drift")
    pp_cl_succ, pp_cl_fold, pp_v3_succ = [], [], []
    pp_shift_det: Dict[str, Any] = {}
    for idx, sname in enumerate(pp_shifts):
        scfg = Arm3DConfig(task="pick_place", **ARM3D_SHIFTS[sname])
        senv = Arm3DEnv(scfg)
        sup = generate_arm3d_dataset(seed * 1000 + 150 + idx * 2, 4, scfg)
        qry = generate_arm3d_dataset(seed * 1000 + 151 + idx * 2, 16, scfg)
        audit_arm3d_integrity(sup, qry, require_unique_paths=True)

        ad_cl = adapt_contact_lora(m_pp, sup, anc_pp, seed=seed * 100 + 80 + idx)
        ev_t = _eval_adapter_any(ad_cl, senv, qry)
        ev_o = _eval_adapter_any(ad_cl, Arm3DEnv(pp_cfg), pp_ev)
        f_old = max(0.0, float(res_pp_nom["success_rate"]) - float(ev_o["success_rate"]))
        pp_cl_succ.append(float(ev_t["success_rate"]))
        pp_cl_fold.append(f_old)

        ad_v3 = adapt_fewshot_v3(m_pp, sup, seed=seed * 100 + 90 + idx)
        ev_v3 = _eval_adapter_any(ad_v3, senv, qry)
        pp_v3_succ.append(float(ev_v3["success_rate"]))

        pp_shift_det[sname] = {
            "cl_target": float(ev_t["success_rate"]),
            "cl_lifted": float(ev_t["lifted_rate"]),
            "cl_f_old": f_old,
            "cl_ms": float(ad_cl.diagnostics()["adapt_ms"]),
            "v3_target": float(ev_v3["success_rate"]),
            "v3_ms": float(ad_v3.diagnostics()["adapt_ms"]),
        }

    mean_pp_fold = float(np.mean(pp_cl_fold))
    arm3d_pp_score = (
        0.50 * float(np.mean(pp_cl_succ))
        + 0.25 * float(np.mean(pp_v3_succ))
        + 0.25 * max(0.0, 1.0 - 5.0 * mean_pp_fold)
    )
    arm3d_base_mean = float(np.mean([
        float(res_reach["success_rate"]),
        float(res_push_nom["success_rate"]),
        float(res_pp_nom["success_rate"]),
    ]))

    return (
        seed,
        {
            f"arm3d_base_reach_push_pick@{seed}": arm3d_base_mean,
            f"arm3d_push_contact_adapt@{seed}": float(arm3d_push_score),
            f"arm3d_pickplace_shift_adapt@{seed}": float(arm3d_pp_score),
        },
        {
            "arm3d_suite": {
                "reach_nom": res_reach,
                "push_nom": res_push_nom,
                "push_shifts": push_shift_det,
                "push_bank": bank_res,
                "pickplace_nom": res_pp_nom,
                "pickplace_shifts": pp_shift_det,
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


def _job_pushcube_contact_suite(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    """Pillar 3: Strong Non-Affine Contact Manipulation (heavy_rubber, slippery_ice, biased_asymmetric, F_old<2%, <500ms)."""
    from mqr.jepa.benchmark_v2 import (
        PUSHCUBE_V2_SHIFTS,
        PushCubeV2Config,
        PushCubeV2Env,
        audit_dataset_integrity,
        generate_pushcube_v2_dataset,
    )
    from mqr.jepa.contact_lora import adapt_contact_lora, adapt_contact_zero_expert, extract_nominal_anchors
    from mqr.jepa.zero_adapt_v3 import adapt_fewshot_v3, collect_unlabeled_target_rollouts_v3
    from mqr.jepa.zero_continual import SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion_v3 import evaluate_zero_v3_world_model, train_zero_v3_world_model

    t0 = time.perf_counter()
    nom_cfg = PushCubeV2Config(mode="markov")
    tr_nom = generate_pushcube_v2_dataset(seed * 1000 + 201, 112, nom_cfg)
    ev_nom = generate_pushcube_v2_dataset(seed * 1000 + 202, 20, nom_cfg)
    audit_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)
    expl = _collect_exploratory_2d("pushcube", seed * 1000 + 203)

    mcfg, enc, proj = _build_parity_v3_model_kwargs(nom_cfg.obs_dim, 2, seed=seed * 10 + 4)
    model = train_zero_v3_world_model(
        tr_nom, mcfg, seed=seed * 10 + 4, steps=300, batch_size=24, lr=3e-3,
        exploratory_transitions=expl, encoder=enc, projector=proj,
    )
    nom_solo = evaluate_zero_v3_world_model(model, PushCubeV2Env(nom_cfg), ev_nom, seed=seed + 40)
    anchors = extract_nominal_anchors(model, tr_nom[:32], seed=seed * 100 + 11)

    # 1) Standalone Anchor-Protected Contact-LoRA K=4 (heavy_rubber, biased_asymmetric, friction_2.3x)
    cl_shifts = ("heavy_rubber", "biased_asymmetric", "friction_2.3x")
    cl_succ, cl_fold = [], []
    cl_det: Dict[str, Any] = {}
    bank = SurpriseRoutedContinualBank(model)
    bank.calibrate_nominal_surprise(tr_nom[:32])
    bank_sets: Dict[str, Tuple[Any, Sequence[Any]]] = {"nominal": (PushCubeV2Env(nom_cfg), ev_nom)}

    for idx, sname in enumerate(cl_shifts):
        scfg = PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS[sname])
        senv = PushCubeV2Env(scfg)
        sup = generate_pushcube_v2_dataset(seed * 1000 + 210 + idx * 2, 4, scfg)
        qry = generate_pushcube_v2_dataset(seed * 1000 + 211 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup, qry, require_unique_paths=True)
        ad_cl = adapt_contact_lora(model, sup, anchors, seed=seed * 100 + 20 + idx)
        ev_t = _eval_adapter_any(ad_cl, senv, qry)
        ev_o = _eval_adapter_any(ad_cl, PushCubeV2Env(nom_cfg), ev_nom)
        f_old = max(0.0, float(nom_solo["success_rate"]) - float(ev_o["success_rate"]))
        cl_succ.append(float(ev_t["success_rate"]))
        cl_fold.append(f_old)
        cl_det[sname] = {
            "target": float(ev_t["success_rate"]),
            "old": float(ev_o["success_rate"]),
            "f_old": f_old,
            "adapt_ms": float(ad_cl.diagnostics()["adapt_ms"]),
            "anchor_dev": float(ad_cl.diagnostics()["final_anchor_max_dev"]),
        }
        if sname in ("heavy_rubber", "biased_asymmetric"):
            bank.register_adapter(sname, ad_cl.to_compact_adapter(sname))
            bank_sets[sname] = (senv, qry)

    contact_lora_k4_score = 0.70 * float(np.mean(cl_succ)) + 0.30 * max(0.0, 1.0 - 5.0 * float(np.mean(cl_fold)))

    # 2) Zero-Expert K=0 Self-Sup Contact Residual (heavy_rubber, biased_asymmetric, mass_4x, friction_2.3x)
    k0_shifts = ("heavy_rubber", "biased_asymmetric", "mass_4x", "friction_2.3x")
    k0_succ, k0_fold = [], []
    k0_det: Dict[str, Any] = {}
    for idx, sname in enumerate(k0_shifts):
        scfg = PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS[sname])
        senv = PushCubeV2Env(scfg)
        sup = generate_pushcube_v2_dataset(seed * 1000 + 220 + idx * 2, 6, scfg)
        qry = generate_pushcube_v2_dataset(seed * 1000 + 221 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup, qry, require_unique_paths=True)
        unlab = collect_unlabeled_target_rollouts_v3(model, senv, _scrub_expert_labels(sup), seed=seed * 100 + 30 + idx)
        ad_k0 = adapt_contact_zero_expert(model, unlab, anchors, seed=seed * 100 + 40 + idx)
        ev_t = _eval_adapter_any(ad_k0, senv, qry)
        ev_o = _eval_adapter_any(ad_k0, PushCubeV2Env(nom_cfg), ev_nom)
        f_old = max(0.0, float(nom_solo["success_rate"]) - float(ev_o["success_rate"]))
        k0_succ.append(float(ev_t["success_rate"]))
        k0_fold.append(f_old)
        k0_det[sname] = {
            "target": float(ev_t["success_rate"]),
            "f_old": f_old,
            "adapt_ms": float(ad_k0.diagnostics()["adapt_ms"]),
        }

    contact_k0_score = 0.70 * float(np.mean(k0_succ)) + 0.30 * max(0.0, 1.0 - 5.0 * float(np.mean(k0_fold)))

    # 3) Fast <500ms v3 K=4 (heavy_rubber, slippery_ice, biased_asymmetric) + Task-ID-Free Continual Bank
    v3_shifts = ("heavy_rubber", "slippery_ice", "biased_asymmetric")
    v3_succ = []
    v3_det: Dict[str, Any] = {}
    for idx, sname in enumerate(v3_shifts):
        scfg = PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS[sname])
        senv = PushCubeV2Env(scfg)
        sup = generate_pushcube_v2_dataset(seed * 1000 + 230 + idx * 2, 4, scfg)
        qry = generate_pushcube_v2_dataset(seed * 1000 + 231 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup, qry, require_unique_paths=True)
        ad_v3 = adapt_fewshot_v3(model, sup, seed=seed * 100 + 50 + idx)
        ev_t = _eval_adapter_any(ad_v3, senv, qry)
        v3_succ.append(float(ev_t["success_rate"]))
        v3_det[sname] = {
            "target": float(ev_t["success_rate"]),
            "adapt_ms": float(ad_v3.diagnostics()["adapt_ms"]),
            "selected_group": str(ad_v3.selected_group),
        }

    bank_res = bank.evaluate_mixed_continual_stream(
        bank_sets, nominal_key="nominal", nominal_solo_success=float(nom_solo["success_rate"]), seed=seed * 100 + 60
    )
    bank_score = (
        0.40 * float(bank_res["shifted_success_mean"])
        + 0.30 * float(bank_res["regime_routing_acc"])
        + 0.30 * max(0.0, 1.0 - float(bank_res["true_task_id_free_f_old"]) - float(bank_res["old_false_activation_rate"]))
    )
    fast_v3_and_bank = 0.50 * float(np.mean(v3_succ)) + 0.50 * float(bank_score)

    return (
        seed,
        {
            f"contact_pushcube_lora_k4@{seed}": float(contact_lora_k4_score),
            f"contact_pushcube_k0_residual@{seed}": float(contact_k0_score),
            f"contact_pushcube_fast_v3_and_bank@{seed}": float(fast_v3_and_bank),
        },
        {
            "pushcube_contact_suite": {
                "nominal_solo": nom_solo,
                "contact_lora_k4": cl_det,
                "contact_k0": k0_det,
                "fast_v3_k4": v3_det,
                "bank": bank_res,
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


def _job_reacher_and_tworoom_guard(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    """Pillar 4: Fixed Reacher-v2 Markov Base + Transfer AND TwoRoom-v2 PO Zero-Regression."""
    from mqr.jepa.benchmark_v2 import (
        REACHER_V2_SHIFTS,
        ReacherV2Config,
        ReacherV2Env,
        TwoRoomV2Config,
        TwoRoomV2Env,
        audit_dataset_integrity,
        generate_reacher_v2_dataset,
        generate_tworoom_v2_dataset,
    )
    from mqr.jepa.zero_adapt_v3 import adapt_fewshot_v3, adapt_zero_expert_v3, collect_unlabeled_target_rollouts_v3
    from mqr.jepa.zero_fusion_v3 import evaluate_zero_v3_world_model, train_zero_v3_world_model

    t0 = time.perf_counter()
    # 1) Reacher-v2 Markov base + K=0 + K=4 transfer
    nom_cfg = ReacherV2Config(mode="markov")
    tr_nom = generate_reacher_v2_dataset(seed * 1000 + 301, 96, nom_cfg)
    ev_nom = generate_reacher_v2_dataset(seed * 1000 + 302, 20, nom_cfg)
    audit_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)
    expl = _collect_exploratory_2d("reacher", seed * 1000 + 303)

    rcfg, renc, rproj = _build_parity_v3_model_kwargs(nom_cfg.obs_dim, 2, seed=seed * 10 + 5)
    m_r = train_zero_v3_world_model(
        tr_nom, rcfg, seed=seed * 10 + 5, steps=300, batch_size=24, lr=3e-3,
        exploratory_transitions=expl, encoder=renc, projector=rproj,
    )
    r_nom = evaluate_zero_v3_world_model(m_r, ReacherV2Env(nom_cfg), ev_nom, seed=seed + 50)

    r_shifts = ("coupled_drift", "heavy_damped", "polar_invert")
    rk0_l, rk4_l = [], []
    r_sh_det: Dict[str, Any] = {}
    for idx, sname in enumerate(r_shifts):
        scfg = ReacherV2Config(mode="markov", **REACHER_V2_SHIFTS[sname])
        senv = ReacherV2Env(scfg)
        sup = generate_reacher_v2_dataset(seed * 1000 + 310 + idx * 2, 6, scfg)
        qry = generate_reacher_v2_dataset(seed * 1000 + 311 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup, qry, require_unique_paths=True)
        unlab = collect_unlabeled_target_rollouts_v3(m_r, senv, _scrub_expert_labels(sup), seed=seed * 100 + 70 + idx)
        ad0 = adapt_zero_expert_v3(m_r, unlab, seed=seed * 100 + 80 + idx)
        ad4 = adapt_fewshot_v3(m_r, sup[:4], seed=seed * 100 + 90 + idx)
        e0 = _eval_adapter_any(ad0, senv, qry)
        e4 = _eval_adapter_any(ad4, senv, qry)
        rk0_l.append(float(e0["success_rate"]))
        rk4_l.append(float(e4["success_rate"]))
        r_sh_det[sname] = {
            "k0": float(e0["success_rate"]),
            "k0_ms": float(ad0.diagnostics()["adapt_ms"]),
            "k4": float(e4["success_rate"]),
            "k4_ms": float(ad4.diagnostics()["adapt_ms"]),
        }

    reacher_score = 0.40 * float(r_nom["success_rate"]) + 0.30 * float(np.mean(rk0_l)) + 0.30 * float(np.mean(rk4_l))

    # 2) TwoRoom-v2 PO-Dynamic zero-regression guard (t0 L=16 & 16->64 + t2_order L=16)
    tr_cfg16 = TwoRoomV2Config(mode="po_dynamic", delay=16)
    tr_cfg64 = TwoRoomV2Config(mode="po_dynamic", delay=64)
    tr_t0 = generate_tworoom_v2_dataset(seed * 1000 + 331, 120, tr_cfg16, task_id=0)
    ev_t0_16 = generate_tworoom_v2_dataset(seed * 1000 + 332, 24, tr_cfg16, task_id=0)
    ev_t0_64 = generate_tworoom_v2_dataset(seed * 1000 + 333, 24, tr_cfg64, task_id=0)
    audit_dataset_integrity(tr_t0, ev_t0_16, require_unique_paths=True)
    audit_dataset_integrity(tr_t0, ev_t0_64, require_unique_paths=True)
    tc, te, tp = _build_parity_v3_model_kwargs(tr_cfg16.obs_dim, 2, seed=seed * 10 + 6)
    m_t0 = train_zero_v3_world_model(tr_t0, tc, seed=seed * 10 + 6, steps=300, batch_size=24, lr=3e-3, encoder=te, projector=tp)
    res_t0_16 = evaluate_zero_v3_world_model(m_t0, TwoRoomV2Env(tr_cfg16), ev_t0_16, seed=seed + 61)
    res_t0_64 = evaluate_zero_v3_world_model(m_t0, TwoRoomV2Env(tr_cfg64), ev_t0_64, seed=seed + 62)

    tr_t2 = generate_tworoom_v2_dataset(seed * 1000 + 341, 144, tr_cfg16, task_id=2)
    ev_t2_16 = generate_tworoom_v2_dataset(seed * 1000 + 342, 24, tr_cfg16, task_id=2)
    audit_dataset_integrity(tr_t2, ev_t2_16, require_unique_paths=True)
    tc2, te2, tp2 = _build_parity_v3_model_kwargs(tr_cfg16.obs_dim, 2, seed=seed * 10 + 7)
    m_t2 = train_zero_v3_world_model(tr_t2, tc2, seed=seed * 10 + 7, steps=320, batch_size=24, lr=3e-3, encoder=te2, projector=tp2)
    res_t2_16 = evaluate_zero_v3_world_model(m_t2, TwoRoomV2Env(tr_cfg16), ev_t2_16, seed=seed + 63)

    tworoom_po_score = float(np.mean([
        float(res_t0_16["success_rate"]),
        float(res_t0_64["success_rate"]),
        float(res_t2_16["success_rate"]),
    ]))

    return (
        seed,
        {
            f"reacher_v3_base_and_transfer@{seed}": float(reacher_score),
            f"tworoom_v3_po_zero_reg@{seed}": float(tworoom_po_score),
        },
        {
            "reacher_tworoom_guard": {
                "reacher_nom": r_nom,
                "reacher_shifts": r_sh_det,
                "tworoom_t0_L16": res_t0_16,
                "tworoom_t0_16to64": res_t0_64,
                "tworoom_t2_L16": res_t2_16,
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


CPU_JOB_DISPATCH = (
    ("arm3d_suite", _job_arm3d_suite),
    ("pushcube_contact_suite", _job_pushcube_contact_suite),
    ("reacher_tworoom_guard", _job_reacher_and_tworoom_guard),
)


def _run_cpu_job_wrapper(job_idx: int, seed: int) -> Tuple[str, int, Dict[str, float], Dict[str, Any]]:
    name, fn = CPU_JOB_DISPATCH[job_idx]
    s, sc, det = fn(seed)
    return name, s, sc, det


# ---------------------------------------------------------------------------
# GPU Visual RGB Worker (Pillar 1 — 4 Visual Families / Seed, < 300 MB VRAM!)
# ---------------------------------------------------------------------------


VISUAL_TASK_NAMES: Tuple[str, ...] = (
    "vis_pushcube_cnn",
    "vis_arm3d_reach_cnn",
    "vis_arm3d_reach_vit",
    "vis_arm3d_pickplace_cnn",
)


def _run_visual_task_worker(
    task_name: str,
    seed: int,
    device_str: str,
    cache_dir: Optional[str],
    cache_digest: str,
) -> Tuple[str, int, Dict[str, float], Dict[str, Any]]:
    """Train & evaluate one Visual RGB Occlusion family for one seed on ``device_str`` (< 450 MB VRAM)."""
    from mqr.jepa.visual_benchmark_v3 import VisualBenchmarkV3Config, make_visual_v3_env
    from mqr.jepa.visual_zero import (
        VisualSharedConfig,
        build_visual_encoder_projector,
        evaluate_visual_zero_model,
        train_visual_zero_model,
    )

    t0 = time.perf_counter()
    dev = device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    if dev.startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))

    scores: Dict[str, float] = {}
    task_det: Dict[str, Any] = {}

    if task_name == "vis_pushcube_cnn":
        b_pc = _load_or_generate_visual_bundle(cache_dir, cache_digest, "pushcube_rgb", seed, 48, 16, True)
        cfg_pc16 = VisualBenchmarkV3Config(domain="pushcube_rgb", delay=16)
        cfg_pc48 = VisualBenchmarkV3Config(domain="pushcube_rgb", delay=48)
        vc_pc = VisualSharedConfig(backbone="cnn", proprio_dim=cfg_pc16.proprio_dim, action_dim=cfg_pc16.action_dim, use_sadl=True)
        enc_pc, proj_pc = build_visual_encoder_projector(vc_pc, seed=seed * 10 + 1)
        m_pc = train_visual_zero_model(
            b_pc["tr"], vc_pc, seed=seed * 10 + 1, steps=140, batch_size=8, device=dev, encoder=enc_pc, projector=proj_pc
        )
        e_pc16 = make_visual_v3_env(cfg_pc16)
        r_pc16 = evaluate_visual_zero_model(m_pc, e_pc16, b_pc["ev16"], mode="direct", device=dev, seed=seed + 11, n_shuffles=32)
        e_pc16._close_renderer()
        e_pc48 = make_visual_v3_env(cfg_pc48)
        r_pc48 = evaluate_visual_zero_model(m_pc, e_pc48, b_pc["ev48"], mode="direct", device=dev, seed=seed + 12, n_shuffles=32)
        e_pc48._close_renderer()
        scores[f"vis_pushcube_rgb_cnn_L16_48@{seed}"] = 0.5 * (float(r_pc16["success_rate"]) + float(r_pc48["success_rate"]))
        task_det = {"L16": r_pc16, "L48": r_pc48, "elapsed_s": time.perf_counter() - t0}
    elif task_name == "vis_arm3d_reach_cnn":
        b_ar = _load_or_generate_visual_bundle(cache_dir, cache_digest, "arm3d_reach_rgb", seed, 48, 16, True)
        cfg_ar16 = VisualBenchmarkV3Config(domain="arm3d_reach_rgb", delay=16)
        cfg_ar48 = VisualBenchmarkV3Config(domain="arm3d_reach_rgb", delay=48)
        vc_ar_cnn = VisualSharedConfig(backbone="cnn", proprio_dim=cfg_ar16.proprio_dim, action_dim=cfg_ar16.action_dim, use_sadl=True)
        enc_arc, proj_arc = build_visual_encoder_projector(vc_ar_cnn, seed=seed * 10 + 2)
        m_arc = train_visual_zero_model(
            b_ar["tr"], vc_ar_cnn, seed=seed * 10 + 2, steps=140, batch_size=8, device=dev, encoder=enc_arc, projector=proj_arc
        )
        e_ar16 = make_visual_v3_env(cfg_ar16)
        r_arc16 = evaluate_visual_zero_model(m_arc, e_ar16, b_ar["ev16"], mode="direct", device=dev, seed=seed + 21, n_shuffles=32)
        e_ar16._close_renderer()
        e_ar48 = make_visual_v3_env(cfg_ar48)
        r_arc48 = evaluate_visual_zero_model(m_arc, e_ar48, b_ar["ev48"], mode="direct", device=dev, seed=seed + 22, n_shuffles=32)
        e_ar48._close_renderer()
        scores[f"vis_arm3d_reach_rgb_cnn_L16_48@{seed}"] = 0.5 * (float(r_arc16["success_rate"]) + float(r_arc48["success_rate"]))
        task_det = {"L16": r_arc16, "L48": r_arc48, "elapsed_s": time.perf_counter() - t0}
    elif task_name == "vis_arm3d_reach_vit":
        b_ar = _load_or_generate_visual_bundle(cache_dir, cache_digest, "arm3d_reach_rgb", seed, 48, 16, True)
        cfg_ar16 = VisualBenchmarkV3Config(domain="arm3d_reach_rgb", delay=16)
        vc_ar_vit = VisualSharedConfig(backbone="vit", proprio_dim=cfg_ar16.proprio_dim, action_dim=cfg_ar16.action_dim, use_sadl=True)
        enc_arv, proj_arv = build_visual_encoder_projector(vc_ar_vit, seed=seed * 10 + 3)
        m_arv = train_visual_zero_model(
            b_ar["tr"], vc_ar_vit, seed=seed * 10 + 3, steps=140, batch_size=8, device=dev, encoder=enc_arv, projector=proj_arv
        )
        e_ar16 = make_visual_v3_env(cfg_ar16)
        r_arv16 = evaluate_visual_zero_model(m_arv, e_ar16, b_ar["ev16"], mode="direct", device=dev, seed=seed + 23, n_shuffles=32)
        e_ar16._close_renderer()
        scores[f"vis_arm3d_reach_rgb_vit_L16@{seed}"] = float(r_arv16["success_rate"])
        task_det = {"L16": r_arv16, "elapsed_s": time.perf_counter() - t0}
    elif task_name == "vis_arm3d_pickplace_cnn":
        b_pp = _load_or_generate_visual_bundle(cache_dir, cache_digest, "arm3d_pickplace_rgb", seed, 48, 16, False)
        cfg_pp16 = VisualBenchmarkV3Config(domain="arm3d_pickplace_rgb", delay=16)
        vc_pp = VisualSharedConfig(backbone="cnn", proprio_dim=cfg_pp16.proprio_dim, action_dim=cfg_pp16.action_dim, use_sadl=True)
        enc_pp, proj_pp = build_visual_encoder_projector(vc_pp, seed=seed * 10 + 4)
        m_pp = train_visual_zero_model(
            b_pp["tr"], vc_pp, seed=seed * 10 + 4, steps=160, batch_size=8, device=dev, encoder=enc_pp, projector=proj_pp
        )
        e_pp16 = make_visual_v3_env(cfg_pp16)
        r_pp16 = evaluate_visual_zero_model(m_pp, e_pp16, b_pp["ev16"], mode="direct", device=dev, seed=seed + 31, n_shuffles=32)
        e_pp16._close_renderer()
        scores[f"vis_arm3d_pickplace_rgb_cnn_L16@{seed}"] = (
            0.75 * float(r_pp16["success_rate"]) + 0.25 * float(r_pp16["lifted_rate"])
        )
        task_det = {"L16": r_pp16, "elapsed_s": time.perf_counter() - t0}
    else:
        raise ValueError(f"Unknown visual task: {task_name}")

    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    return task_name, seed, scores, task_det


# ---------------------------------------------------------------------------
# Exact Seed-Clustered Sign-Flip Permutation & Holm-Bonferroni Statistics
# ---------------------------------------------------------------------------


def exact_seed_clustered_stats(
    diffs: Sequence[float],
    *,
    n_boot: int = 10000,
    boot_seed: int = 0,
) -> Dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n_seeds": 0, "mean_delta": 0.0, "p_one_sided": 1.0, "p_two_sided": 1.0, "ci95_low": 0.0, "ci95_high": 0.0}
    obs = float(arr.mean())
    if n <= 16:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        perm_means = (signs * arr[None, :]).mean(axis=1)
        p_one = float(np.mean(perm_means >= obs - 1e-12))
        p_two = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-12))
    else:
        rng_p = np.random.default_rng(boot_seed + 17)
        signs = rng_p.choice([-1.0, 1.0], size=(20000, n))
        perm_means = (signs * arr[None, :]).mean(axis=1)
        p_one = float((1 + np.sum(perm_means >= obs - 1e-12)) / 20001.0)
        p_two = float((1 + np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) / 20001.0)

    rng_b = np.random.default_rng(boot_seed)
    idx = rng_b.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_seeds": n,
        "mean_delta": obs,
        "std_delta": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "p_one_sided": p_one,
        "p_two_sided": p_two,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "seed_deltas": [float(x) for x in arr.tolist()],
    }


def holm_bonferroni_adjust(p_values: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def compare_eval_reports(ref_full: Dict[str, Any], cand_full: Dict[str, Any]) -> Dict[str, Any]:
    if ref_full["split"] != cand_full["split"]:
        raise ValueError(f"Split mismatch: ref={ref_full['split']} vs cand={cand_full['split']}")
    seeds = list(ref_full["seeds"])
    if seeds != list(cand_full["seeds"]):
        raise ValueError(f"Seed mismatch: ref={seeds} vs cand={cand_full['seeds']}")

    ref_pc = ref_full["per_case"]
    cand_pc = cand_full["per_case"]

    ref_seed_means, cand_seed_means, overall_diffs = [], [], []
    for s in seeds:
        rm = float(np.mean([float(ref_pc[f"{fam}@{s}"]) for fam in ALL_FAMILIES]))
        cm = float(np.mean([float(cand_pc[f"{fam}@{s}"]) for fam in ALL_FAMILIES]))
        ref_seed_means.append(rm)
        cand_seed_means.append(cm)
        overall_diffs.append(cm - rm)

    overall_stats = exact_seed_clustered_stats(overall_diffs)
    overall_stats["ref_mean"] = float(np.mean(ref_seed_means))
    overall_stats["cand_mean"] = float(np.mean(cand_seed_means))

    pillar_raw: Dict[str, Dict[str, Any]] = {}
    pp1, pp2 = {}, {}
    for pname, fams in PILLAR_FAMILIES.items():
        p_ref, p_cand, p_diffs = [], [], []
        for s in seeds:
            rm = float(np.mean([float(ref_pc[f"{fam}@{s}"]) for fam in fams]))
            cm = float(np.mean([float(cand_pc[f"{fam}@{s}"]) for fam in fams]))
            p_ref.append(rm)
            p_cand.append(cm)
            p_diffs.append(cm - rm)
        st = exact_seed_clustered_stats(p_diffs)
        st["ref_mean"] = float(np.mean(p_ref))
        st["cand_mean"] = float(np.mean(p_cand))
        pillar_raw[pname] = st
        pp1[pname] = st["p_one_sided"]
        pp2[pname] = st["p_two_sided"]
    ph1, ph2 = holm_bonferroni_adjust(pp1), holm_bonferroni_adjust(pp2)
    for pname in pillar_raw:
        pillar_raw[pname]["p_holm_one_sided"] = ph1[pname]
        pillar_raw[pname]["p_holm_two_sided"] = ph2[pname]

    fam_raw: Dict[str, Dict[str, Any]] = {}
    fp1, fp2 = {}, {}
    for fam in ALL_FAMILIES:
        fr = [float(ref_pc[f"{fam}@{s}"]) for s in seeds]
        fc = [float(cand_pc[f"{fam}@{s}"]) for s in seeds]
        st = exact_seed_clustered_stats([c - r for r, c in zip(fr, fc)])
        st["ref_mean"] = float(np.mean(fr))
        st["cand_mean"] = float(np.mean(fc))
        fam_raw[fam] = st
        fp1[fam] = st["p_one_sided"]
        fp2[fam] = st["p_two_sided"]
    fh1, fh2 = holm_bonferroni_adjust(fp1), holm_bonferroni_adjust(fp2)
    for fam in fam_raw:
        fam_raw[fam]["p_holm_one_sided"] = fh1[fam]
        fam_raw[fam]["p_holm_two_sided"] = fh2[fam]

    anchor_status = {
        a: {"ref": float(ref_pc[a]), "cand": float(cand_pc[a]), "passed": float(cand_pc[a]) >= 1.0 - 1e-6}
        for a in ANCHOR_CASES
    }
    return {
        "split": ref_full["split"],
        "seeds": seeds,
        "overall_seed_clustered": overall_stats,
        "pillars_seed_clustered": pillar_raw,
        "families_seed_clustered": fam_raw,
        "anchors": anchor_status,
        "all_anchors_passed": all(v["passed"] for v in anchor_status.values()),
    }


# ---------------------------------------------------------------------------
# Full Hybrid CPU + GPU Evaluation Orchestrator & CLI
# ---------------------------------------------------------------------------


def evaluate_split(
    split: str,
    *,
    code_dir: Optional[str] = None,
    workers: int = 18,
    visual_devices: Sequence[str] = ("cuda:0", "cuda:0", "cuda:0", "cuda:0"),
    visual_cache_dir: Optional[str] = ".rsi_workspace_v3/_visual_dataset_cache",
) -> Dict[str, Any]:
    """Run 4 deterministic anchors + 12 Route 1 families across all seeds in ``split``."""
    t_start = time.perf_counter()
    torch.set_num_threads(1)
    bound_dir = bind_jepa_code_dir(code_dir)
    seeds = list(SPLIT_SEEDS[split])
    cache_digest = _visual_cache_digest(bound_dir)
    ctx = multiprocessing.get_context("spawn")

    # 1) Pre-warm visual RGB dataset cache in parallel across CPU EGL workers (locked benchmark only!)
    t_cache = time.perf_counter()
    if visual_cache_dir:
        cache_tasks = []
        for s in seeds:
            cache_tasks.append((visual_cache_dir, cache_digest, "pushcube_rgb", s, 48, 16, True))
            cache_tasks.append((visual_cache_dir, cache_digest, "arm3d_reach_rgb", s, 48, 16, True))
            cache_tasks.append((visual_cache_dir, cache_digest, "arm3d_pickplace_rgb", s, 48, 16, False))
        # Filter to missing files only
        missing = []
        for item in cache_tasks:
            cdir, dig, dom, sd, ntr, nev, inc48 = item
            fp = Path(cdir) / f"{dig}_{dom}_s{sd}_tr{ntr}_ev{nev}_L48{int(inc48)}.pkl"
            if not fp.is_file():
                missing.append(item)
        if missing:
            n_cw = max(1, min(int(workers), len(missing)))
            print(f"[v3-rsi:{split}] Prebuilding {len(missing)} visual RGB cache bundles across {n_cw} workers...", flush=True)
            with ProcessPoolExecutor(
                max_workers=n_cw, mp_context=ctx, initializer=_worker_init_visual, initargs=(bound_dir, 2)
            ) as cpool:
                list(cpool.map(_prebuild_visual_cache_worker, missing))
    cache_sec = time.perf_counter() - t_cache
    print(f"[v3-rsi:{split}] Cache ready ({cache_sec:.1f}s); running 4 deterministic anchors...", flush=True)

    # 2) Run deterministic structural anchors in main process
    t_anc = time.perf_counter()
    primary_vdev = visual_devices[0] if visual_devices else "cuda:0"
    anchor_scores, anchor_details = run_deterministic_anchors(
        visual_device=primary_vdev,
        visual_cache_dir=visual_cache_dir,
        cache_digest=cache_digest,
    )
    anchor_sec = time.perf_counter() - t_anc
    print(f"[v3-rsi:{split}] Anchors done ({anchor_sec:.1f}s): {anchor_scores}", flush=True)

    # 3) Run CPU jobs (3 jobs x N seeds) AND sharded GPU visual tasks (4 tasks x N seeds) concurrently!
    per_case: Dict[str, float] = dict(anchor_scores)
    seed_details: Dict[str, Dict[str, Any]] = {str(s): {"visual_rgb_suite": {}} for s in seeds}

    cpu_tasks = [(j_idx, s) for s in seeds for j_idx in range(len(CPU_JOB_DISPATCH))]
    n_cpu_w = max(1, min(int(workers), len(cpu_tasks)))
    vdevs = list(visual_devices) if visual_devices else ["cuda:0", "cuda:0", "cuda:0", "cuda:0"]
    # Order longest tasks first (pickplace -> pushcube -> reach_cnn -> reach_vit) for tight load balancing
    vis_order = ("vis_arm3d_pickplace_cnn", "vis_pushcube_cnn", "vis_arm3d_reach_cnn", "vis_arm3d_reach_vit")
    vis_tasks = [(tname, s) for tname in vis_order for s in seeds]
    n_gpu_w = max(1, min(len(vdevs), len(vis_tasks)))
    print(f"[v3-rsi:{split}] Launching {len(cpu_tasks)} CPU jobs ({n_cpu_w}w) + {len(vis_tasks)} GPU visual jobs ({n_gpu_w}w on {vdevs})...", flush=True)

    with ProcessPoolExecutor(
        max_workers=n_cpu_w, mp_context=ctx, initializer=_worker_init, initargs=(bound_dir,)
    ) as cpu_pool, ProcessPoolExecutor(
        max_workers=n_gpu_w, mp_context=ctx, initializer=_worker_init_visual, initargs=(bound_dir, 4)
    ) as gpu_pool:
        cpu_futs = [cpu_pool.submit(_run_cpu_job_wrapper, j_idx, s) for j_idx, s in cpu_tasks]
        gpu_futs = [
            gpu_pool.submit(_run_visual_task_worker, tname, s, vdevs[i % len(vdevs)], visual_cache_dir, cache_digest)
            for i, (tname, s) in enumerate(vis_tasks)
        ]
        for fut in cpu_futs:
            jname, s_out, sc, det = fut.result()
            per_case.update(sc)
            seed_details[str(s_out)].update(det)
        print(f"[v3-rsi:{split}] All {len(cpu_tasks)} CPU jobs finished ({time.perf_counter() - t_start:.1f}s elapsed).", flush=True)
        for idx_g, fut in enumerate(gpu_futs, 1):
            tname, s_out, sc, tdet = fut.result()
            per_case.update(sc)
            seed_details[str(s_out)]["visual_rgb_suite"][tname] = tdet
            if idx_g % 4 == 0 or idx_g == len(gpu_futs):
                print(f"[v3-rsi:{split}] Visual jobs {idx_g}/{len(gpu_futs)} finished ({time.perf_counter() - t_start:.1f}s elapsed).", flush=True)

    # Canonical sorted key ordering
    ordered_per_case: Dict[str, float] = {}
    for a in ANCHOR_CASES:
        ordered_per_case[a] = float(per_case[a])
    for fam in ALL_FAMILIES:
        for s in seeds:
            key = f"{fam}@{s}"
            ordered_per_case[key] = float(per_case[key])

    family_means = {
        fam: float(np.mean([ordered_per_case[f"{fam}@{s}"] for s in seeds]))
        for fam in ALL_FAMILIES
    }
    family_stds = {
        fam: float(np.std([ordered_per_case[f"{fam}@{s}"] for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0
        for fam in ALL_FAMILIES
    }
    pillar_means = {
        pname: float(np.mean([family_means[f] for f in fams]))
        for pname, fams in PILLAR_FAMILIES.items()
    }
    stochastic_mean = float(np.mean([ordered_per_case[f"{fam}@{s}"] for fam in ALL_FAMILIES for s in seeds]))
    quality_all_trials = float(np.mean(list(ordered_per_case.values())))
    anchors_passed = all(ordered_per_case[a] >= 1.0 - 1e-6 for a in ANCHOR_CASES)
    elapsed_s = time.perf_counter() - t_start

    return {
        "benchmark": "mqr_jepa_v3_route1_rsi",
        "split": split,
        "seeds": seeds,
        "code_dir": bound_dir,
        "quality": quality_all_trials,
        "stochastic_robotics_mean": stochastic_mean,
        "anchors_passed": anchors_passed,
        "pillar_means": pillar_means,
        "family_means": family_means,
        "family_stds": family_stds,
        "elapsed_s": elapsed_s,
        "cache_elapsed_s": cache_sec,
        "anchor_elapsed_s": anchor_sec,
        "per_case": ordered_per_case,
        "anchor_details": anchor_details,
        "seed_details": seed_details,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Route 1 Visual/3D/Contact/Reacher RSI v3 Benchmark Evaluator")
    ap.add_argument("--split", choices=("dev", "holdout", "fresh"), default="dev")
    ap.add_argument(
        "--allow-oneshot-fresh",
        action="store_true",
        help="Required safety interlock to run sealed 8-seed fresh split (ONE-SHOT ONLY at final lock!).",
    )
    ap.add_argument("--code-dir", default=None, help="Bind mqr.jepa imports strictly to this directory (zero-TOCTOU).")
    ap.add_argument("--workers", type=int, default=18, help="Parallel CPU worker processes (default 18).")
    ap.add_argument(
        "--visual-devices",
        default="cuda:0,cuda:0,cuda:0,cuda:0",
        help="Comma-separated GPU device slots for sharded visual RGB tasks (default 4 slots on cuda:0, < 1.8 GB total VRAM).",
    )
    ap.add_argument(
        "--visual-cache-dir",
        default=".rsi_workspace_v3/_visual_dataset_cache",
        help="Content-addressed visual dataset cache directory (empty string disables cache).",
    )
    ap.add_argument("--out-per-case", default=None, help="Path to write flat per_case JSON for bootstrap_dual_swarm.py.")
    ap.add_argument("--out-full", default=None, help="Path to write full report JSON with sub-metrics & timing.")
    ap.add_argument("--compare-against", default=None, help="Reference --out-full JSON for seed-clustered stats.")
    ap.add_argument("--out-compare", default=None, help="Optional path to write comparison JSON.")
    ap.add_argument("--compare-only", nargs=2, metavar=("REF_FULL_JSON", "CAND_FULL_JSON"), default=None)
    args = ap.parse_args(argv)

    if args.compare_only:
        ref_d = json.loads(Path(args.compare_only[0]).read_text())
        cand_d = json.loads(Path(args.compare_only[1]).read_text())
        cmp_res = compare_eval_reports(ref_d, cand_d)
        if args.out_compare:
            Path(args.out_compare).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_compare).write_text(json.dumps(cmp_res, indent=2) + "\n")
        print(json.dumps(cmp_res, indent=2))
        return

    if args.split == "fresh" and not args.allow_oneshot_fresh:
        raise SystemExit(
            "BLOCKED: --split fresh is strictly ONE-SHOT at final RSI v3 HEAD lock! "
            "Pass --allow-oneshot-fresh ONLY after final HEAD lock and predict-external logging."
        )

    vdevs = [d.strip() for d in args.visual_devices.split(",") if d.strip()]
    vcache = args.visual_cache_dir.strip() or None
    rep = evaluate_split(
        args.split,
        code_dir=args.code_dir,
        workers=args.workers,
        visual_devices=vdevs,
        visual_cache_dir=vcache,
    )

    if args.out_per_case:
        p = Path(args.out_per_case)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep["per_case"], indent=2) + "\n")

    if args.out_full:
        p = Path(args.out_full)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2) + "\n")

    summary = {
        "split": rep["split"],
        "n_seeds": len(rep["seeds"]),
        "code_dir": rep["code_dir"],
        "quality": round(rep["quality"], 6),
        "stochastic_robotics_mean": round(rep["stochastic_robotics_mean"], 6),
        "anchors_passed": rep["anchors_passed"],
        "elapsed_s": round(rep["elapsed_s"], 2),
        "cache_elapsed_s": round(rep["cache_elapsed_s"], 2),
        "anchor_elapsed_s": round(rep["anchor_elapsed_s"], 2),
        "pillar_means": {k: round(v, 4) for k, v in rep["pillar_means"].items()},
        "family_means": {k: round(v, 4) for k, v in rep["family_means"].items()},
    }
    print(json.dumps(summary, indent=2))

    if args.compare_against:
        ref_d = json.loads(Path(args.compare_against).read_text())
        cmp_res = compare_eval_reports(ref_d, rep)
        if args.out_compare:
            Path(args.out_compare).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_compare).write_text(json.dumps(cmp_res, indent=2) + "\n")
        print("--- SEED-CLUSTERED COMPARISON ---")
        print(json.dumps({
            "overall": cmp_res["overall_seed_clustered"],
            "pillars": {
                k: {
                    "ref": round(v["ref_mean"], 4),
                    "cand": round(v["cand_mean"], 4),
                    "delta": round(v["mean_delta"], 4),
                    "p_one": round(v["p_one_sided"], 5),
                    "p_holm_one": round(v["p_holm_one_sided"], 5),
                }
                for k, v in cmp_res["pillars_seed_clustered"].items()
            },
            "all_anchors_passed": cmp_res["all_anchors_passed"],
        }, indent=2))


if __name__ == "__main__":
    main()
