"""Hard, Non-Saturated, Deduplicated Phase-2 RSI Benchmark Evaluator for MQR-JEPA-Zero.

Evaluates ``mqr.jepa.zero_fusion``, ``mqr.jepa.zero_continual``, and ``mqr.jepa.zero_adapt``
strictly on hard, deduplicated, continuous-motion MuJoCo 3.3.7 robotics benchmarks
(``mqr.jepa.benchmark_v2``) with strict recipe parity (``mqr.jepa.sota_baselines_v2``)
under ``dual-swarm-rsi`` v1.4 governance:

- **Zero-TOCTOU Cryptographic Code Binding**:
  ``--code-dir`` re-binds ``mqr.jepa.__path__`` in both the main process and every
  ``ProcessPoolExecutor`` worker BEFORE importing any ``mqr.jepa.*`` module, guaranteeing
  that the exact tree hashed by ``bootstrap_dual_swarm.py hash-tree`` is executed.
- **Strictly Disjoint Splits & IRONCLAD ONE-SHOT FRESH GUARD**:
  - ``dev``:     4 seeds ``[8101, 8103, 8105, 8107]``
  - ``holdout``: 6 seeds ``[8201, 8203, 8205, 8207, 8209, 8211]``
  - ``fresh``:   8 seeds ``[8301, 8303, 8305, 8307, 8309, 8311, 8313, 8315]``
    Running ``--split fresh`` requires explicit ``--allow-oneshot-fresh`` and MUST ONLY be
    invoked ONCE at final RSI v2 HEAD lock!
- **100% Embodied Robotics (14 Non-Saturated Families x N Seeds + 4 Deterministic Anchors)**:
  - Pillar 1 (Live Dual-Ring PO Memory & Delay Extrap): 6 families across TwoRoom-v2
    (``task_id=0`` & non-commutative temporal-order ``task_id=2``), Reacher-v2, PushCube-v2.
  - Pillar 2 (Zero-Expert ``K_expert=0`` Self-Sup Dynamics Calibration): 3 families across
    Reacher-v2, PushCube-v2 (incl. bimodal ``heavy_rubber`` & ``slippery_ice``), TwoRoom-v2,
    with support labels scrubbed to ``NaN`` structurally on EVERY run.
  - Pillar 3 (Few-Shot ``K=4`` Hard Physics/Contact/Geometry Transfer): 3 families across
    Reacher-v2, PushCube-v2, TwoRoom-v2.
  - Pillar 4 (Task-ID-Free Continual Retention & Automatic Surprise Routing): 2 families
    (Reacher-v2 & PushCube-v2, ``<=128p``/adapter, symmetric ``true_task_id_free_f_old``).
  - 4 Deterministic Structural Anchors: fp64 dual-ring orthogonality & live/seq parity,
    dedup + trivial/quadratic-lookup saturation gate, task-ID-free blindness + param cap,
    and zero-expert NaN-scrubbing + backbone immutability.
- **Exact Seed-Clustered Statistics**:
  ``--compare-against <ref_full.json>`` computes exact seed-clustered sign-flip permutation
  p-values (1 independent unit per seed across all ``2^N`` flips), seed-level 95% paired
  bootstrap CIs, and Holm-Bonferroni adjusted per-pillar and per-family p-values.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import itertools
import json
import math
import multiprocessing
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


# ---------------------------------------------------------------------------
# Split Definitions & Family Registry
# ---------------------------------------------------------------------------

SPLIT_SEEDS: Dict[str, List[int]] = {
    "dev": [8101, 8103, 8105, 8107],
    "holdout": [8201, 8203, 8205, 8207, 8209, 8211],
    "fresh": [8301, 8303, 8305, 8307, 8309, 8311, 8313, 8315],
}

ANCHOR_CASES: Tuple[str, ...] = (
    "anchor_v2_dual_ring_ortho",
    "anchor_v2_saturation_and_dedup",
    "anchor_v2_task_id_free_blindness",
    "anchor_v2_zero_expert_and_immutability",
)

PILLAR_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "po_memory_extrap": (
        "po_tworoom_t0_L16",
        "po_tworoom_t0_16to64",
        "po_tworoom_t2_order_L16",
        "po_tworoom_t2_order_16to64",
        "po_reacher_t0_L16_64",
        "po_pushcube_t0_L16_64",
    ),
    "zero_expert_k0": (
        "zero_reacher_k0",
        "zero_pushcube_k0",
        "zero_tworoom_k0",
    ),
    "fewshot_k4_transfer": (
        "fs_reacher_phys_k4",
        "fs_pushcube_phys_k4",
        "fs_tworoom_shift_k4",
    ),
    "continual_taskid_free": (
        "continual_reacher_taskid_free",
        "continual_pushcube_taskid_free",
    ),
}

ALL_FAMILIES: Tuple[str, ...] = tuple(
    fam for fams in PILLAR_FAMILIES.values() for fam in fams
)


# ---------------------------------------------------------------------------
# Strict Shared-Recipe Model Builder & Zero-Expert Label Scrubber
# ---------------------------------------------------------------------------


def _build_parity_zero_model_kwargs(obs_dim: int, seed: int) -> Tuple[Any, torch.nn.Module, torch.nn.Module]:
    """Instantiate deterministically-seeded ``(MQRJEPAZeroConfig, encoder, projector)`` with 100% parity."""
    from mqr.jepa.sota_baselines_v2 import SharedBackboneConfig, build_shared_encoder_projector
    from mqr.jepa.zero_fusion import MQRJEPAZeroConfig

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    recipe = SharedBackboneConfig(obs_dim=int(obs_dim), action_dim=2)
    enc, proj = build_shared_encoder_projector(recipe)
    cfg = MQRJEPAZeroConfig.from_shared_recipe(recipe)
    return cfg, enc, proj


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


def _collect_nominal_exploratory_transitions(
    domain: str,
    seed: int,
    n_resets: int = 28,
    horizon: int = 16,
) -> Dict[str, np.ndarray]:
    """Collect off-policy nominal exploratory transitions strictly from the nominal source env."""
    from mqr.jepa.benchmark_v2 import (
        PushCubeV2Config,
        PushCubeV2Env,
        ReacherV2Config,
        ReacherV2Env,
        TwoRoomV2Config,
        TwoRoomV2Env,
    )

    rng = np.random.default_rng(int(seed))
    obs_l, act_l, next_l = [], [], []

    if domain == "reacher":
        env: Any = ReacherV2Env(ReacherV2Config(mode="markov"))
        for _ in range(n_resets):
            q0 = float(rng.uniform(-math.pi, math.pi))
            q1 = float(rng.uniform(-1.5, 1.5))
            r_g = float(rng.uniform(0.16, 0.43))
            th_g = float(rng.uniform(-math.pi, math.pi))
            goal_xy = np.array([r_g * math.cos(th_g), r_g * math.sin(th_g)], dtype=np.float32)
            o = env.reset(qpos=(q0, q1), qvel=(0.0, 0.0), goal_xy=goal_xy, regime=0)
            for _ in range(horizon):
                a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                o_n, _ = env.step_physics(a)
                obs_l.append(o.copy())
                act_l.append(a.copy())
                next_l.append(o_n.copy())
                o = o_n
    elif domain == "pushcube":
        env = PushCubeV2Env(PushCubeV2Config(mode="markov"))
        for _ in range(n_resets):
            cx, cy = float(rng.uniform(-0.10, 0.10)), float(rng.uniform(-0.10, 0.10))
            ang = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(0.30, 0.46))
            gx, gy = cx + dist * math.cos(ang), cy + dist * math.sin(ang)
            px = cx - float(rng.uniform(0.16, 0.25)) * math.cos(ang)
            py = cy - float(rng.uniform(0.16, 0.25)) * math.sin(ang)
            goal_xy = np.array([gx, gy], dtype=np.float32)
            o = env.reset(pusher_xy=(px, py), cube_xy=(cx, cy), goal_xy=goal_xy, obs_goal_xy=goal_xy, regime=0)
            for _ in range(horizon):
                a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                o_n, _ = env.step_physics(a)
                obs_l.append(o.copy())
                act_l.append(a.copy())
                next_l.append(o_n.copy())
                o = o_n
    elif domain == "tworoom":
        env = TwoRoomV2Env(TwoRoomV2Config(mode="markov"))
        for i in range(n_resets):
            open_door = 1 if (i % 2 == 0) else -1
            qpos0 = np.array([float(rng.uniform(-1.10, 0.60)), float(rng.uniform(-0.75, 0.75))], dtype=np.float64)
            goal_xy = np.array([float(rng.uniform(1.18, 1.52)), float(rng.uniform(-0.32, 0.32))], dtype=np.float32)
            o = env.reset(qpos=qpos0, qvel=(0.0, 0.0), goal_xy=goal_xy, open_door=open_door)
            for _ in range(horizon):
                a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                o_n, _ = env.step_physics(a)
                obs_l.append(o.copy())
                act_l.append(a.copy())
                next_l.append(o_n.copy())
                o = o_n
    else:
        raise ValueError(f"Unknown domain: {domain}")

    return {
        "obs": np.stack(obs_l, axis=0).astype(np.float32),
        "action": np.stack(act_l, axis=0).astype(np.float32),
        "next_obs": np.stack(next_l, axis=0).astype(np.float32),
    }


def _eval_adapter_closed_loop(
    adapter: Any,
    env: Any,
    eval_eps: Sequence[Any],
) -> Dict[str, float]:
    """Evaluate a ``ZeroExpertDynamicsAdapter`` via closed-loop real MuJoCo rollouts."""
    from mqr.jepa.benchmark_v2 import rollout_v2_episode

    succs, colls, dists = [], [], []
    for ep in eval_eps:
        pre_obs = ep.obs_seq if (ep.obs_seq is not None and len(ep.obs_seq) > 1) else None
        pre_act = ep.hist_actions if (pre_obs is not None and ep.hist_actions is not None and len(ep.hist_actions) > 0) else None
        pol = adapter.make_closed_loop_policy(ep.goal_obs, pre_obs_seq=pre_obs, pre_act_seq=pre_act)
        res = rollout_v2_episode(env, ep, pol)
        coll = bool(res.get("contact_violation", res.get("collided", False)))
        ok = bool(res.get("success", bool(res.get("reached", False)) and not coll))
        succs.append(float(ok))
        colls.append(float(coll))
        dists.append(float(res.get("final_dist", 0.0)))
    return {
        "success_rate": float(np.mean(succs)) if succs else 0.0,
        "collision_rate": float(np.mean(colls)) if colls else 0.0,
        "final_dist": float(np.mean(dists)) if dists else 0.0,
    }


def _quad_bag_feature(history: np.ndarray) -> np.ndarray:
    """Permutation-invariant quadratic bag-of-frames lookup feature (red-team check on task_id=2)."""
    s = history[:, -3:].astype(np.float64)
    feats = [
        s.mean(axis=0),
        (s * s).mean(axis=0),
        np.array([
            float((s[:, 0] * s[:, 1]).mean()),
            float((s[:, 0] * s[:, 2]).mean()),
            float((s[:, 1] * s[:, 2]).mean()),
            float((s[:, 0] * s[:, 1] * s[:, 2]).mean()),
        ]),
    ]
    return np.concatenate(feats, axis=-1)


def _eval_quad_bag_1nn(demos: Sequence[Any], query: Sequence[Any]) -> float:
    """Regime-match accuracy of a permutation-invariant quadratic bag-of-frames 1-NN classifier."""
    keys = np.stack([_quad_bag_feature(ep.obs_seq) for ep in demos], axis=0)
    mu = keys.mean(axis=0, keepdims=True)
    sd = keys.std(axis=0, keepdims=True) + 1e-6
    kn = (keys - mu) / sd
    ok = 0
    for ep in query:
        q = (_quad_bag_feature(ep.obs_seq) - mu[0]) / sd[0]
        idx = int(np.square(kn - q).sum(axis=1).argmin())
        ok += int(demos[idx].regime == ep.regime)
    return ok / float(max(1, len(query)))


# ---------------------------------------------------------------------------
# 4 Deterministic Structural Anchors
# ---------------------------------------------------------------------------


def run_deterministic_anchors() -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Verify exact orthogonality, causality, dedup/saturation, task-ID blindness, and immutability."""
    from mqr.jepa.benchmark_v2 import (
        PushCubeV2Config,
        PushCubeV2Env,
        ReacherV2Config,
        ReacherV2Env,
        REACHER_V2_SHIFTS,
        TwoRoomV2Config,
        TwoRoomV2Env,
        audit_dataset_integrity,
        eval_lookup_baseline,
        generate_pushcube_v2_dataset,
        generate_reacher_v2_dataset,
        generate_tworoom_v2_dataset,
    )
    from mqr.jepa.sota_baselines_v2 import SharedBackboneConfig, build_shared_encoder_projector, count_parameters
    from mqr.jepa.zero_adapt import adapt_fewshot_v2, adapt_zero_expert, collect_unlabeled_target_rollouts
    from mqr.jepa.zero_continual import CompactRegimeAdapter, SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion import (
        DynamicsSurpriseRing,
        EventClockedOrthogonalRing,
        MQRJEPAZeroConfig,
        MQRJEPAZeroWorldModel,
        cyclic_givens_matrix,
    )

    scores: Dict[str, float] = {}
    details: Dict[str, Any] = {}

    # 1) Dual-Ring fp64 orthogonality + live-vs-sequence exact causality parity + recipe parity
    torch.manual_seed(9001)
    ring_g = EventClockedOrthogonalRing(latent_dim=16, state_dim=16, param_mode="cyclic_givens")
    ring_c = EventClockedOrthogonalRing(latent_dim=16, state_dim=16, param_mode="cayley")
    ring_d = DynamicsSurpriseRing(latent_dim=16, action_dim=2, dyn_dim=8)
    err_g = float(ring_g.orthogonality_error())
    err_c = float(ring_c.orthogonality_error())
    err_d = float(ring_d.orthogonality_error())

    # Verify det(Q) == +1 on cyclic Givens in fp64
    th_e = torch.randn(4, 8, dtype=torch.float64)
    th_o = torch.randn(4, 8, dtype=torch.float64)
    q_mats = cyclic_givens_matrix(th_e, th_o)
    det_err = float((torch.linalg.det(q_mats) - 1.0).abs().max().item())

    # Verify live step_online_rings == vectorized forward_sequence causality parity
    recipe12 = SharedBackboneConfig(obs_dim=12, action_dim=2)
    enc12, proj12 = build_shared_encoder_projector(recipe12)
    zcfg12 = MQRJEPAZeroConfig.from_shared_recipe(recipe12)
    zm = MQRJEPAZeroWorldModel(zcfg12, encoder=enc12, projector=proj12).eval()
    obs_seq = torch.randn(2, 10, 12)
    act_seq = torch.randn(2, 10, 2).clamp(-1.0, 1.0)
    with torch.no_grad():
        seq_out = zm.forward_sequence(obs_seq, act_seq)
        st = zm.reset_episode_memory(2)
        h_m_live, h_d_live = [], []
        zeros_a = torch.zeros(2, 2)
        for t in range(10):
            pa = zeros_a if t == 0 else act_seq[:, t - 1]
            _, _, st, _ = zm.step_online_rings(obs_seq[:, t], pa, st)
            h_m_live.append(st.h_mem)
            h_d_live.append(st.h_dyn)
        parity_mem = float((torch.stack(h_m_live, dim=1) - seq_out["h_mem_seq"]).abs().max().item())
        parity_dyn = float((torch.stack(h_d_live, dim=1) - seq_out["h_dyn_seq"]).abs().max().item())
    n_params = count_parameters(zm)

    a1_ok = (
        err_g < 1e-12
        and err_c < 1e-12
        and err_d < 1e-12
        and det_err < 1e-12
        and parity_mem < 1e-5
        and parity_dyn < 1e-5
        and n_params <= 32000
    )
    scores["anchor_v2_dual_ring_ortho"] = 1.0 if a1_ok else 0.0
    details["anchor_v2_dual_ring_ortho"] = {
        "err_cyclic_givens": err_g,
        "err_cayley": err_c,
        "err_surprise_ring": err_d,
        "det_err": det_err,
        "live_vs_seq_mem_err": parity_mem,
        "live_vs_seq_dyn_err": parity_dyn,
        "param_count": n_params,
        "passed": a1_ok,
    }

    # 2) Dedup + Trivial-Lookup & Quadratic-Bag Saturation Gate (including task_id=2 temporal-order!)
    tr_t0 = generate_tworoom_v2_dataset(99011, 64, TwoRoomV2Config(mode="po_dynamic", delay=16), task_id=0)
    ev_t0 = generate_tworoom_v2_dataset(99012, 24, TwoRoomV2Config(mode="po_dynamic", delay=16), task_id=0)
    ev_t0_64 = generate_tworoom_v2_dataset(99013, 24, TwoRoomV2Config(mode="po_dynamic", delay=64), task_id=0)
    tr_t2 = generate_tworoom_v2_dataset(99014, 64, TwoRoomV2Config(mode="po_dynamic", delay=16), task_id=2)
    ev_t2 = generate_tworoom_v2_dataset(99015, 24, TwoRoomV2Config(mode="po_dynamic", delay=16), task_id=2)
    tr_r = generate_reacher_v2_dataset(99016, 48, ReacherV2Config(mode="po_dynamic", delay=16), task_id=0)
    ev_r = generate_reacher_v2_dataset(99017, 20, ReacherV2Config(mode="po_dynamic", delay=16), task_id=0)
    tr_p = generate_pushcube_v2_dataset(99018, 48, PushCubeV2Config(mode="po_dynamic", delay=16), task_id=0)
    ev_p = generate_pushcube_v2_dataset(99019, 20, PushCubeV2Config(mode="po_dynamic", delay=16), task_id=0)

    audit_dataset_integrity(tr_t0, ev_t0, require_unique_paths=True)
    audit_dataset_integrity(tr_t0, ev_t0_64, require_unique_paths=True)
    audit_dataset_integrity(tr_t2, ev_t2, require_unique_paths=True)
    audit_dataset_integrity(tr_r, ev_r, require_unique_paths=True)
    audit_dataset_integrity(tr_p, ev_p, require_unique_paths=True)

    env_tr16 = TwoRoomV2Env(TwoRoomV2Config(mode="po_dynamic", delay=16))
    pk_t0 = eval_lookup_baseline(env_tr16, tr_t0, ev_t0, feature_kind="peak")
    em_t0 = eval_lookup_baseline(env_tr16, tr_t0, ev_t0, feature_kind="ema_latch")
    pk_t2 = eval_lookup_baseline(env_tr16, tr_t2, ev_t2, feature_kind="peak")
    qb_t2 = _eval_quad_bag_1nn(tr_t2, ev_t2)

    a2_ok = (
        pk_t0["success_rate"] <= 0.62
        and pk_t0["regime_match_rate"] <= 0.62
        and em_t0["success_rate"] <= 0.62
        and pk_t2["regime_match_rate"] <= 0.62
        and qb_t2 <= 0.62
    )
    scores["anchor_v2_saturation_and_dedup"] = 1.0 if a2_ok else 0.0
    details["anchor_v2_saturation_and_dedup"] = {
        "pk_t0": pk_t0,
        "em_t0": em_t0,
        "pk_t2": pk_t2,
        "quad_bag_t2_regime": qb_t2,
        "passed": a2_ok,
    }

    # 3) Task-ID-Free Continual Blindness & <=128 Parameter Cap Enforcement
    cfg_r, enc_r, proj_r = _build_parity_zero_model_kwargs(ReacherV2Config().obs_dim, seed=9003)
    m_r = MQRJEPAZeroWorldModel(cfg_r, encoder=enc_r, projector=proj_r).eval()
    bank = SurpriseRoutedContinualBank(m_r)
    ad_flip = CompactRegimeAdapter(
        name="polar_invert",
        action_dim=2,
        latent_dim=cfg_r.latent_dim,
        m_fwd=-torch.eye(2),
        d_fwd=torch.zeros(2),
        w_ctrl=-torch.eye(2),
        b_ctrl=torch.zeros(2),
    )
    bank.register_adapter("polar_invert", ad_flip)
    cap_enforced = False
    try:
        bad_ad = CompactRegimeAdapter(name="too_big", action_dim=2, latent_dim=cfg_r.latent_dim, extra_param_count=200)
        bank.register_adapter("too_big", bad_ad)
    except ValueError:
        cap_enforced = True

    ep_r = generate_reacher_v2_dataset(99031, 1, ReacherV2Config(mode="markov"))[0]
    env_r = ReacherV2Env(ReacherV2Config(mode="markov"))
    out_nom = bank.rollout_task_id_free(env_r, ep_r, true_regime="nominal", seed=77)
    out_pol = bank.rollout_task_id_free(env_r, ep_r, true_regime="polar_invert", seed=77)
    blind_ok = (
        out_nom["routed_name"] == out_pol["routed_name"]
        and abs(out_nom["final_dist"] - out_pol["final_dist"]) < 1e-9
        and out_nom["steps"] == out_pol["steps"]
        and out_nom["surprises"] == out_pol["surprises"]
        and ad_flip.param_count() <= 128
        and cap_enforced
    )
    scores["anchor_v2_task_id_free_blindness"] = 1.0 if blind_ok else 0.0
    details["anchor_v2_task_id_free_blindness"] = {
        "routed_name": out_nom["routed_name"],
        "final_dist_diff": abs(out_nom["final_dist"] - out_pol["final_dist"]),
        "param_count": ad_flip.param_count(),
        "cap_enforced": cap_enforced,
        "passed": blind_ok,
    }

    # 4) Zero-Expert NaN-Scrubbing Proof & Frozen Backbone Immutability
    before_params = [p.detach().clone() for p in m_r.parameters()]
    shift_cfg = ReacherV2Config(mode="markov", **REACHER_V2_SHIFTS["coupled_drift"])
    shift_env = ReacherV2Env(shift_cfg)
    raw_specs = generate_reacher_v2_dataset(99041, 4, shift_cfg)
    scrubbed_specs = _scrub_expert_labels(raw_specs)
    unlab = collect_unlabeled_target_rollouts(m_r, shift_env, scrubbed_specs, seed=99042)
    ad_k0 = adapt_zero_expert(m_r, unlab, seed=99043)
    ad_k4 = adapt_fewshot_v2(m_r, raw_specs, seed=99044)
    comp_k0 = ad_k0.to_compact_adapter("coupled_drift")
    comp_k4 = ad_k4.to_compact_adapter("coupled_drift_k4")

    max_param_diff = max(float((p0 - p1).abs().max().item()) for p0, p1 in zip(before_params, m_r.parameters()))
    finite_k0 = bool(torch.isfinite(ad_k0.m_mat).all() and torch.isfinite(ad_k0.d_vec).all())
    finite_k4 = bool(torch.isfinite(ad_k4.m_mat).all() and torch.isfinite(ad_k4.d_vec).all())
    a4_ok = (
        max_param_diff < 1e-9
        and finite_k0
        and finite_k4
        and comp_k0.param_count() <= 128
        and comp_k4.param_count() <= 128
    )
    scores["anchor_v2_zero_expert_and_immutability"] = 1.0 if a4_ok else 0.0
    details["anchor_v2_zero_expert_and_immutability"] = {
        "max_param_diff": max_param_diff,
        "finite_k0": finite_k0,
        "finite_k4": finite_k4,
        "k0_compact_params": comp_k0.param_count(),
        "k4_compact_params": comp_k4.param_count(),
        "passed": a4_ok,
    }
    return scores, details


# ---------------------------------------------------------------------------
# 7 Parallel Per-Seed Job Workers (14 Hard Non-Saturated Robotics Families)
# ---------------------------------------------------------------------------


def _job_po_tworoom_t0(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    from mqr.jepa.benchmark_v2 import TwoRoomV2Config, TwoRoomV2Env, audit_dataset_integrity, generate_tworoom_v2_dataset
    from mqr.jepa.zero_fusion import evaluate_zero_world_model, train_zero_world_model

    t0 = time.perf_counter()
    cfg16 = TwoRoomV2Config(mode="po_dynamic", delay=16)
    cfg64 = TwoRoomV2Config(mode="po_dynamic", delay=64)
    tr = generate_tworoom_v2_dataset(seed * 1000 + 11, 120, cfg16, task_id=0)
    ev16 = generate_tworoom_v2_dataset(seed * 1000 + 12, 24, cfg16, task_id=0)
    ev64 = generate_tworoom_v2_dataset(seed * 1000 + 13, 24, cfg64, task_id=0)
    audit_dataset_integrity(tr, ev16, require_unique_paths=True)
    audit_dataset_integrity(tr, ev64, require_unique_paths=True)

    mcfg, enc, proj = _build_parity_zero_model_kwargs(cfg16.obs_dim, seed=seed * 10 + 1)
    model = train_zero_world_model(tr, mcfg, seed=seed * 10 + 1, steps=300, batch_size=24, lr=3e-3, encoder=enc, projector=proj)
    r16 = evaluate_zero_world_model(model, TwoRoomV2Env(cfg16), ev16, mode="direct", seed=seed + 101)
    r64 = evaluate_zero_world_model(model, TwoRoomV2Env(cfg64), ev64, mode="direct", seed=seed + 102)

    return (
        seed,
        {
            f"po_tworoom_t0_L16@{seed}": float(r16["success_rate"]),
            f"po_tworoom_t0_16to64@{seed}": float(r64["success_rate"]),
        },
        {
            "po_tworoom_t0": {
                "L16": r16,
                "16to64": r64,
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


def _job_po_tworoom_t2_order(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    from mqr.jepa.benchmark_v2 import TwoRoomV2Config, TwoRoomV2Env, audit_dataset_integrity, generate_tworoom_v2_dataset
    from mqr.jepa.zero_fusion import evaluate_zero_world_model, train_zero_world_model

    t0 = time.perf_counter()
    cfg16 = TwoRoomV2Config(mode="po_dynamic", delay=16)
    cfg64 = TwoRoomV2Config(mode="po_dynamic", delay=64)
    tr = generate_tworoom_v2_dataset(seed * 1000 + 21, 144, cfg16, task_id=2)
    ev16 = generate_tworoom_v2_dataset(seed * 1000 + 22, 24, cfg16, task_id=2)
    ev64 = generate_tworoom_v2_dataset(seed * 1000 + 23, 24, cfg64, task_id=2)
    audit_dataset_integrity(tr, ev16, require_unique_paths=True)
    audit_dataset_integrity(tr, ev64, require_unique_paths=True)

    mcfg, enc, proj = _build_parity_zero_model_kwargs(cfg16.obs_dim, seed=seed * 10 + 2)
    model = train_zero_world_model(tr, mcfg, seed=seed * 10 + 2, steps=340, batch_size=24, lr=3e-3, encoder=enc, projector=proj)
    r16 = evaluate_zero_world_model(model, TwoRoomV2Env(cfg16), ev16, mode="direct", seed=seed + 201)
    r64 = evaluate_zero_world_model(model, TwoRoomV2Env(cfg64), ev64, mode="direct", seed=seed + 202)

    return (
        seed,
        {
            f"po_tworoom_t2_order_L16@{seed}": float(r16["success_rate"]),
            f"po_tworoom_t2_order_16to64@{seed}": float(r64["success_rate"]),
        },
        {
            "po_tworoom_t2_order": {
                "L16": r16,
                "16to64": r64,
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


def _job_po_reacher_t0(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    from mqr.jepa.benchmark_v2 import ReacherV2Config, ReacherV2Env, audit_dataset_integrity, generate_reacher_v2_dataset
    from mqr.jepa.zero_fusion import evaluate_zero_world_model, train_zero_world_model

    t0 = time.perf_counter()
    cfg16 = ReacherV2Config(mode="po_dynamic", delay=16)
    cfg64 = ReacherV2Config(mode="po_dynamic", delay=64)
    tr = generate_reacher_v2_dataset(seed * 1000 + 31, 120, cfg16, task_id=0)
    ev16 = generate_reacher_v2_dataset(seed * 1000 + 32, 24, cfg16, task_id=0)
    ev64 = generate_reacher_v2_dataset(seed * 1000 + 33, 24, cfg64, task_id=0)
    audit_dataset_integrity(tr, ev16, require_unique_paths=True)
    audit_dataset_integrity(tr, ev64, require_unique_paths=True)

    mcfg, enc, proj = _build_parity_zero_model_kwargs(cfg16.obs_dim, seed=seed * 10 + 3)
    model = train_zero_world_model(tr, mcfg, seed=seed * 10 + 3, steps=300, batch_size=24, lr=3e-3, encoder=enc, projector=proj)
    r16 = evaluate_zero_world_model(model, ReacherV2Env(cfg16), ev16, mode="direct", seed=seed + 301)
    r64 = evaluate_zero_world_model(model, ReacherV2Env(cfg64), ev64, mode="direct", seed=seed + 302)
    mean_sr = 0.5 * (float(r16["success_rate"]) + float(r64["success_rate"]))

    return (
        seed,
        {f"po_reacher_t0_L16_64@{seed}": mean_sr},
        {
            "po_reacher_t0": {
                "L16": r16,
                "16to64": r64,
                "mean_success": mean_sr,
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


def _job_po_pushcube_t0(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    from mqr.jepa.benchmark_v2 import PushCubeV2Config, PushCubeV2Env, audit_dataset_integrity, generate_pushcube_v2_dataset
    from mqr.jepa.zero_fusion import evaluate_zero_world_model, train_zero_world_model

    t0 = time.perf_counter()
    cfg16 = PushCubeV2Config(mode="po_dynamic", delay=16)
    cfg64 = PushCubeV2Config(mode="po_dynamic", delay=64)
    tr = generate_pushcube_v2_dataset(seed * 1000 + 41, 120, cfg16, task_id=0)
    ev16 = generate_pushcube_v2_dataset(seed * 1000 + 42, 24, cfg16, task_id=0)
    ev64 = generate_pushcube_v2_dataset(seed * 1000 + 43, 24, cfg64, task_id=0)
    audit_dataset_integrity(tr, ev16, require_unique_paths=True)
    audit_dataset_integrity(tr, ev64, require_unique_paths=True)

    mcfg, enc, proj = _build_parity_zero_model_kwargs(cfg16.obs_dim, seed=seed * 10 + 4)
    model = train_zero_world_model(tr, mcfg, seed=seed * 10 + 4, steps=300, batch_size=24, lr=3e-3, encoder=enc, projector=proj)
    r16 = evaluate_zero_world_model(model, PushCubeV2Env(cfg16), ev16, mode="direct", seed=seed + 401)
    r64 = evaluate_zero_world_model(model, PushCubeV2Env(cfg64), ev64, mode="direct", seed=seed + 402)
    mean_sr = 0.5 * (float(r16["success_rate"]) + float(r64["success_rate"]))

    return (
        seed,
        {f"po_pushcube_t0_L16_64@{seed}": mean_sr},
        {
            "po_pushcube_t0": {
                "L16": r16,
                "16to64": r64,
                "mean_success": mean_sr,
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


def _job_reacher_adapt_continual(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    from mqr.jepa.benchmark_v2 import (
        REACHER_V2_SHIFTS,
        ReacherV2Config,
        ReacherV2Env,
        audit_dataset_integrity,
        generate_reacher_v2_dataset,
    )
    from mqr.jepa.zero_adapt import adapt_fewshot_v2, adapt_zero_expert, collect_unlabeled_target_rollouts
    from mqr.jepa.zero_continual import SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion import evaluate_zero_world_model, train_zero_world_model

    t0 = time.perf_counter()
    nom_cfg = ReacherV2Config(mode="markov")
    tr_nom = generate_reacher_v2_dataset(seed * 1000 + 501, 96, nom_cfg)
    ev_nom = generate_reacher_v2_dataset(seed * 1000 + 502, 20, nom_cfg)
    audit_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)
    expl = _collect_nominal_exploratory_transitions("reacher", seed * 1000 + 503)

    mcfg, enc, proj = _build_parity_zero_model_kwargs(nom_cfg.obs_dim, seed=seed * 10 + 5)
    model = train_zero_world_model(
        tr_nom, mcfg, seed=seed * 10 + 5, steps=280, batch_size=24, lr=3e-3,
        exploratory_transitions=expl, encoder=enc, projector=proj,
    )
    nom_solo = evaluate_zero_world_model(model, ReacherV2Env(nom_cfg), ev_nom, mode="direct", seed=seed + 500)

    # Zero-Expert K=0 shifts (labels structurally scrubbed to NaN!)
    k0_shifts = ("coupled_drift", "heavy_damped", "polar_invert", "damping_3x")
    k0_res: Dict[str, Any] = {}
    k0_adapters: Dict[str, Any] = {}
    k0_eval_sets: Dict[str, Tuple[Any, Sequence[Any]]] = {"nominal": (ReacherV2Env(nom_cfg), ev_nom)}

    for idx, sname in enumerate(k0_shifts):
        scfg = ReacherV2Config(mode="markov", **REACHER_V2_SHIFTS[sname])
        senv = ReacherV2Env(scfg)
        sup_raw = generate_reacher_v2_dataset(seed * 1000 + 510 + idx * 2, 6, scfg)
        qry = generate_reacher_v2_dataset(seed * 1000 + 511 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup_raw, qry, require_unique_paths=True)
        unlab = collect_unlabeled_target_rollouts(model, senv, _scrub_expert_labels(sup_raw), seed=seed * 100 + 50 + idx)
        ad = adapt_zero_expert(model, unlab, seed=seed * 100 + 60 + idx)
        ev_m = _eval_adapter_closed_loop(ad, senv, qry)
        ev_m["adapt_ms"] = float(ad.diagnostics().get("adapt_ms", 0.0))
        ev_m["selected_group"] = str(ad.selected_group)
        k0_res[sname] = ev_m
        k0_adapters[sname] = ad
        if sname in ("coupled_drift", "heavy_damped", "polar_invert"):
            k0_eval_sets[sname] = (senv, qry)

    zero_k0_mean = float(np.mean([k0_res[k]["success_rate"] for k in k0_shifts]))

    # Few-Shot K=4 shifts
    fs_shifts = ("coupled_drift", "heavy_damped", "polar_invert", "combined_ood")
    fs_res: Dict[str, Any] = {}
    for idx, sname in enumerate(fs_shifts):
        scfg = ReacherV2Config(mode="markov", **REACHER_V2_SHIFTS[sname])
        senv = ReacherV2Env(scfg)
        sup = generate_reacher_v2_dataset(seed * 1000 + 530 + idx * 2, 4, scfg)
        qry = generate_reacher_v2_dataset(seed * 1000 + 531 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup, qry, require_unique_paths=True)
        ad = adapt_fewshot_v2(model, sup, seed=seed * 100 + 70 + idx)
        ev_m = _eval_adapter_closed_loop(ad, senv, qry)
        ev_m["adapt_ms"] = float(ad.diagnostics().get("adapt_ms", 0.0))
        ev_m["selected_group"] = str(ad.selected_group)
        ev_m["res_kind"] = str(ad.res_kind)
        fs_res[sname] = ev_m

    fs_k4_mean = float(np.mean([fs_res[k]["success_rate"] for k in fs_shifts]))

    # Task-ID-Free Continual Bank using <=128p zero-expert compact adapters
    bank = SurpriseRoutedContinualBank(model)
    bank.calibrate_nominal_surprise(tr_nom[:32])
    for sname in ("coupled_drift", "heavy_damped", "polar_invert"):
        comp = k0_adapters[sname].to_compact_adapter(sname)
        bank.register_adapter(sname, comp)

    cont = bank.evaluate_mixed_continual_stream(
        k0_eval_sets,
        nominal_key="nominal",
        nominal_solo_success=float(nom_solo["success_rate"]),
        seed=seed * 100 + 90,
    )
    retention_term = max(0.0, 1.0 - float(cont["true_task_id_free_f_old"]) - float(cont["old_false_activation_rate"]))
    cont_score = (
        0.40 * float(cont["shifted_success_mean"])
        + 0.30 * float(cont["regime_routing_acc"])
        + 0.30 * retention_term
    )

    return (
        seed,
        {
            f"zero_reacher_k0@{seed}": zero_k0_mean,
            f"fs_reacher_phys_k4@{seed}": fs_k4_mean,
            f"continual_reacher_taskid_free@{seed}": float(cont_score),
        },
        {
            "reacher_adapt_continual": {
                "nominal_solo": nom_solo,
                "zero_k0": k0_res,
                "fs_k4": fs_res,
                "continual": cont,
                "continual_score": float(cont_score),
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


def _job_pushcube_adapt_continual(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    from mqr.jepa.benchmark_v2 import (
        PUSHCUBE_V2_SHIFTS,
        PushCubeV2Config,
        PushCubeV2Env,
        audit_dataset_integrity,
        generate_pushcube_v2_dataset,
    )
    from mqr.jepa.zero_adapt import adapt_fewshot_v2, adapt_zero_expert, collect_unlabeled_target_rollouts
    from mqr.jepa.zero_continual import SurpriseRoutedContinualBank
    from mqr.jepa.zero_fusion import evaluate_zero_world_model, train_zero_world_model

    t0 = time.perf_counter()
    nom_cfg = PushCubeV2Config(mode="markov")
    tr_nom = generate_pushcube_v2_dataset(seed * 1000 + 601, 112, nom_cfg)
    ev_nom = generate_pushcube_v2_dataset(seed * 1000 + 602, 20, nom_cfg)
    audit_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)
    expl = _collect_nominal_exploratory_transitions("pushcube", seed * 1000 + 603)

    mcfg, enc, proj = _build_parity_zero_model_kwargs(nom_cfg.obs_dim, seed=seed * 10 + 6)
    model = train_zero_world_model(
        tr_nom, mcfg, seed=seed * 10 + 6, steps=300, batch_size=24, lr=3e-3,
        exploratory_transitions=expl, encoder=enc, projector=proj,
    )
    nom_solo = evaluate_zero_world_model(model, PushCubeV2Env(nom_cfg), ev_nom, mode="direct", seed=seed + 600)

    # Zero-Expert K=0 shifts including bimodal heavy_rubber & slippery_ice + decomposed single-factor shifts
    k0_shifts = ("heavy_rubber", "slippery_ice", "mass_4x", "friction_2.3x", "biased_asymmetric")
    k0_res: Dict[str, Any] = {}
    k0_adapters: Dict[str, Any] = {}
    k0_eval_sets: Dict[str, Tuple[Any, Sequence[Any]]] = {"nominal": (PushCubeV2Env(nom_cfg), ev_nom)}

    for idx, sname in enumerate(k0_shifts):
        scfg = PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS[sname])
        senv = PushCubeV2Env(scfg)
        sup_raw = generate_pushcube_v2_dataset(seed * 1000 + 610 + idx * 2, 6, scfg)
        qry = generate_pushcube_v2_dataset(seed * 1000 + 611 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup_raw, qry, require_unique_paths=True)
        unlab = collect_unlabeled_target_rollouts(model, senv, _scrub_expert_labels(sup_raw), seed=seed * 100 + 150 + idx)
        ad = adapt_zero_expert(model, unlab, seed=seed * 100 + 160 + idx)
        ev_m = _eval_adapter_closed_loop(ad, senv, qry)
        ev_m["adapt_ms"] = float(ad.diagnostics().get("adapt_ms", 0.0))
        ev_m["selected_group"] = str(ad.selected_group)
        k0_res[sname] = ev_m
        k0_adapters[sname] = ad
        if sname in ("heavy_rubber", "biased_asymmetric"):
            k0_eval_sets[sname] = (senv, qry)

    # Also fit polar_invert K=0 for continual routing diversity
    pol_cfg = PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS["polar_invert"])
    pol_env = PushCubeV2Env(pol_cfg)
    pol_sup = generate_pushcube_v2_dataset(seed * 1000 + 626, 6, pol_cfg)
    pol_qry = generate_pushcube_v2_dataset(seed * 1000 + 627, 20, pol_cfg)
    audit_dataset_integrity(pol_sup, pol_qry, require_unique_paths=True)
    pol_unlab = collect_unlabeled_target_rollouts(model, pol_env, _scrub_expert_labels(pol_sup), seed=seed * 100 + 159)
    k0_adapters["polar_invert"] = adapt_zero_expert(model, pol_unlab, seed=seed * 100 + 169)
    k0_eval_sets["polar_invert"] = (pol_env, pol_qry)

    zero_k0_mean = float(np.mean([k0_res[k]["success_rate"] for k in k0_shifts]))

    # Few-Shot K=4 shifts
    fs_shifts = ("heavy_rubber", "slippery_ice", "biased_asymmetric", "combined_ood")
    fs_res: Dict[str, Any] = {}
    for idx, sname in enumerate(fs_shifts):
        scfg = PushCubeV2Config(mode="markov", **PUSHCUBE_V2_SHIFTS[sname])
        senv = PushCubeV2Env(scfg)
        sup = generate_pushcube_v2_dataset(seed * 1000 + 630 + idx * 2, 4, scfg)
        qry = generate_pushcube_v2_dataset(seed * 1000 + 631 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup, qry, require_unique_paths=True)
        ad = adapt_fewshot_v2(model, sup, seed=seed * 100 + 170 + idx)
        ev_m = _eval_adapter_closed_loop(ad, senv, qry)
        ev_m["adapt_ms"] = float(ad.diagnostics().get("adapt_ms", 0.0))
        ev_m["selected_group"] = str(ad.selected_group)
        ev_m["res_kind"] = str(ad.res_kind)
        fs_res[sname] = ev_m

    fs_k4_mean = float(np.mean([fs_res[k]["success_rate"] for k in fs_shifts]))

    # Task-ID-Free Continual Bank on PushCube-v2 (stresses bimodal heavy_rubber inside bank!)
    bank = SurpriseRoutedContinualBank(model)
    bank.calibrate_nominal_surprise(tr_nom[:32])
    for sname in ("heavy_rubber", "biased_asymmetric", "polar_invert"):
        comp = k0_adapters[sname].to_compact_adapter(sname)
        bank.register_adapter(sname, comp)

    cont = bank.evaluate_mixed_continual_stream(
        k0_eval_sets,
        nominal_key="nominal",
        nominal_solo_success=float(nom_solo["success_rate"]),
        seed=seed * 100 + 190,
    )
    retention_term = max(0.0, 1.0 - float(cont["true_task_id_free_f_old"]) - float(cont["old_false_activation_rate"]))
    cont_score = (
        0.40 * float(cont["shifted_success_mean"])
        + 0.30 * float(cont["regime_routing_acc"])
        + 0.30 * retention_term
    )

    return (
        seed,
        {
            f"zero_pushcube_k0@{seed}": zero_k0_mean,
            f"fs_pushcube_phys_k4@{seed}": fs_k4_mean,
            f"continual_pushcube_taskid_free@{seed}": float(cont_score),
        },
        {
            "pushcube_adapt_continual": {
                "nominal_solo": nom_solo,
                "zero_k0": k0_res,
                "fs_k4": fs_res,
                "continual": cont,
                "continual_score": float(cont_score),
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


def _job_tworoom_adapt(seed: int) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    from mqr.jepa.benchmark_v2 import (
        TWOROOM_V2_SHIFTS,
        TwoRoomV2Config,
        TwoRoomV2Env,
        audit_dataset_integrity,
        generate_tworoom_v2_dataset,
    )
    from mqr.jepa.zero_adapt import adapt_fewshot_v2, adapt_zero_expert, collect_unlabeled_target_rollouts
    from mqr.jepa.zero_fusion import evaluate_zero_world_model, train_zero_world_model

    t0 = time.perf_counter()
    nom_cfg = TwoRoomV2Config(mode="markov")
    tr_nom = generate_tworoom_v2_dataset(seed * 1000 + 701, 96, nom_cfg)
    ev_nom = generate_tworoom_v2_dataset(seed * 1000 + 702, 20, nom_cfg)
    audit_dataset_integrity(tr_nom, ev_nom, require_unique_paths=True)
    expl = _collect_nominal_exploratory_transitions("tworoom", seed * 1000 + 703)

    mcfg, enc, proj = _build_parity_zero_model_kwargs(nom_cfg.obs_dim, seed=seed * 10 + 7)
    model = train_zero_world_model(
        tr_nom, mcfg, seed=seed * 10 + 7, steps=280, batch_size=24, lr=3e-3,
        exploratory_transitions=expl, encoder=enc, projector=proj,
    )
    nom_solo = evaluate_zero_world_model(model, TwoRoomV2Env(nom_cfg), ev_nom, mode="direct", seed=seed + 700)

    # Zero-Expert K=0 shifts
    k0_shifts = ("phys_gear_bias", "polar_invert", "damping_3x", "combined_ood")
    k0_res: Dict[str, Any] = {}
    for idx, sname in enumerate(k0_shifts):
        scfg = TwoRoomV2Config(mode="markov", **TWOROOM_V2_SHIFTS[sname])
        senv = TwoRoomV2Env(scfg)
        sup_raw = generate_tworoom_v2_dataset(seed * 1000 + 710 + idx * 2, 6, scfg)
        qry = generate_tworoom_v2_dataset(seed * 1000 + 711 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup_raw, qry, require_unique_paths=True)
        unlab = collect_unlabeled_target_rollouts(model, senv, _scrub_expert_labels(sup_raw), seed=seed * 100 + 250 + idx)
        ad = adapt_zero_expert(model, unlab, seed=seed * 100 + 260 + idx)
        ev_m = _eval_adapter_closed_loop(ad, senv, qry)
        ev_m["adapt_ms"] = float(ad.diagnostics().get("adapt_ms", 0.0))
        ev_m["selected_group"] = str(ad.selected_group)
        k0_res[sname] = ev_m

    zero_k0_mean = float(np.mean([k0_res[k]["success_rate"] for k in k0_shifts]))

    # Few-Shot K=4 shifts (includes geom_asymmetric!)
    fs_shifts = ("geom_asymmetric", "phys_gear_bias", "combined_ood")
    fs_res: Dict[str, Any] = {}
    for idx, sname in enumerate(fs_shifts):
        scfg = TwoRoomV2Config(mode="markov", **TWOROOM_V2_SHIFTS[sname])
        senv = TwoRoomV2Env(scfg)
        sup = generate_tworoom_v2_dataset(seed * 1000 + 730 + idx * 2, 4, scfg)
        qry = generate_tworoom_v2_dataset(seed * 1000 + 731 + idx * 2, 20, scfg)
        audit_dataset_integrity(sup, qry, require_unique_paths=True)
        ad = adapt_fewshot_v2(model, sup, seed=seed * 100 + 270 + idx)
        ev_m = _eval_adapter_closed_loop(ad, senv, qry)
        ev_m["adapt_ms"] = float(ad.diagnostics().get("adapt_ms", 0.0))
        ev_m["selected_group"] = str(ad.selected_group)
        ev_m["res_kind"] = str(ad.res_kind)
        fs_res[sname] = ev_m

    fs_k4_mean = float(np.mean([fs_res[k]["success_rate"] for k in fs_shifts]))

    return (
        seed,
        {
            f"zero_tworoom_k0@{seed}": zero_k0_mean,
            f"fs_tworoom_shift_k4@{seed}": fs_k4_mean,
        },
        {
            "tworoom_adapt": {
                "nominal_solo": nom_solo,
                "zero_k0": k0_res,
                "fs_k4": fs_res,
                "elapsed_s": time.perf_counter() - t0,
            }
        },
    )


JOB_DISPATCH = (
    ("po_tworoom_t0", _job_po_tworoom_t0),
    ("po_tworoom_t2_order", _job_po_tworoom_t2_order),
    ("po_reacher_t0", _job_po_reacher_t0),
    ("po_pushcube_t0", _job_po_pushcube_t0),
    ("reacher_adapt_continual", _job_reacher_adapt_continual),
    ("pushcube_adapt_continual", _job_pushcube_adapt_continual),
    ("tworoom_adapt", _job_tworoom_adapt),
)


def _run_job_wrapper(job_idx: int, seed: int) -> Tuple[str, int, Dict[str, float], Dict[str, Any]]:
    name, fn = JOB_DISPATCH[job_idx]
    s, sc, det = fn(seed)
    return name, s, sc, det


# ---------------------------------------------------------------------------
# Exact Seed-Clustered Sign-Flip Permutation & Holm-Bonferroni Statistics
# ---------------------------------------------------------------------------


def exact_seed_clustered_stats(
    diffs: Sequence[float],
    *,
    n_boot: int = 10000,
    boot_seed: int = 0,
) -> Dict[str, Any]:
    """Compute exact sign-flip permutation p-values (all ``2^N`` flips) + paired bootstrap 95% CI."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n_seeds": 0, "mean_delta": 0.0, "p_one_sided": 1.0, "p_two_sided": 1.0, "ci95_low": 0.0, "ci95_high": 0.0}
    obs = float(arr.mean())
    if n <= 16:
        # Exact enumeration over all 2^N sign flips
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        perm_means = (signs * arr[None, :]).mean(axis=1)
        p_one = float(np.mean(perm_means >= obs - 1e-12))
        p_two = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-12))
    else:
        rng_p = np.random.default_rng(boot_seed + 17)
        signs = rng_p.choice([-1.0, 1.0], size=(20000, n))
        perm_means = (signs * arr[None, :]).mean(axis=1)
        p_one = float((1 + np.sum(perm_means >= obs - 1e-12)) / (20001.0))
        p_two = float((1 + np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) / (20001.0))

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
    """Step-down Holm-Bonferroni family-wise error adjustment."""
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
    """Compare candidate vs reference using exact seed-clustered permutation tests & Holm-Bonferroni."""
    if ref_full["split"] != cand_full["split"]:
        raise ValueError(f"Split mismatch: ref={ref_full['split']} vs cand={cand_full['split']}")
    seeds = list(ref_full["seeds"])
    if seeds != list(cand_full["seeds"]):
        raise ValueError(f"Seed mismatch: ref={seeds} vs cand={cand_full['seeds']}")

    ref_pc = ref_full["per_case"]
    cand_pc = cand_full["per_case"]

    # Overall seed-clustered vector (1 independent scalar per seed across all 14 families!)
    ref_seed_means, cand_seed_means, overall_diffs = [], [], []
    for s in seeds:
        r_vals = [float(ref_pc[f"{fam}@{s}"]) for fam in ALL_FAMILIES]
        c_vals = [float(cand_pc[f"{fam}@{s}"]) for fam in ALL_FAMILIES]
        rm, cm = float(np.mean(r_vals)), float(np.mean(c_vals))
        ref_seed_means.append(rm)
        cand_seed_means.append(cm)
        overall_diffs.append(cm - rm)

    overall_stats = exact_seed_clustered_stats(overall_diffs)
    overall_stats["ref_mean"] = float(np.mean(ref_seed_means))
    overall_stats["cand_mean"] = float(np.mean(cand_seed_means))

    # Pillar-level seed-clustered stats + Holm-Bonferroni across 4 pillars
    pillar_raw: Dict[str, Dict[str, Any]] = {}
    pillar_p1: Dict[str, float] = {}
    pillar_p2: Dict[str, float] = {}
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
        pillar_p1[pname] = st["p_one_sided"]
        pillar_p2[pname] = st["p_two_sided"]

    ph1 = holm_bonferroni_adjust(pillar_p1)
    ph2 = holm_bonferroni_adjust(pillar_p2)
    for pname in pillar_raw:
        pillar_raw[pname]["p_holm_one_sided"] = ph1[pname]
        pillar_raw[pname]["p_holm_two_sided"] = ph2[pname]

    # Per-family seed-clustered stats + Holm-Bonferroni across 14 families
    fam_raw: Dict[str, Dict[str, Any]] = {}
    fam_p1: Dict[str, float] = {}
    fam_p2: Dict[str, float] = {}
    for fam in ALL_FAMILIES:
        f_ref = [float(ref_pc[f"{fam}@{s}"]) for s in seeds]
        f_cand = [float(cand_pc[f"{fam}@{s}"]) for s in seeds]
        f_diffs = [c - r for r, c in zip(f_ref, f_cand)]
        st = exact_seed_clustered_stats(f_diffs)
        st["ref_mean"] = float(np.mean(f_ref))
        st["cand_mean"] = float(np.mean(f_cand))
        fam_raw[fam] = st
        fam_p1[fam] = st["p_one_sided"]
        fam_p2[fam] = st["p_two_sided"]

    fh1 = holm_bonferroni_adjust(fam_p1)
    fh2 = holm_bonferroni_adjust(fam_p2)
    for fam in fam_raw:
        fam_raw[fam]["p_holm_one_sided"] = fh1[fam]
        fam_raw[fam]["p_holm_two_sided"] = fh2[fam]

    # Anchor check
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
# Full Evaluation Orchestrator & CLI
# ---------------------------------------------------------------------------


def evaluate_split(
    split: str,
    *,
    code_dir: Optional[str] = None,
    workers: int = 28,
) -> Dict[str, Any]:
    """Run all 4 deterministic anchors + all 14 robotics families across all seeds in ``split``."""
    t_start = time.perf_counter()
    torch.set_num_threads(1)
    bound_dir = bind_jepa_code_dir(code_dir)
    seeds = list(SPLIT_SEEDS[split])

    # Run deterministic structural anchors in main process
    t_anc = time.perf_counter()
    anchor_scores, anchor_details = run_deterministic_anchors()
    anchor_sec = time.perf_counter() - t_anc

    # Run 7 independent robotics jobs x N seeds in parallel
    per_case: Dict[str, float] = dict(anchor_scores)
    seed_details: Dict[str, Dict[str, Any]] = {str(s): {} for s in seeds}
    tasks = [(j_idx, s) for s in seeds for j_idx in range(len(JOB_DISPATCH))]
    n_workers = max(1, min(int(workers), len(tasks)))

    if n_workers == 1:
        for j_idx, s in tasks:
            _, seed_out, sc, det = _run_job_wrapper(j_idx, s)
            per_case.update(sc)
            seed_details[str(seed_out)].update(det)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(bound_dir,),
        ) as pool:
            futs = [pool.submit(_run_job_wrapper, j_idx, s) for j_idx, s in tasks]
            for fut in futs:
                _, seed_out, sc, det = fut.result()
                per_case.update(sc)
                seed_details[str(seed_out)].update(det)

    # Canonical sorted key ordering for reproducible JSON hashes
    ordered_per_case: Dict[str, float] = {}
    for a in ANCHOR_CASES:
        ordered_per_case[a] = float(per_case[a])
    for fam in ALL_FAMILIES:
        for s in seeds:
            key = f"{fam}@{s}"
            ordered_per_case[key] = float(per_case[key])

    # Summary means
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
        "benchmark": "mqr_jepa_v2_rsi",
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
        "anchor_elapsed_s": anchor_sec,
        "per_case": ordered_per_case,
        "anchor_details": anchor_details,
        "seed_details": seed_details,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Phase-2 Hard Embodied Robotics RSI Benchmark Evaluator")
    ap.add_argument("--split", choices=("dev", "holdout", "fresh"), default="dev")
    ap.add_argument(
        "--allow-oneshot-fresh",
        action="store_true",
        help="Required safety interlock to run sealed 8-seed fresh split (ONE-SHOT ONLY at final lock!).",
    )
    ap.add_argument("--code-dir", default=None, help="Bind mqr.jepa imports strictly to this directory (zero-TOCTOU).")
    ap.add_argument("--workers", type=int, default=28, help="Parallel worker processes (default 28).")
    ap.add_argument("--out-per-case", default=None, help="Path to write flat per_case JSON for bootstrap_dual_swarm.py.")
    ap.add_argument("--out-full", default=None, help="Path to write full report JSON with sub-metrics & timing.")
    ap.add_argument(
        "--compare-against",
        default=None,
        help="Optional path to reference --out-full JSON to print exact seed-clustered permutation & Holm-Bonferroni stats.",
    )
    ap.add_argument("--out-compare", default=None, help="Optional path to write comparison stats JSON.")
    ap.add_argument(
        "--compare-only",
        nargs=2,
        metavar=("REF_FULL_JSON", "CAND_FULL_JSON"),
        default=None,
        help="Skip evaluation and run exact seed-clustered comparison on two existing full JSON files.",
    )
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
            "BLOCKED: --split fresh is strictly ONE-SHOT at final RSI v2 HEAD lock! "
            "Pass --allow-oneshot-fresh ONLY after final HEAD lock and predict-external logging."
        )

    rep = evaluate_split(args.split, code_dir=args.code_dir, workers=args.workers)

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
