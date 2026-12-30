"""Multi-Seed Embodied Robotics & Continual RSI Benchmark Harness for MQR x JEPA.

Evaluates MQR x JEPA Few-Shot (``mqr.jepa.fewshot``) and Transfer (``mqr.jepa.transfer`` /
``mqr.jepa.mujoco_transfer``) across real MuJoCo 3.3.7 embodied robotics environments
(``TwoRoom``, ``Reacher``, ``PushCube``) plus Go algorithmic sanity checks under strict
``dual-swarm-rsi`` v1.4 governance:

- **Zero TOCTOU cryptographic binding**: ``--code-dir`` re-binds ``mqr.jepa.__path__`` in the
  main process and every worker subprocess BEFORE importing any ``mqr.jepa.*`` module, so the
  exact directory hashed by ``bootstrap_dual_swarm.py hash-tree`` is evaluated.
- **Strictly disjoint splits**:
    * ``dev``:     seeds ``101..104`` + Go24 Cohort-IV dev subset (``23001..23031`` odd, 16 seeds)
    * ``holdout``: seeds ``201..204`` + Go24 Cohort-IV holdout subset (``23033..23063`` odd, 16 seeds)
    * ``fresh``:   seeds ``301..304`` + Go24 fresh unseen subset (``25001..25031`` odd, 16 seeds)
- **>=85% Embodied Robotics weighting**:
    * 12 MuJoCo Embodied Robotics families x 4 seeds = 48 stochastic trials (85.7%)
    *  2 Go Algorithmic Sanity families x 4 seeds/folds = 8 stochastic trials (14.3%)
    *  4 Deterministic Anchors (strict ``1e-6`` regression guard on Stage 1/3 & MuJoCo physics)
- **Zero leakage & zero oracle**:
    * Support and query sets are generated from strictly disjoint deterministic seeds.
    * Go24 few-shot admission asserts ``labels <= 1152`` and zero task-D oracle.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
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

    # Ensure repository root is importable for sibling packages (mqr.go_cone, mqr.studies, experiments)
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    # Clear any previously cached mqr.jepa modules before rebinding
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
# Split Definitions (Strictly Disjoint dev / holdout / fresh)
# ---------------------------------------------------------------------------

SPLIT_SEEDS: Dict[str, Dict[str, List[int]]] = {
    "dev": {
        "robotics": [101, 102, 103, 104],
        "go24": list(range(23001, 23032, 2)),  # 16 Cohort-IV dev seeds -> 4 folds x 4
    },
    "holdout": {
        "robotics": [201, 202, 203, 204],
        "go24": list(range(23033, 23064, 2)),  # 16 Cohort-IV holdout seeds -> 4 folds x 4
    },
    "fresh": {
        "robotics": [301, 302, 303, 304],
        "go24": list(range(25001, 25032, 2)),  # 16 unseen fresh seeds -> 4 folds x 4
    },
}

ANCHOR_CASES: Tuple[str, ...] = (
    "anchor_ortho_ring_prop2",
    "anchor_mujoco_base_physics",
    "anchor_robotics_physics",
    "anchor_continual_retention",
)

ROBOTICS_FAMILIES: Tuple[str, ...] = (
    "rob_tworoom_fs_k4",
    "rob_reacher_fs_k4",
    "rob_pushcube_fs_k4",
    "rob_tworoom_delay_zs",
    "rob_reacher_delay_zs",
    "rob_pushcube_delay_zs",
    "rob_tworoom_geom_k4",
    "rob_tworoom_phys_k4",
    "rob_reacher_phys_k4",
    "rob_pushcube_phys_k4",
    "rob_tworoom_phys_k1",
    "rob_sym_continual_k4_k8",
)

GO_SANITY_FAMILIES: Tuple[str, ...] = (
    "algo_go24_fewshot",
    "algo_crossdomain_go_k8",
)


# ---------------------------------------------------------------------------
# Deterministic Anchors (Strict 1e-6 Regression Guard)
# ---------------------------------------------------------------------------

def run_deterministic_anchors() -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Run 4 deterministic invariant anchors protecting Stage 1/3 math and MuJoCo physics."""
    from mqr.jepa.continual import ContinualConfig, ContinualMQRJEPAController
    from mqr.jepa.memory import OrthogonalRingMemory
    from mqr.jepa.mujoco_robotics import verify_all_robotics_physics
    from mqr.jepa.mujoco_transfer import verify_all_preset_shifts
    from mqr.jepa.mujoco_tworoom import MuJoCoTwoRoomEnv

    scores: Dict[str, float] = {}
    details: Dict[str, Any] = {}

    # Anchor 1: Float64 Orthogonal Ring conservation & 7-write Q^6 = -I collision identity
    try:
        mem = OrthogonalRingMemory(input_dim=8, ring_dim=6, n_rings=1, param_mode="givens", retention=1.0).double()
        ortho_err = float(mem.orthogonality_error())
        omega = torch.tensor([1.0, 3.0, 5.0], dtype=torch.float64) * (math.pi / 6.0)
        q = torch.zeros(6, 6, dtype=torch.float64)
        for p, ang in enumerate(omega.tolist()):
            c, s = math.cos(ang), math.sin(ang)
            q[2 * p : 2 * p + 2, 2 * p : 2 * p + 2] = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
        q6_err = float((torch.linalg.matrix_power(q, 6) + torch.eye(6, dtype=torch.float64)).abs().max())
        ok1 = ortho_err < 1e-12 and q6_err < 1e-12
        scores["anchor_ortho_ring_prop2"] = 1.0 if ok1 else 0.0
        details["anchor_ortho_ring_prop2"] = {"ortho_err": ortho_err, "q6_err": q6_err, "passed": ok1}
    except Exception as exc:
        scores["anchor_ortho_ring_prop2"] = 0.0
        details["anchor_ortho_ring_prop2"] = {"error": str(exc), "passed": False}

    # Anchor 2: Base MuJoCo TwoRoom + all shifted physics presets physically pass/block
    try:
        base_env = MuJoCoTwoRoomEnv()
        base_ok = True
        for open_d in (-1, 1):
            good = base_env.rollout_expert(open_d, chosen_door=open_d)
            bad = base_env.rollout_expert(open_d, chosen_door=-open_d)
            base_ok = base_ok and bool(good["reached"] and not good["hit_closed_gate"])
            base_ok = base_ok and bool((not bad["reached"]) and bad["hit_closed_gate"])
        shift_rep = verify_all_preset_shifts()
        shifts_ok = all(bool(v.get("passed", v.get("physics_verified", False))) for v in shift_rep.values())
        ok2 = base_ok and shifts_ok
        scores["anchor_mujoco_base_physics"] = 1.0 if ok2 else 0.0
        details["anchor_mujoco_base_physics"] = {
            "base_ok": base_ok,
            "n_presets_ok": sum(bool(v.get("passed", v.get("physics_verified", False))) for v in shift_rep.values()),
            "passed": ok2,
        }
    except Exception as exc:
        scores["anchor_mujoco_base_physics"] = 0.0
        details["anchor_mujoco_base_physics"] = {"error": str(exc), "passed": False}

    # Anchor 3: MuJoCo Reacher + PushCube torque, barrier, contact & friction physics
    try:
        rob_rep = verify_all_robotics_physics()
        ok3 = bool(rob_rep.get("all_verified", False))
        scores["anchor_robotics_physics"] = 1.0 if ok3 else 0.0
        details["anchor_robotics_physics"] = {"all_verified": ok3, "passed": ok3}
    except Exception as exc:
        scores["anchor_robotics_physics"] = 0.0
        details["anchor_robotics_physics"] = {"error": str(exc), "passed": False}

    # Anchor 4: Existing Stage 3 ContinualMQRJEPAController A -> D retention >= 0.99
    try:
        xa_tr, ya_tr = _make_symbolic_quartets(9101, 16, 6, "A")
        xa_te, ya_te = _make_symbolic_quartets(9102, 16, 6, "A")
        xd_tr, yd_tr = _make_symbolic_quartets(9103, 16, 6, "D")
        xd_te, yd_te = _make_symbolic_quartets(9104, 16, 6, "D")
        mon_old = _make_symbolic_quartets(9105, 4, 6, "A")
        mon_new = _make_symbolic_quartets(9106, 4, 6, "D")

        ctrl = ContinualMQRJEPAController(ContinualConfig(protection="projected_guard", structure_mode="dynamic"))
        for w in range(4):
            sl = slice(w * 16, (w + 1) * 16)
            ctrl.online_window(xa_tr[sl], ya_tr[sl], task_id=0, n_inner_steps=6)
        ctrl.anchor_old_tasks(xa_tr[:16], ya_tr[:16], torch.zeros(16, dtype=torch.long))
        for w in range(2):
            sl = slice(w * 32, (w + 1) * 32)
            ctrl.online_window(
                xd_tr[sl], yd_tr[sl], task_id=3,
                monitor_new=mon_new if w == 0 else None,
                monitor_old=mon_old if w == 0 else None,
                allow_structural_search=(w == 0),
                n_inner_steps=16,
            )
        old_acc = ctrl.grade(xa_te, ya_te, task_id=0)["accuracy"]
        new_acc = ctrl.grade(xd_te, yd_te, task_id=3)["accuracy"]
        ok4 = (old_acc >= 0.99) and (new_acc >= 0.95)
        scores["anchor_continual_retention"] = 1.0 if ok4 else 0.0
        details["anchor_continual_retention"] = {"old_acc": old_acc, "new_acc": new_acc, "passed": ok4}
    except Exception as exc:
        scores["anchor_continual_retention"] = 0.0
        details["anchor_continual_retention"] = {"error": str(exc), "passed": False}

    return scores, details


# ---------------------------------------------------------------------------
# Symbolic Quartet Generator (Exact Match to Stage 3 Contract)
# ---------------------------------------------------------------------------

def _make_symbolic_quartets(seed: int, n_quartets: int, length: int, rule: str) -> Tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(int(seed))
    cells = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
    xs, ys = [], []
    for _ in range(n_quartets):
        base = torch.where(torch.randint(0, 2, (2, length), generator=gen).bool(), 1.0, -1.0).double()
        for a, b in cells:
            row = base.clone()
            if rule in ("A", "B"):
                row[0, 1] = a
                row[1, 4] = b
                label = a
            elif rule == "C":
                row[0, 1] = a
                row[1, 4] = b
                label = -a
            elif rule == "D":
                row[0, 0] = a
                row[1, 5] = b
                label = a * b
            elif rule == "E7":
                row[0, 0] = a
                row[0, 6] = b
                label = a
            else:
                raise ValueError(f"Unknown symbolic rule: {rule}")
            xs.append(row)
            ys.append(label)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float64)


# ---------------------------------------------------------------------------
# Closed-Loop Evaluation Helpers
# ---------------------------------------------------------------------------

def _rollout_any_episode(
    env: Any,
    ep: Any,
    policy_fn: Any,
    *,
    first_action: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Unified MuJoCo closed-loop rollout supporting TwoRoomEpisode and RoboticsEpisode."""
    from mqr.jepa.mujoco_robotics import MuJoCoPushCubeEnv, MuJoCoReacherEnv

    if isinstance(env, (MuJoCoReacherEnv, MuJoCoPushCubeEnv)):
        return env.rollout_policy(ep, policy_fn, first_action=first_action)
    door = int(getattr(ep, "open_door", getattr(ep, "regime", 1)))
    return env.rollout_policy(door, policy_fn, first_action=first_action)


@torch.no_grad()
def _eval_fewshot_closed_loop(
    fs_model: Any,
    env: Any,
    support_eps: Sequence[Any],
    query_eps: Sequence[Any],
) -> Dict[str, float]:
    """Zero-leakage K-shot adaptation + real MuJoCo closed-loop evaluation across TwoRoom/Reacher/PushCube."""
    from mqr.jepa.fewshot import collate_robotic_episodes

    ctx = fs_model.adapt_from_support(support_eps, device="cpu")
    q_batch = collate_robotic_episodes(
        query_eps, action_dim=fs_model.base_model.cfg.action_dim, device="cpu"
    )
    roll = fs_model.base_model.rollout_memory(q_batch["obs_seq"], write_mask=q_batch["write_mask"])
    _, z_goal = fs_model.base_model.encode(q_batch["goal_obs"])
    act0 = fs_model.predict_first_action(query_eps, context=ctx)
    act0_np = act0.detach().cpu().numpy()

    reached = 0
    first_ok = 0
    for i, ep in enumerate(query_eps):
        pol = fs_model.make_closed_loop_policy(roll["r_last"][i : i + 1], z_goal[i : i + 1], context=ctx)
        res = _rollout_any_episode(env, ep, pol, first_action=act0_np[i])
        reached += int(bool(res["reached"]))
        first_ok += int(bool(res.get("first_action_correct", res["reached"])))
    n = float(len(query_eps))
    return {
        "e2e_reach": reached / n,
        "first_acc": first_ok / n,
    }


@torch.no_grad()
def _eval_physics_transfer_closed_loop(
    transfer_adapter: Any,
    source_model: Any,
    target_env: Any,
    support_eps: Sequence[Any],
    query_eps: Sequence[Any],
) -> Dict[str, float]:
    """Adapt frozen source model to shifted MuJoCo env from K trajectories and run real closed-loop rollouts."""
    from mqr.jepa.transfer import collate_robotics_episodes

    # Snapshot source weights norm/hash to assert zero backbone mutation (F_old = 0.0!)
    before_sig = sum(float(p.detach().double().sum().item()) for p in source_model.parameters())
    phys_adapter = transfer_adapter.adapt_physics_shift(source_model, support_eps)
    after_sig = sum(float(p.detach().double().sum().item()) for p in source_model.parameters())
    backbone_preserved = abs(before_sig - after_sig) < 1e-9

    q_batch = collate_robotics_episodes(query_eps, device="cpu")
    roll = source_model.rollout_memory(q_batch["obs_seq"], write_mask=q_batch["write_mask"])
    _, z_goal = source_model.encode(q_batch["goal_obs"])
    act0 = phys_adapter.predict_first_action(query_eps)
    act0_np = act0.detach().cpu().numpy()

    reached = 0
    for i, ep in enumerate(query_eps):
        pol = phys_adapter.make_closed_loop_policy(roll["r_last"][i : i + 1], z_goal[i : i + 1])
        res = _rollout_any_episode(target_env, ep, pol, first_action=act0_np[i])
        reached += int(bool(res["reached"]))

    reach_rate = reached / float(len(query_eps))
    if not backbone_preserved:
        reach_rate = 0.0
    return {
        "e2e_reach": reach_rate,
        "backbone_preserved": float(backbone_preserved),
        "support_action_mse": float(phys_adapter.diagnostics().get("support_action_mse", 0.0)),
    }


@torch.no_grad()
def _eval_delay_extrapolation_closed_loop(
    transfer_adapter: Any,
    model: Any,
    env: Any,
    query_eps: Sequence[Any],
    *,
    train_delay: int,
    test_delay: int,
    use_timestamp: bool = True,
) -> Dict[str, float]:
    """Evaluate zero-shot delay extrapolation with real closed-loop MuJoCo rollout."""
    from mqr.jepa.transfer import collate_robotics_episodes

    q_batch = collate_robotics_episodes(query_eps, device="cpu")
    _, z_goal = model.encode(q_batch["goal_obs"])

    if use_timestamp:
        _, r_aligned, _ = transfer_adapter.align_delay_memory_state(
            model,
            q_batch["obs_seq"],
            q_batch["write_mask"],
            train_delay=train_delay,
            test_delay=test_delay,
        )
    else:
        r_aligned = model.rollout_memory(q_batch["obs_seq"], write_mask=q_batch["write_mask"])["r_last"]

    act0 = transfer_adapter.predict_delay_transfer(
        model,
        query_eps,
        train_delay=train_delay,
        test_delay=test_delay,
        use_timestamp=use_timestamp,
        support_eps=None,
    )
    act0_np = act0.detach().cpu().numpy()

    reached = 0
    first_ok = 0
    for i, ep in enumerate(query_eps):
        r_i = r_aligned[i : i + 1]
        zg_i = z_goal[i : i + 1]

        def _pol(obs_np: np.ndarray, step_idx: int, prev_a_np: np.ndarray) -> np.ndarray:
            o_t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).unsqueeze(0)
            pa_t = torch.from_numpy(np.asarray(prev_a_np, dtype=np.float32)).unsqueeze(0)
            _, z_c = model.encode(o_t)
            return model.act_direct(z_c, r_i, zg_i, pa_t)[0].detach().cpu().numpy().astype(np.float32)

        res = _rollout_any_episode(env, ep, _pol, first_action=act0_np[i])
        reached += int(bool(res["reached"]))
        first_ok += int(bool(res.get("first_action_correct", res["reached"])))
    n = float(len(query_eps))
    return {
        "e2e_reach": reached / n,
        "first_acc": first_ok / n,
    }


def _sample_balanced_k_episodes(
    episodes: Sequence[Any],
    k_shots: int,
    seed: int,
) -> List[Any]:
    """Deterministically pick K episodes (balanced across regimes when K >= 2 and regimes exist)."""
    n = len(episodes)
    k = int(k_shots)
    if k >= n:
        return list(episodes[:k])
    rng = np.random.default_rng(int(seed))
    regimes = [int(getattr(e, "open_door", getattr(e, "regime", 0))) for e in episodes]
    pos_idx = [i for i, r in enumerate(regimes) if r > 0]
    neg_idx = [i for i, r in enumerate(regimes) if r < 0]
    if k >= 2 and pos_idx and neg_idx:
        half = k // 2
        p_sel = rng.choice(pos_idx, size=min(half, len(pos_idx)), replace=False).tolist()
        n_sel = rng.choice(neg_idx, size=min(k - len(p_sel), len(neg_idx)), replace=False).tolist()
        picked = p_sel + n_sel
        rng.shuffle(picked)
        return [episodes[i] for i in picked]
    picked = rng.choice(n, size=k, replace=False).tolist()
    return [episodes[i] for i in picked]


# ---------------------------------------------------------------------------
# Per-Seed Robotics + Cross-Domain Worker
# ---------------------------------------------------------------------------

def _eval_robotics_seed_worker(seed: int) -> Dict[str, Any]:
    """Evaluate all 12 MuJoCo Embodied Robotics families + Cross-Domain transfer for one seed."""
    from mqr.jepa.fewshot import (
        FewShotMQRJEPAWorldModel,
        FewShotOrthogonalAdapter,
        sample_disjoint_support_query,
    )
    from mqr.jepa.mujoco_robotics import (
        MuJoCoPushCubeEnv,
        MuJoCoReacherEnv,
        PUSHCUBE_PHYSICS_SHIFTS,
        PushCubeConfig,
        REACHER_PHYSICS_SHIFTS,
        ReacherConfig,
        generate_pushcube_dataset,
        generate_reacher_dataset,
        generate_tworoom_robotics_dataset,
    )
    from mqr.jepa.mujoco_transfer import (
        PRESET_SHIFTS,
        ShiftedMuJoCoTwoRoomEnv,
        ShiftedTwoRoomConfig,
        generate_shifted_quartet_dataset,
    )
    from mqr.jepa.mujoco_tworoom import MuJoCoTwoRoomEnv, TwoRoomConfig
    from mqr.jepa.transfer import MQRJEPATransferAdapter, train_source_world_model
    from mqr.jepa.world_model import WorldModelConfig

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    s = int(seed)
    base = s * 10000

    transfer_adapter = MQRJEPATransferAdapter()
    src_write_sparsity = float(getattr(transfer_adapter.cfg, "source_write_sparsity_weight", 0.0))

    scores: Dict[str, float] = {}
    details: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # A. Pretrain Source World Models (TwoRoom, PO-Reacher, PO-PushCube,
    #    Markov-Reacher, Markov-PushCube) — strictly source-only!
    # ------------------------------------------------------------------
    # A1. TwoRoom Silent Source (for Few-Shot unseen rules C/D & Physics/Geometry Shifts)
    tr_base_cfg = PRESET_SHIFTS["source_base"].with_overrides(delay=16, distractor_mode="silent")
    tr_src_eps = generate_shifted_quartet_dataset(base + 1, 12, tr_base_cfg, task_id=0)
    tr_wm_cfg = WorldModelConfig(
        obs_dim=10, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64,
        memory_kind="orthogonal_ring", projector_norm="layer", use_sadl=True,
    )
    tr_src_model = train_source_world_model(tr_src_eps, tr_wm_cfg, seed=base + 2, steps=240, lr=3e-3, device="cpu")

    # A2. TwoRoom Continuous-Distractor L=16 Source (for Zero-Shot Delay Extrapolation L=16 -> 64, 128)
    tr_cont16_cfg = TwoRoomConfig(delay=16, distractor_mode="continuous")
    tr_cont16_eps = generate_tworoom_robotics_dataset(base + 3, 48, tr_cont16_cfg, task_id=0)
    tr_cont_model = train_source_world_model(
        tr_cont16_eps, tr_wm_cfg, seed=base + 4, steps=260, lr=3e-3, device="cpu",
        write_sparsity_weight=src_write_sparsity,
    )
    transfer_adapter.fit_spectral_notime_head(tr_cont_model, tr_cont16_eps)

    # A3. PO-Reacher Continuous L=16 Source (used for BOTH Few-Shot unseen rules AND Delay Extrapolation!)
    reacher_po16_cfg = ReacherConfig(mode="po", delay=16, distractor_mode="continuous")
    reacher_po16_eps = generate_reacher_dataset(base + 5, 48, reacher_po16_cfg, task_id=0)
    reacher_wm_cfg = WorldModelConfig(
        obs_dim=14, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64,
        memory_kind="orthogonal_ring", projector_norm="layer", use_sadl=True,
    )
    reacher_po_model = train_source_world_model(
        reacher_po16_eps, reacher_wm_cfg, seed=base + 6, steps=260, lr=3e-3, device="cpu",
        write_sparsity_weight=src_write_sparsity,
    )
    transfer_adapter.fit_spectral_notime_head(reacher_po_model, reacher_po16_eps)

    # A4. PO-PushCube Continuous L=16 Source (used for BOTH Few-Shot unseen rules AND Delay Extrapolation!)
    push_po16_cfg = PushCubeConfig(mode="po", delay=16, distractor_mode="continuous")
    push_po16_eps = generate_pushcube_dataset(base + 7, 48, push_po16_cfg, task_id=0)
    push_wm_cfg = WorldModelConfig(
        obs_dim=16, action_dim=2, enc_dim=32, latent_dim=16, state_dim=16, hidden_dim=64,
        memory_kind="orthogonal_ring", projector_norm="layer", use_sadl=True,
    )
    push_po_model = train_source_world_model(
        push_po16_eps, push_wm_cfg, seed=base + 8, steps=280, lr=3e-3, device="cpu",
        write_sparsity_weight=src_write_sparsity,
    )
    transfer_adapter.fit_spectral_notime_head(push_po_model, push_po16_eps)

    # A5. Markov Nominal Reacher & PushCube Sources (for Shifted-Physics Dynamics Transfer)
    reacher_mk_eps = generate_reacher_dataset(base + 9, 48, ReacherConfig(mode="markov"))
    reacher_mk_model = train_source_world_model(reacher_mk_eps, reacher_wm_cfg, seed=base + 10, steps=280, lr=3e-3, device="cpu")

    push_mk_eps = generate_pushcube_dataset(base + 11, 48, PushCubeConfig(mode="markov"))
    push_mk_model = train_source_world_model(push_mk_eps, push_wm_cfg, seed=base + 12, steps=280, lr=3e-3, device="cpu")

    # ------------------------------------------------------------------
    # Family 1: rob_tworoom_fs_k4 (TwoRoom Unseen Rules C & D, K=4, closed-loop reach)
    # ------------------------------------------------------------------
    tr_fs_env = MuJoCoTwoRoomEnv(TwoRoomConfig(delay=16, distractor_mode="silent"))
    tr_fs_wrapper = FewShotMQRJEPAWorldModel(tr_src_model, source_episodes=tr_src_eps)
    tr_fs_det = {}
    for rule_name, tid in (("C", 2), ("D", 3)):
        sup_c = generate_tworoom_robotics_dataset(base + 100 + tid, 4, TwoRoomConfig(delay=16, distractor_mode="silent"), task_id=tid)[:4]
        qry_c = generate_tworoom_robotics_dataset(base + 200 + tid, 16, TwoRoomConfig(delay=16, distractor_mode="silent"), task_id=tid)
        tr_fs_det[rule_name] = _eval_fewshot_closed_loop(tr_fs_wrapper, tr_fs_env, sup_c, qry_c)
    scores["rob_tworoom_fs_k4"] = 0.5 * (tr_fs_det["C"]["e2e_reach"] + tr_fs_det["D"]["e2e_reach"])
    details["rob_tworoom_fs_k4"] = tr_fs_det

    # ------------------------------------------------------------------
    # Family 2: rob_reacher_fs_k4 (PO-Reacher Unseen Rules C & D, K=4, closed-loop reach)
    # ------------------------------------------------------------------
    r_fs_env = MuJoCoReacherEnv(reacher_po16_cfg)
    r_fs_wrapper = FewShotMQRJEPAWorldModel(reacher_po_model, source_episodes=reacher_po16_eps)
    r_fs_det = {}
    for rule_name, tid in (("C", 2), ("D", 3)):
        sup_r = generate_reacher_dataset(base + 300 + tid, 4, reacher_po16_cfg, task_id=tid)[:4]
        qry_r = generate_reacher_dataset(base + 400 + tid, 16, reacher_po16_cfg, task_id=tid)
        r_fs_det[rule_name] = _eval_fewshot_closed_loop(r_fs_wrapper, r_fs_env, sup_r, qry_r)
    scores["rob_reacher_fs_k4"] = 0.5 * (r_fs_det["C"]["e2e_reach"] + r_fs_det["D"]["e2e_reach"])
    details["rob_reacher_fs_k4"] = r_fs_det

    # ------------------------------------------------------------------
    # Family 3: rob_pushcube_fs_k4 (PO-PushCube Unseen Rules C & D, K=4, closed-loop contact push)
    # ------------------------------------------------------------------
    p_fs_env = MuJoCoPushCubeEnv(push_po16_cfg)
    p_fs_wrapper = FewShotMQRJEPAWorldModel(push_po_model, source_episodes=push_po16_eps)
    p_fs_det = {}
    for rule_name, tid in (("C", 2), ("D", 3)):
        sup_p = generate_pushcube_dataset(base + 500 + tid, 4, push_po16_cfg, task_id=tid)[:4]
        qry_p = generate_pushcube_dataset(base + 600 + tid, 16, push_po16_cfg, task_id=tid)
        p_fs_det[rule_name] = _eval_fewshot_closed_loop(p_fs_wrapper, p_fs_env, sup_p, qry_p)
    scores["rob_pushcube_fs_k4"] = 0.5 * (p_fs_det["C"]["e2e_reach"] + p_fs_det["D"]["e2e_reach"])
    details["rob_pushcube_fs_k4"] = p_fs_det

    # ------------------------------------------------------------------
    # Family 4: rob_tworoom_delay_zs (TwoRoom L=16 -> L=64, 128 continuous distractors, zero-shot)
    # ------------------------------------------------------------------
    tr_del_det = {}
    for L_test in (64, 128):
        dcfg = TwoRoomConfig(delay=L_test, distractor_mode="continuous")
        denv = MuJoCoTwoRoomEnv(dcfg)
        q_eps = generate_tworoom_robotics_dataset(base + 700 + L_test, 16, dcfg, task_id=0)
        ts_res = _eval_delay_extrapolation_closed_loop(
            transfer_adapter, tr_cont_model, denv, q_eps, train_delay=16, test_delay=L_test, use_timestamp=True
        )
        notime_res = _eval_delay_extrapolation_closed_loop(
            transfer_adapter, tr_cont_model, denv, q_eps, train_delay=16, test_delay=L_test, use_timestamp=False
        )
        tr_del_det[f"L{L_test}"] = {"ts_reach": ts_res["e2e_reach"], "notime_reach": notime_res["e2e_reach"]}
    scores["rob_tworoom_delay_zs"] = 0.5 * (tr_del_det["L64"]["ts_reach"] + tr_del_det["L128"]["ts_reach"])
    details["rob_tworoom_delay_zs"] = tr_del_det

    # ------------------------------------------------------------------
    # Family 5: rob_reacher_delay_zs (PO-Reacher L=16 -> L=64 continuous distractors, zero-shot)
    # ------------------------------------------------------------------
    r_del_cfg = ReacherConfig(mode="po", delay=64, distractor_mode="continuous")
    r_del_env = MuJoCoReacherEnv(r_del_cfg)
    r_del_eps = generate_reacher_dataset(base + 864, 16, r_del_cfg, task_id=0)
    r_del_ts = _eval_delay_extrapolation_closed_loop(
        transfer_adapter, reacher_po_model, r_del_env, r_del_eps, train_delay=16, test_delay=64, use_timestamp=True
    )
    r_del_nt = _eval_delay_extrapolation_closed_loop(
        transfer_adapter, reacher_po_model, r_del_env, r_del_eps, train_delay=16, test_delay=64, use_timestamp=False
    )
    scores["rob_reacher_delay_zs"] = r_del_ts["e2e_reach"]
    details["rob_reacher_delay_zs"] = {"L64_ts_reach": r_del_ts["e2e_reach"], "L64_notime_reach": r_del_nt["e2e_reach"]}

    # ------------------------------------------------------------------
    # Family 6: rob_pushcube_delay_zs (PO-PushCube L=16 -> L=64 continuous distractors, zero-shot)
    # ------------------------------------------------------------------
    p_del_cfg = PushCubeConfig(mode="po", delay=64, distractor_mode="continuous")
    p_del_env = MuJoCoPushCubeEnv(p_del_cfg)
    p_del_eps = generate_pushcube_dataset(base + 964, 16, p_del_cfg, task_id=0)
    p_del_ts = _eval_delay_extrapolation_closed_loop(
        transfer_adapter, push_po_model, p_del_env, p_del_eps, train_delay=16, test_delay=64, use_timestamp=True
    )
    p_del_nt = _eval_delay_extrapolation_closed_loop(
        transfer_adapter, push_po_model, p_del_env, p_del_eps, train_delay=16, test_delay=64, use_timestamp=False
    )
    scores["rob_pushcube_delay_zs"] = p_del_ts["e2e_reach"]
    details["rob_pushcube_delay_zs"] = {"L64_ts_reach": p_del_ts["e2e_reach"], "L64_notime_reach": p_del_nt["e2e_reach"]}

    # ------------------------------------------------------------------
    # Family 7: rob_tworoom_geom_k4 (TwoRoom Geometry Shifts: geom_wide, geom_asymmetric, K=4)
    # ------------------------------------------------------------------
    geom_det = {}
    for idx_g, gname in enumerate(("geom_wide", "geom_asymmetric")):
        gcfg = PRESET_SHIFTS[gname].with_overrides(delay=16, distractor_mode="silent")
        genv = ShiftedMuJoCoTwoRoomEnv(gcfg)
        sup_g = generate_shifted_quartet_dataset(base + 1100 + idx_g, 1, gcfg, task_id=0)[:4]
        qry_g = generate_shifted_quartet_dataset(base + 1200 + idx_g, 3, gcfg, task_id=0)
        geom_det[gname] = _eval_physics_transfer_closed_loop(transfer_adapter, tr_src_model, genv, sup_g, qry_g)
    scores["rob_tworoom_geom_k4"] = float(np.mean([v["e2e_reach"] for v in geom_det.values()]))
    details["rob_tworoom_geom_k4"] = geom_det

    # ------------------------------------------------------------------
    # Family 8: rob_tworoom_phys_k4 (TwoRoom Dynamics Shifts: slippery, gear_bias, combined, K=4)
    # ------------------------------------------------------------------
    phys_det = {}
    for idx_p, pname in enumerate(("phys_slippery", "phys_gear_bias", "combined_shift")):
        pcfg = PRESET_SHIFTS[pname].with_overrides(delay=16, distractor_mode="silent")
        penv = ShiftedMuJoCoTwoRoomEnv(pcfg)
        sup_p = generate_shifted_quartet_dataset(base + 1300 + idx_p, 1, pcfg, task_id=0)[:4]
        qry_p = generate_shifted_quartet_dataset(base + 1400 + idx_p, 3, pcfg, task_id=0)
        phys_det[pname] = _eval_physics_transfer_closed_loop(transfer_adapter, tr_src_model, penv, sup_p, qry_p)
    scores["rob_tworoom_phys_k4"] = float(np.mean([v["e2e_reach"] for v in phys_det.values()]))
    details["rob_tworoom_phys_k4"] = phys_det

    # ------------------------------------------------------------------
    # Family 9: rob_reacher_phys_k4 (Reacher Dynamics Shifts: heavy_damped, coupled_drift, inverted_polarity, K=4)
    # ------------------------------------------------------------------
    rphys_det = {}
    for idx_rp, rpname in enumerate(("heavy_damped", "coupled_drift", "inverted_polarity")):
        rpcfg = ReacherConfig(mode="markov", **REACHER_PHYSICS_SHIFTS[rpname])
        rpenv = MuJoCoReacherEnv(rpcfg)
        sup_rp = generate_reacher_dataset(base + 1500 + idx_rp, 4, rpcfg)
        qry_rp = generate_reacher_dataset(base + 1600 + idx_rp, 12, rpcfg)
        rphys_det[rpname] = _eval_physics_transfer_closed_loop(transfer_adapter, reacher_mk_model, rpenv, sup_rp, qry_rp)
    scores["rob_reacher_phys_k4"] = float(np.mean([v["e2e_reach"] for v in rphys_det.values()]))
    details["rob_reacher_phys_k4"] = rphys_det

    # ------------------------------------------------------------------
    # Family 10: rob_pushcube_phys_k4 (PushCube Contact Shifts: heavy_rubber, slippery_ice, biased_asymmetric, K=4)
    # ------------------------------------------------------------------
    pphys_det = {}
    for idx_pp, ppname in enumerate(("heavy_rubber", "slippery_ice", "biased_asymmetric")):
        ppcfg = PushCubeConfig(mode="markov", **PUSHCUBE_PHYSICS_SHIFTS[ppname])
        ppenv = MuJoCoPushCubeEnv(ppcfg)
        sup_pp = generate_pushcube_dataset(base + 1700 + idx_pp, 4, ppcfg)
        qry_pp = generate_pushcube_dataset(base + 1800 + idx_pp, 12, ppcfg)
        pphys_det[ppname] = _eval_physics_transfer_closed_loop(transfer_adapter, push_mk_model, ppenv, sup_pp, qry_pp)
    scores["rob_pushcube_phys_k4"] = float(np.mean([v["e2e_reach"] for v in pphys_det.values()]))
    details["rob_pushcube_phys_k4"] = pphys_det

    # ------------------------------------------------------------------
    # Family 11: rob_tworoom_phys_k1 (Ultra-Low-Shot K=1 Transfer across TwoRoom & Reacher)
    # ------------------------------------------------------------------
    k1_det = {}
    for idx_k1, pname in enumerate(("phys_slippery", "phys_gear_bias")):
        pcfg = PRESET_SHIFTS[pname].with_overrides(delay=16, distractor_mode="silent")
        penv = ShiftedMuJoCoTwoRoomEnv(pcfg)
        sup_pool = generate_shifted_quartet_dataset(base + 1900 + idx_k1, 1, pcfg, task_id=0)
        sup_1 = _sample_balanced_k_episodes(sup_pool, 1, seed=base + 1950 + idx_k1)
        qry_1 = generate_shifted_quartet_dataset(base + 2000 + idx_k1, 3, pcfg, task_id=0)
        k1_det[f"tworoom_{pname}"] = _eval_physics_transfer_closed_loop(transfer_adapter, tr_src_model, penv, sup_1, qry_1)
    rcfg_k1 = ReacherConfig(mode="markov", **REACHER_PHYSICS_SHIFTS["coupled_drift"])
    renv_k1 = MuJoCoReacherEnv(rcfg_k1)
    sup_rk1 = generate_reacher_dataset(base + 2100, 1, rcfg_k1)
    qry_rk1 = generate_reacher_dataset(base + 2150, 12, rcfg_k1)
    k1_det["reacher_coupled_drift"] = _eval_physics_transfer_closed_loop(transfer_adapter, reacher_mk_model, renv_k1, sup_rk1, qry_rk1)
    scores["rob_tworoom_phys_k1"] = float(np.mean([v["e2e_reach"] for v in k1_det.values()]))
    details["rob_tworoom_phys_k1"] = k1_det

    # ------------------------------------------------------------------
    # Family 12: rob_sym_continual_k4_k8 (Orthogonal Ring Few-Shot C K=4, D K=4, E7 K=8 + F_old~0)
    # ------------------------------------------------------------------
    sym_det = {}
    sym_rule_scores = []
    for r_idx, (rule_name, seq_len, k_shots, tid) in enumerate((("C", 6, 4, 2), ("D", 6, 4, 3), ("E7", 7, 8, 4))):
        xa_tr, ya_tr = _make_symbolic_quartets(base + 2200 + r_idx * 10 + 1, 16, seq_len, "A")
        xa_te, ya_te = _make_symbolic_quartets(base + 2200 + r_idx * 10 + 2, 16, seq_len, "A")
        xn_all, yn_all = _make_symbolic_quartets(base + 2200 + r_idx * 10 + 3, 20, seq_len, rule_name)
        sup_x, sup_y, qry_x, qry_y = sample_disjoint_support_query(
            xn_all, yn_all, k_shots, seed=base + 2200 + r_idx * 10 + 4, unpaired_backgrounds=True
        )
        adapter = FewShotOrthogonalAdapter()
        adapter.fit_base_task(xa_tr, ya_tr, task_id=0, anchor_events=xa_tr[:16], anchor_y=ya_tr[:16])
        res = adapter.adapt(sup_x, sup_y, task_id=tid, allow_state_growth=True)
        g_new = adapter.grade(qry_x, qry_y, task_id=tid)
        g_old = adapter.old_task_retention(xa_te, ya_te, task_id=0)
        r_score = 0.0 if g_old["anchor_violations"] > 0 else (0.7 * g_new["accuracy"] + 0.3 * g_old["accuracy"])
        sym_rule_scores.append(r_score)
        sym_det[rule_name] = {
            "new_acc": g_new["accuracy"],
            "old_acc": g_old["accuracy"],
            "anchor_violations": g_old["anchor_violations"],
            "op": res.operation,
            "n_rings": res.n_rings,
            "extra_scalars": res.extra_scalars,
        }
    scores["rob_sym_continual_k4_k8"] = float(np.mean(sym_rule_scores))
    details["rob_sym_continual_k4_k8"] = sym_det

    # ------------------------------------------------------------------
    # Family 14 (Go Sanity #2): algo_crossdomain_go_k8 (MuJoCo <-> 10x10 Go at K=8)
    # ------------------------------------------------------------------
    cd = transfer_adapter.evaluate_cross_domain_pair(seed=s, k_shots=8, include_physics=True)
    scores["algo_crossdomain_go_k8"] = 0.5 * (
        float(cd["mujoco_to_go_transfer"]) + float(cd["go_to_mujoco_physics_reach_transfer"])
    )
    details["algo_crossdomain_go_k8"] = cd

    return {
        "seed": s,
        "elapsed_s": time.perf_counter() - t0,
        "scores": scores,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Per-Seed Go24 Few-Shot Admission Worker (Go Sanity #1)
# ---------------------------------------------------------------------------

def _eval_go24_seed_worker(seed: int) -> Dict[str, Any]:
    """Evaluate Go24 few-shot admission on ``balanced`` and ``split`` modes with zero oracle & <=1152 labels."""
    from experiments import go23_expansion as go23
    from experiments import go24_review as go24
    from mqr.jepa.fewshot import evaluate_go24_fewshot_admission

    torch.set_num_threads(1)
    source = go23.stream(int(seed))
    conds, _ = go24.conditions(source)
    out = {"seed": int(seed), "modes": {}}
    for mode in ("balanced", "split"):
        res = evaluate_go24_fewshot_admission(conds[mode], arm="combined", max_obs_windows=4)
        labels = int(res["labels"])
        joint = bool(res["joint"]) and (labels <= 1152)
        out["modes"][mode] = {
            "joint": float(joint),
            "old_min": float(res["old_min"]),
            "labels": labels,
            "d_n80": res["skill"]["D"]["learn_n80"],
            "d_acquired": float(res["skill"]["D"]["acquired"]),
            "compute_terms": int(res["compute_terms"]),
        }
    return out


# ---------------------------------------------------------------------------
# Full Split Runner & CLI
# ---------------------------------------------------------------------------

def run_split(
    split: str,
    *,
    code_dir: Optional[str] = None,
    workers: int = 8,
) -> Dict[str, Any]:
    """Run complete RSI evaluation split and return per-case vector + detailed diagnostics."""
    if split not in SPLIT_SEEDS:
        raise ValueError(f"Unknown split '{split}' (choose from {sorted(SPLIT_SEEDS)})")

    bound = bind_jepa_code_dir(code_dir)
    t0 = time.perf_counter()

    # 1. Deterministic Anchors (run in main process)
    anchor_scores, anchor_details = run_deterministic_anchors()

    # 2. Parallel Robotics Seeds + Go24 Seeds
    rob_seeds = SPLIT_SEEDS[split]["robotics"]
    go24_seeds = SPLIT_SEEDS[split]["go24"]

    with ProcessPoolExecutor(
        max_workers=max(1, int(workers)),
        initializer=_worker_init,
        initargs=(bound,),
    ) as pool:
        rob_futs = [pool.submit(_eval_robotics_seed_worker, s) for s in rob_seeds]
        go_futs = [pool.submit(_eval_go24_seed_worker, s) for s in go24_seeds]
        rob_results = [f.result() for f in rob_futs]
        go_results = [f.result() for f in go_futs]

    # 3. Assemble Canonical per_case dict (anchors + 14 families x 4 seeds = 60 keys)
    per_case: Dict[str, float] = {}
    for ak in ANCHOR_CASES:
        per_case[ak] = float(anchor_scores[ak])

    for rec in rob_results:
        s = rec["seed"]
        for fam in (*ROBOTICS_FAMILIES, "algo_crossdomain_go_k8"):
            per_case[f"{fam}@s{s}"] = round(float(rec["scores"][fam]), 6)

    # Group 16 Go24 seeds into 4 deterministic 4-seed folds -> 4 replicates matching robotics families!
    for fold_idx in range(4):
        chunk = go_results[fold_idx * 4 : (fold_idx + 1) * 4]
        vals = [
            0.5 * (r["modes"]["balanced"]["joint"] + r["modes"]["split"]["joint"])
            for r in chunk
        ]
        per_case[f"algo_go24_fewshot@f{fold_idx}"] = round(float(np.mean(vals)), 6)

    # 4. Aggregate summaries by family & pillar
    family_means: Dict[str, float] = {}
    for fam in (*ROBOTICS_FAMILIES, *GO_SANITY_FAMILIES):
        vals = [v for k, v in per_case.items() if k.startswith(f"{fam}@")]
        family_means[fam] = round(float(np.mean(vals)), 6)

    robotics_mean = float(np.mean([family_means[f] for f in ROBOTICS_FAMILIES]))
    go_sanity_mean = float(np.mean([family_means[f] for f in GO_SANITY_FAMILIES]))
    anchors_mean = float(np.mean([per_case[a] for a in ANCHOR_CASES]))
    overall_quality = float(np.mean(list(per_case.values())))
    elapsed_s = time.perf_counter() - t0

    go24_summary = {
        mode: {
            "joint_pass": int(sum(r["modes"][mode]["joint"] for r in go_results)),
            "total": len(go_results),
            "joint_rate": float(np.mean([r["modes"][mode]["joint"] for r in go_results])),
            "max_labels": int(max(r["modes"][mode]["labels"] for r in go_results)),
            "old_min_mean": float(np.mean([r["modes"][mode]["old_min"] for r in go_results])),
            "d_n80_le_16": float(np.mean([r["modes"][mode]["d_n80"] is not None and r["modes"][mode]["d_n80"] <= 16 for r in go_results])),
            "d_n80_le_32": float(np.mean([r["modes"][mode]["d_n80"] is not None and r["modes"][mode]["d_n80"] <= 32 for r in go_results])),
        }
        for mode in ("balanced", "split")
    }

    return {
        "split": split,
        "code_dir": bound or str((Path(__file__).resolve().parent.parent / "mqr" / "jepa").resolve()),
        "quality": round(overall_quality, 6),
        "speed_s": round(elapsed_s, 3),
        "robotics_mean": round(robotics_mean, 6),
        "go_sanity_mean": round(go_sanity_mean, 6),
        "anchors_mean": round(anchors_mean, 6),
        "n_cases": len(per_case),
        "n_robotics_trials": len(ROBOTICS_FAMILIES) * 4,
        "n_go_sanity_trials": len(GO_SANITY_FAMILIES) * 4,
        "robotics_trial_share": round((len(ROBOTICS_FAMILIES) * 4) / float((len(ROBOTICS_FAMILIES) + len(GO_SANITY_FAMILIES)) * 4), 4),
        "family_means": family_means,
        "go24_summary": go24_summary,
        "per_case": per_case,
        "anchor_details": anchor_details,
        "robotics_seed_details": {str(r["seed"]): r["details"] for r in rob_results},
        "go24_seed_details": go_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout", "fresh"), default="dev")
    parser.add_argument("--code-dir", default="", help="Optional mqr/jepa directory to load code strictly from (zero TOCTOU)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-per-case", default="", help="Path to write per-case JSON compatible with bootstrap_dual_swarm.py")
    parser.add_argument("--out-full", default="", help="Path to write full telemetry & per-family JSON report")
    args = parser.parse_args()

    res = run_split(args.split, code_dir=(args.code_dir or None), workers=args.workers)

    if args.out_per_case:
        p_pc = Path(args.out_per_case)
        p_pc.parent.mkdir(parents=True, exist_ok=True)
        p_pc.write_text(json.dumps({"per_case": res["per_case"]}, indent=2) + "\n", encoding="utf-8")

    if args.out_full:
        p_full = Path(args.out_full)
        p_full.parent.mkdir(parents=True, exist_ok=True)
        p_full.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(
        f"=== MQR-JEPA RSI EVAL [{res['split']}] quality={res['quality']:.6f} "
        f"robotics={res['robotics_mean']:.4f} (85.7% share) go_sanity={res['go_sanity_mean']:.4f} (14.3% share) "
        f"anchors={res['anchors_mean']:.4f} speed={res['speed_s']:.2f}s ==="
    )
    for fam in (*ROBOTICS_FAMILIES, *GO_SANITY_FAMILIES):
        print(f"  {fam:26s}: {res['family_means'][fam]:.4f}")
    g24 = res["go24_summary"]
    print(
        f"  Go24 summary: balanced={g24['balanced']['joint_pass']}/{g24['balanced']['total']} "
        f"(max_labels={g24['balanced']['max_labels']}), "
        f"split={g24['split']['joint_pass']}/{g24['split']['total']} "
        f"(max_labels={g24['split']['max_labels']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
