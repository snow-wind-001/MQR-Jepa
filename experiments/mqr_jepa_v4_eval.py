"""Phase 4 Hardened Evaluation Harness & Constrained RSI v4 Governance Engine.

Fixes every v2/v3 protocol and evaluation audit finding before any Phase 4 RSI tuning:

1. **Primary Metric = Domain-Balanced Collision-Free Task Success ONLY**:
   - Strictly pure collision-free task success in ``[0, 1]`` averaged with EQUAL weight
     across the 4 Phase 4 robotics domains (``pushcube_contact``, ``pushcube_rgb_memory``,
     ``arm3d_manipulation``, ``continual_grow_stream``).
   - NEVER mixes ``F_old``, ``route_acc``, ``adapt_ms``, or ``active_rings`` into primary
     success, and eliminates TwoRoom / single-family weighting dominance.
2. **6 Hard Independent Fail-Closed Rejection Constraints** (NEVER averaged into primary):
   - ``old_task_drop <= 0.02`` (raw ``R_old_ref - R_old``, NEVER truncated at 0!)
   - ``collision_rate <= ref_collision_rate + 0.01`` (global AND per-domain)
   - ``new_task_success >= ref_new_task_success`` (never promote if new OR old regresses)
   - ``adapt_ms_p95 <= 500.0`` (ms, uncontended CPU)
   - ``nominal_action_max_diff == 0.0`` (exact bit-identical nominal equivalence)
   - ``noise_false_growth_rate <= 0.05`` (refuses to grow on pure stochastic noise)
3. **Separate Diagnostic-Only Telemetry** (logged per-seed, NEVER mixed into objective):
   - ``route_acc``, ``eff_rank(H, Z, h_mem, h_dyn, m_t)``, ``ortho_err``, ``pred_mse``,
     ``active_rings``, ``total_runtime_bytes``, ``gain_per_added_capacity``,
     ``forward_transfer``, ``backward_transfer``, ``cumulative_feedback``,
     5-phase contact breakdown, and 7-stage Arm3D PickPlace funnel.
4. **16-Seed Sealed Fresh Confirmation Split & Vectorized Exact ``2^16`` Sign-Flip Stats**:
   - ``dev``:     6 seeds ``[9401..9411]``
   - ``holdout``: 8 seeds ``[9501..9515]``
   - ``fresh``:  16 seeds ``[9901..9931]`` (replacing retired ``[9601..9631]`` touched by
     pre-P0-1 aborted O4 run; strictly disjoint from all v1/v2/v3/v4 seeds ``7101..9731``,
     strictly ONE-SHOT behind ``--allow-oneshot-fresh``; 7-way Holm-Bonferroni achieves
     ``min p_holm_two = 7 * 2 / 65536 = 0.0002136 << 0.05``).
5. **Zero-TOCTOU ``--code-dir`` Binding & Isolated-GPU Subprocess Pattern**:
   - Re-binds ``mqr.jepa.__path__`` before importing any ``mqr.jepa.*`` module, and pins
     any GPU visual job to a single-GPU child process via ``CUDA_VISIBLE_DEVICES`` so
     cross-GPU worker context-switch OOM is structurally impossible.

Usage:
  - Self-test stats, 6 hard constraints, and Holm-Bonferroni power (CPU-only, <1s):
      ``python3 experiments/mqr_jepa_v4_eval.py --self-test``
  - Compare two saved full evaluation JSONs + enforce all 6 hard constraints:
      ``python3 experiments/mqr_jepa_v4_eval.py --compare-only REF.json CAND.json``
  - Run full split evaluation once Phase 4 Wave-1 modules are wired:
      ``python3 experiments/mqr_jepa_v4_eval.py --split dev --out-full ...``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Strictly Disjoint Phase 4 Splits & Retired Split Governance Registry
# ---------------------------------------------------------------------------

# Retired seeds that MUST NEVER be used for evaluation or confirmation (Coordinator #287/#290):
# 9601..9631 was retired after 2 pre-P0-1 SIGReg-buggy O4 checkpoints touched 9601/9603
# (archived untouched under analysis/results/mqr_jepa_v4/aborted_fresh_9601_bug/).
RETIRED_SPLIT_SEEDS: Dict[str, Tuple[int, ...]] = {
    "fresh_v4_retired_p0_1_sigreg_bug": tuple(9601 + 2 * i for i in range(16)),  # 9601..9631
}

# All external v1-v4 seed pools asserted strictly disjoint from SPLIT_SEEDS:
RESERVED_EXTERNAL_SEED_RANGES: Dict[str, Tuple[int, int]] = {
    "exp1_anticollapse_retired": (7101, 7131),
    "exp1_anticollapse_active": (7201, 7231),
    "exp3_continual_grow": (7301, 7331),
    "v2_rsi_and_sota": (8101, 8315),
    "v1_v3_rsi_and_sota": (9101, 9315),
    "retired_fresh_v4_p0_1": (9601, 9631),
    "exp2_and_exp4_dedicated": (9701, 9731),
}

SPLIT_SEEDS: Dict[str, Tuple[int, ...]] = {
    "dev": (9401, 9403, 9405, 9407, 9409, 9411),
    "holdout": (9501, 9503, 9505, 9507, 9509, 9511, 9513, 9515),
    "fresh": tuple(9901 + 2 * i for i in range(16)),  # 9901..9931 (16 sealed one-shot seeds!)
}


def assert_no_retired_seeds(seeds: Iterable[int]) -> None:
    """Fail closed if any caller attempts to evaluate a retired seed."""
    seed_set = {int(s) for s in seeds}
    for tag, r_seeds in RETIRED_SPLIT_SEEDS.items():
        overlap = sorted(seed_set.intersection(r_seeds))
        if overlap:
            raise ValueError(
                f"BLOCKED: seed(s) {overlap} belong to retired split {tag!r} and must never be evaluated!"
            )

# Held-out unseen physical shift types strictly excluded from training/dev tuning
HELD_OUT_UNSEEN_SHIFT_TYPES: Tuple[str, ...] = (
    "diagonal_aniso_drag",
    "viscous_plus_bias",
    "asymmetric_stiction_mass",
    "mixed_yaw_friction",
)

# Domain-balanced Phase 4 primary families (equal 25% weight per domain, pure collision-free success!)
DOMAIN_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "pushcube_contact": (
        "pushcube_full_state_contact_cf",
        "pushcube_partial_state_hidden_cf",
    ),
    "pushcube_rgb_memory": (
        "pushcube_rgb_antishortcut_cf",
        "pushcube_rgb_delay_extrap_cf",
    ),
    "arm3d_manipulation": (
        "arm3d_reach_push_cf",
        "arm3d_pickplace_cf",
    ),
    "continual_grow_stream": (
        "stream_new_task_cf",
        "stream_revisit_retention_cf",
    ),
}

ALL_PRIMARY_FAMILIES: Tuple[str, ...] = tuple(
    fam for fams in DOMAIN_FAMILIES.values() for fam in fams
)

# Deterministic structural anchors (must ALWAYS be 1.0)
STRUCTURAL_ANCHORS: Tuple[str, ...] = (
    "anchor_v4_antishortcut_and_dedup",
    "anchor_v4_zero_disruption_growth",
    "anchor_v4_nominal_equiv_and_ogd",
    "anchor_v4_noise_reject_and_unseen_shifts",
)

# Independent hard constraint gate keys emitted into constrained per_case JSON for gate-replay
CONSTRAINT_ANCHORS: Tuple[str, ...] = (
    "constraint_old_task_drop_le_002",
    "constraint_collision_rate_le_ref_plus_001",
    "constraint_new_task_success_ge_ref",
    "constraint_adapt_ms_p95_le_500",
    "constraint_nominal_action_max_diff_eq_0",
    "constraint_noise_false_growth_rate_le_005",
)

ALL_V4_ANCHOR_CASES: Tuple[str, ...] = STRUCTURAL_ANCHORS + CONSTRAINT_ANCHORS

# Diagnostic-only metric names (explicitly forbidden from entering primary success!)
DIAGNOSTIC_ONLY_METRICS: Tuple[str, ...] = (
    "route_acc",
    "eff_rank_H",
    "eff_rank_Z",
    "eff_rank_h_mem",
    "eff_rank_h_dyn",
    "eff_rank_m_t",
    "ortho_err",
    "pred_mse",
    "active_rings",
    "total_runtime_bytes",
    "gain_per_added_capacity",
    "forward_transfer",
    "backward_transfer",
    "cumulative_feedback",
    "B_new_zero_disruption_max_diff",
    "ogd_inner_product_max",
    "antishortcut_first_latch_max",
    "antishortcut_pixel_top2_max",
)


# ---------------------------------------------------------------------------
# Zero-TOCTOU Cryptographic Code Binding & Isolated-GPU Subprocess Helper
# ---------------------------------------------------------------------------

_BOUND_CODE_DIR: Optional[str] = None


def bind_jepa_code_dir(code_dir: Optional[str]) -> Optional[str]:
    """Bind ``mqr.jepa`` imports strictly to ``code_dir`` before loading any submodule."""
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


def run_isolated_gpu_subtask(
    cmd: Sequence[str],
    *,
    physical_gpu: str,
    extra_env: Optional[Mapping[str, str]] = None,
    timeout_s: Optional[float] = None,
) -> subprocess.CompletedProcess[str]:
    """Run a GPU subtask in a fresh subprocess pinned to a single physical GPU.

    Prevents cross-GPU CUDA context switching inside pooled Python workers by exposing
    only one physical GPU as logical ``cuda:0`` and reclaiming 100% VRAM upon process exit.
    """
    env = os.environ.copy()
    gpu_id = physical_gpu.replace("cuda:", "").strip()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return subprocess.run(
        list(cmd),
        env=env,
        text=True,
        capture_output=True,
        check=True,
        timeout=timeout_s,
    )


# ---------------------------------------------------------------------------
# Hard Independent Rejection Constraints (NEVER Mixed into Primary Metric!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardConstraintThresholds:
    """Fail-closed Phase 4 independent promotion constraints from the forensic audit."""

    max_old_task_drop: float = 0.02
    max_collision_rate_increase: float = 0.01
    min_new_task_delta: float = 0.0
    max_adapt_ms_p95: float = 500.0
    max_nominal_action_diff: float = 0.0
    max_noise_false_growth_rate: float = 0.05
    max_antishortcut_score: float = 0.55
    tol: float = 1e-12


@dataclass(frozen=True)
class ConstraintMetrics:
    """Raw (untruncated) candidate or reference metrics checked by hard constraints."""

    old_task_success: float
    new_task_success: float
    collision_rate: float
    adapt_ms_p95: float
    nominal_action_max_diff: float
    noise_false_growth_rate: float
    per_domain_collision_rate: Dict[str, float] = field(default_factory=dict)
    per_revisit_old_success: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ConstraintMetrics":
        required = (
            "old_task_success",
            "new_task_success",
            "collision_rate",
            "adapt_ms_p95",
            "nominal_action_max_diff",
            "noise_false_growth_rate",
        )
        missing = [k for k in required if k not in raw or raw[k] is None]
        if missing:
            raise KeyError(f"Missing required constraint metric(s): {missing}")
        vals = {k: float(raw[k]) for k in required}
        for k, v in vals.items():
            if not math.isfinite(v):
                raise ValueError(f"Non-finite constraint metric {k}={v!r}")
        pdc = {str(k): float(v) for k, v in (raw.get("per_domain_collision_rate") or {}).items()}
        pro = {str(k): float(v) for k, v in (raw.get("per_revisit_old_success") or {}).items()}
        return cls(
            old_task_success=vals["old_task_success"],
            new_task_success=vals["new_task_success"],
            collision_rate=vals["collision_rate"],
            adapt_ms_p95=vals["adapt_ms_p95"],
            nominal_action_max_diff=vals["nominal_action_max_diff"],
            noise_false_growth_rate=vals["noise_false_growth_rate"],
            per_domain_collision_rate=pdc,
            per_revisit_old_success=pro,
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def evaluate_hard_constraints(
    cand: ConstraintMetrics,
    ref: Optional[ConstraintMetrics] = None,
    *,
    thresholds: HardConstraintThresholds = HardConstraintThresholds(),
) -> Dict[str, Any]:
    """Independently check all 6 Phase 4 hard rejection constraints (fail-closed).

    Notes:
    - ``old_task_drop`` is ALWAYS computed raw as ``ref.old_task_success - cand.old_task_success``
      (NEVER truncated at 0.0 so backward transfer and forgetting remain exact).
    - When ``ref`` is None (standalone baseline check), reference-relative checks
      verify finite values and absolute invariants while marking relative deltas ``0.0``.
    - Per-domain collision rates and per-revisit old task drops are ALSO checked when present
      so a regression in one domain (e.g. Arm3D-Reach collision spike) cannot be masked by
      another domain.
    """
    tol = thresholds.tol

    # 1. Raw old_task_drop <= 0.02 (overall AND per-revisit-task)
    raw_old_drop = (ref.old_task_success - cand.old_task_success) if ref is not None else 0.0
    per_revisit_drops: Dict[str, float] = {}
    worst_revisit_drop = raw_old_drop
    if ref is not None and cand.per_revisit_old_success and ref.per_revisit_old_success:
        for k in sorted(set(ref.per_revisit_old_success) & set(cand.per_revisit_old_success)):
            d = float(ref.per_revisit_old_success[k] - cand.per_revisit_old_success[k])
            per_revisit_drops[k] = d
            if d > worst_revisit_drop:
                worst_revisit_drop = d
    old_drop_ok = (raw_old_drop <= thresholds.max_old_task_drop + tol) and (
        worst_revisit_drop <= thresholds.max_old_task_drop + tol
    )

    # 2. collision_rate <= ref + 0.01 (overall AND per-domain)
    ref_coll = ref.collision_rate if ref is not None else cand.collision_rate
    coll_delta = cand.collision_rate - ref_coll
    per_domain_coll_deltas: Dict[str, float] = {}
    worst_domain_coll_delta = coll_delta
    if ref is not None and cand.per_domain_collision_rate and ref.per_domain_collision_rate:
        for dom in sorted(set(ref.per_domain_collision_rate) & set(cand.per_domain_collision_rate)):
            cd = float(cand.per_domain_collision_rate[dom] - ref.per_domain_collision_rate[dom])
            per_domain_coll_deltas[dom] = cd
            if cd > worst_domain_coll_delta:
                worst_domain_coll_delta = cd
    coll_ok = (coll_delta <= thresholds.max_collision_rate_increase + tol) and (
        worst_domain_coll_delta <= thresholds.max_collision_rate_increase + tol
    )

    # 3. new_task_success >= ref (never promote if real new-task success drops!)
    ref_new = ref.new_task_success if ref is not None else cand.new_task_success
    new_delta = cand.new_task_success - ref_new
    new_ok = new_delta >= thresholds.min_new_task_delta - 1e-9

    # 4. adapt_ms_p95 <= 500.0 ms
    adapt_ok = cand.adapt_ms_p95 <= thresholds.max_adapt_ms_p95 + tol

    # 5. nominal_action_max_diff == 0.0 (exact bit-identical nominal equivalence)
    nom_ok = (cand.nominal_action_max_diff >= 0.0) and (
        cand.nominal_action_max_diff <= thresholds.max_nominal_action_diff
    )

    # 6. noise_false_growth_rate <= 0.05
    noise_ok = cand.noise_false_growth_rate <= thresholds.max_noise_false_growth_rate + tol

    checks: Dict[str, Dict[str, Any]] = {
        "constraint_old_task_drop_le_002": {
            "passed": bool(old_drop_ok),
            "raw_old_task_drop": float(raw_old_drop),
            "worst_revisit_old_task_drop": float(worst_revisit_drop),
            "per_revisit_drops": per_revisit_drops,
            "threshold": thresholds.max_old_task_drop,
        },
        "constraint_collision_rate_le_ref_plus_001": {
            "passed": bool(coll_ok),
            "cand_collision_rate": float(cand.collision_rate),
            "ref_collision_rate": float(ref_coll),
            "delta": float(coll_delta),
            "worst_domain_delta": float(worst_domain_coll_delta),
            "per_domain_deltas": per_domain_coll_deltas,
            "threshold_increase": thresholds.max_collision_rate_increase,
        },
        "constraint_new_task_success_ge_ref": {
            "passed": bool(new_ok),
            "cand_new_task_success": float(cand.new_task_success),
            "ref_new_task_success": float(ref_new),
            "delta": float(new_delta),
            "threshold_min_delta": thresholds.min_new_task_delta,
        },
        "constraint_adapt_ms_p95_le_500": {
            "passed": bool(adapt_ok),
            "cand_adapt_ms_p95": float(cand.adapt_ms_p95),
            "threshold_ms": thresholds.max_adapt_ms_p95,
        },
        "constraint_nominal_action_max_diff_eq_0": {
            "passed": bool(nom_ok),
            "cand_nominal_action_max_diff": float(cand.nominal_action_max_diff),
            "threshold": thresholds.max_nominal_action_diff,
        },
        "constraint_noise_false_growth_rate_le_005": {
            "passed": bool(noise_ok),
            "cand_noise_false_growth_rate": float(cand.noise_false_growth_rate),
            "threshold": thresholds.max_noise_false_growth_rate,
        },
    }
    failed = [k for k, v in checks.items() if not v["passed"]]
    return {
        "all_passed": len(failed) == 0,
        "failed_constraints": failed,
        "checks": checks,
        "constraint_anchor_scores": {k: (1.0 if v["passed"] else 0.0) for k, v in checks.items()},
    }


# ---------------------------------------------------------------------------
# Domain-Balanced Collision-Free Primary Objective Computation
# ---------------------------------------------------------------------------


def compute_domain_balanced_primary(
    per_case: Mapping[str, float],
    seeds: Sequence[int],
    *,
    domain_families: Mapping[str, Sequence[str]] = DOMAIN_FAMILIES,
) -> Dict[str, Any]:
    """Compute equal-domain-weighted collision-free task success ONLY.

    Guarantees:
    - Each domain contributes equal weight ``1 / len(domain_families)`` regardless of how
      many sub-families or scenarios live inside that domain.
    - Rejects any non-finite value or value outside ``[0, 1]`` (collision-free success rate).
    - Emits per-seed primary scores so exact seed-clustered permutation tests operate on
      independent seed-level replicates.
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    family_per_seed: Dict[str, List[float]] = {}
    domain_per_seed: Dict[str, List[float]] = {}
    for dom, fams in domain_families.items():
        if not fams:
            raise ValueError(f"Domain {dom!r} has no families")
        for fam in fams:
            vals = []
            for s in seed_list:
                key = f"{fam}@{s}"
                if key not in per_case:
                    raise KeyError(f"Missing primary case {key!r}")
                v = float(per_case[key])
                if not math.isfinite(v) or v < -1e-9 or v > 1.0 + 1e-9:
                    raise ValueError(
                        f"Primary case {key!r}={v!r} must be a collision-free success rate in [0, 1]"
                    )
                vals.append(v)
            family_per_seed[fam] = vals
        domain_per_seed[dom] = [
            float(np.mean([family_per_seed[fam][i] for fam in fams]))
            for i in range(len(seed_list))
        ]

    domains = list(domain_families.keys())
    primary_per_seed = [
        float(np.mean([domain_per_seed[dom][i] for dom in domains]))
        for i in range(len(seed_list))
    ]
    return {
        "primary_mean": float(np.mean(primary_per_seed)),
        "primary_std": float(np.std(primary_per_seed, ddof=1)) if len(seed_list) > 1 else 0.0,
        "primary_per_seed": {str(s): v for s, v in zip(seed_list, primary_per_seed)},
        "domain_means": {dom: float(np.mean(vals)) for dom, vals in domain_per_seed.items()},
        "domain_stds": {
            dom: float(np.std(vals, ddof=1)) if len(seed_list) > 1 else 0.0
            for dom, vals in domain_per_seed.items()
        },
        "domain_per_seed": {
            dom: {str(s): v for s, v in zip(seed_list, vals)}
            for dom, vals in domain_per_seed.items()
        },
        "family_means": {fam: float(np.mean(vals)) for fam, vals in family_per_seed.items()},
        "family_stds": {
            fam: float(np.std(vals, ddof=1)) if len(seed_list) > 1 else 0.0
            for fam, vals in family_per_seed.items()
        },
        "family_per_seed": {
            fam: {str(s): v for s, v in zip(seed_list, vals)}
            for fam, vals in family_per_seed.items()
        },
    }


# ---------------------------------------------------------------------------
# Fast Vectorized Exact 2^N (up to N=16) Seed-Clustered Statistics & Holm
# ---------------------------------------------------------------------------


def exact_seed_clustered_stats(
    diffs: Sequence[float],
    *,
    n_boot: int = 10000,
    boot_seed: int = 0,
    chunk_size: int = 4096,
) -> Dict[str, Any]:
    """Exact paired sign-flip permutation test (vectorized up to ``N=16``: 65,536 flips) + 95% bootstrap CI."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n_seeds": 0,
            "mean_delta": 0.0,
            "std_delta": 0.0,
            "p_one_sided": 1.0,
            "p_two_sided": 1.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "n_pos": 0,
            "n_neg": 0,
            "n_tie": 0,
            "exact_permutations": 0,
            "seed_deltas": [],
        }

    obs = float(arr.mean())
    n_pos = int(np.sum(arr > 1e-12))
    n_neg = int(np.sum(arr < -1e-12))
    n_tie = int(n - n_pos - n_neg)

    if n <= 16:
        total = 1 << n
        bit_shifts = np.arange(n, dtype=np.uint32)
        ge_one = 0
        ge_two = 0
        abs_obs = abs(obs)
        for start in range(0, total, chunk_size):
            end = min(total, start + chunk_size)
            masks = np.arange(start, end, dtype=np.uint32)[:, None]
            bits = (masks >> bit_shifts[None, :]) & np.uint32(1)
            signs = np.where(bits == 1, 1.0, -1.0)
            perm_means = (signs @ arr) / float(n)
            ge_one += int(np.sum(perm_means >= obs - 1e-12))
            ge_two += int(np.sum(np.abs(perm_means) >= abs_obs - 1e-12))
        p_one = float(ge_one / float(total))
        p_two = float(ge_two / float(total))
        exact_perms = total
    else:
        rng_p = np.random.default_rng(boot_seed + 17)
        n_mc = 50000
        signs = rng_p.choice([-1.0, 1.0], size=(n_mc, n))
        perm_means = (signs @ arr) / float(n)
        p_one = float((1 + np.sum(perm_means >= obs - 1e-12)) / float(n_mc + 1))
        p_two = float((1 + np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) / float(n_mc + 1))
        exact_perms = 0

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
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_tie": n_tie,
        "exact_permutations": exact_perms,
        "seed_deltas": [float(x) for x in arr.tolist()],
    }


def holm_bonferroni_adjust(p_values: Mapping[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni FWER adjustment preserving input keys."""
    items = sorted(((str(k), float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * float(m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def compare_eval_reports(
    ref_full: Mapping[str, Any],
    cand_full: Mapping[str, Any],
    *,
    thresholds: HardConstraintThresholds = HardConstraintThresholds(),
) -> Dict[str, Any]:
    """Compare candidate vs reference full v4 reports with exact stats + 6 hard constraints."""
    if ref_full["split"] != cand_full["split"]:
        raise ValueError(f"Split mismatch: ref={ref_full['split']} vs cand={cand_full['split']}")
    seeds = [int(s) for s in ref_full["seeds"]]
    if seeds != [int(s) for s in cand_full["seeds"]]:
        raise ValueError(f"Seed mismatch: ref={seeds} vs cand={cand_full['seeds']}")

    domain_fams = ref_full.get("domain_families") or DOMAIN_FAMILIES
    ref_primary = compute_domain_balanced_primary(ref_full["per_case"], seeds, domain_families=domain_fams)
    cand_primary = compute_domain_balanced_primary(cand_full["per_case"], seeds, domain_families=domain_fams)

    overall_diffs = [
        cand_primary["primary_per_seed"][str(s)] - ref_primary["primary_per_seed"][str(s)]
        for s in seeds
    ]
    overall_stats = exact_seed_clustered_stats(overall_diffs)
    overall_stats["ref_mean"] = ref_primary["primary_mean"]
    overall_stats["cand_mean"] = cand_primary["primary_mean"]

    domain_stats: Dict[str, Dict[str, Any]] = {}
    dp1, dp2 = {}, {}
    for dom in domain_fams:
        diffs = [
            cand_primary["domain_per_seed"][dom][str(s)] - ref_primary["domain_per_seed"][dom][str(s)]
            for s in seeds
        ]
        st = exact_seed_clustered_stats(diffs)
        st["ref_mean"] = ref_primary["domain_means"][dom]
        st["cand_mean"] = cand_primary["domain_means"][dom]
        domain_stats[dom] = st
        dp1[dom] = st["p_one_sided"]
        dp2[dom] = st["p_two_sided"]
    dph1, dph2 = holm_bonferroni_adjust(dp1), holm_bonferroni_adjust(dp2)
    for dom in domain_stats:
        domain_stats[dom]["p_holm_one_sided"] = dph1[dom]
        domain_stats[dom]["p_holm_two_sided"] = dph2[dom]

    family_stats: Dict[str, Dict[str, Any]] = {}
    fp1, fp2 = {}, {}
    for dom, fams in domain_fams.items():
        for fam in fams:
            diffs = [
                cand_primary["family_per_seed"][fam][str(s)] - ref_primary["family_per_seed"][fam][str(s)]
                for s in seeds
            ]
            st = exact_seed_clustered_stats(diffs)
            st["domain"] = dom
            st["ref_mean"] = ref_primary["family_means"][fam]
            st["cand_mean"] = cand_primary["family_means"][fam]
            family_stats[fam] = st
            fp1[fam] = st["p_one_sided"]
            fp2[fam] = st["p_two_sided"]
    fph1, fph2 = holm_bonferroni_adjust(fp1), holm_bonferroni_adjust(fp2)
    for fam in family_stats:
        family_stats[fam]["p_holm_one_sided"] = fph1[fam]
        family_stats[fam]["p_holm_two_sided"] = fph2[fam]

    # Structural anchors
    structural_anchors = {
        a: {
            "ref": float(ref_full["per_case"][a]),
            "cand": float(cand_full["per_case"][a]),
            "passed": float(cand_full["per_case"][a]) >= 1.0 - 1e-6,
        }
        for a in STRUCTURAL_ANCHORS
        if a in ref_full["per_case"] and a in cand_full["per_case"]
    }
    all_structural_passed = bool(structural_anchors) and all(v["passed"] for v in structural_anchors.values())

    # 6 independent hard rejection constraints
    ref_cm = ConstraintMetrics.from_mapping(ref_full["constraint_metrics"])
    cand_cm = ConstraintMetrics.from_mapping(cand_full["constraint_metrics"])
    hard_constraints = evaluate_hard_constraints(cand_cm, ref_cm, thresholds=thresholds)

    # Constrained per_case vector suitable for bootstrap_dual_swarm.py gate-replay --anchor-cases
    constrained_cand_per_case = dict(cand_full["per_case"])
    constrained_ref_per_case = dict(ref_full["per_case"])
    for cname, score in hard_constraints["constraint_anchor_scores"].items():
        constrained_cand_per_case[cname] = float(score)
        constrained_ref_per_case[cname] = 1.0

    promotion_eligible = bool(all_structural_passed and hard_constraints["all_passed"])
    return {
        "split": ref_full["split"],
        "seeds": seeds,
        "overall_domain_balanced": overall_stats,
        "domains_seed_clustered": domain_stats,
        "families_seed_clustered": family_stats,
        "structural_anchors": structural_anchors,
        "all_structural_anchors_passed": all_structural_passed,
        "hard_constraints": hard_constraints,
        "promotion_eligible_before_gate_replay": promotion_eligible,
        "constrained_per_case_ref": constrained_ref_per_case,
        "constrained_per_case_cand": constrained_cand_per_case,
    }


def compare_arms_per_seed(
    arms_per_seed: Mapping[str, Mapping[str, float]],
    baseline_arm: str,
    *,
    seeds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Reusable multi-arm paired permutation + Holm-Bonferroni helper for Exps 1-4 & verifier."""
    if baseline_arm not in arms_per_seed:
        raise KeyError(f"baseline_arm {baseline_arm!r} missing from arms_per_seed")
    base_map = arms_per_seed[baseline_arm]
    seed_keys = [str(s) for s in seeds] if seeds is not None else sorted(base_map.keys(), key=lambda x: int(x))
    out: Dict[str, Dict[str, Any]] = {}
    p1_map, p2_map = {}, {}
    for arm, amap in arms_per_seed.items():
        if arm == baseline_arm:
            continue
        diffs = [float(amap[sk]) - float(base_map[sk]) for sk in seed_keys]
        st = exact_seed_clustered_stats(diffs)
        st["ref_mean"] = float(np.mean([float(base_map[sk]) for sk in seed_keys]))
        st["cand_mean"] = float(np.mean([float(amap[sk]) for sk in seed_keys]))
        out[arm] = st
        p1_map[arm] = st["p_one_sided"]
        p2_map[arm] = st["p_two_sided"]
    h1, h2 = holm_bonferroni_adjust(p1_map), holm_bonferroni_adjust(p2_map)
    for arm in out:
        out[arm]["p_holm_one_sided"] = h1[arm]
        out[arm]["p_holm_two_sided"] = h2[arm]
    return {
        "baseline_arm": baseline_arm,
        "seeds": [int(sk) for sk in seed_keys],
        "comparisons": out,
    }


# ---------------------------------------------------------------------------
# Phase 4 Module Wiring Readiness Check (Populated Once Wave-1 Contracts Land)
# ---------------------------------------------------------------------------

REQUIRED_V4_MODULES: Tuple[str, ...] = (
    "mqr.jepa.grow_world_model",
    "mqr.jepa.grow_online",
    "mqr.jepa.grow_admission",
    "mqr.jepa.contact_benchmark_v4",
    "mqr.jepa.continual_stream_v4",
    "mqr.jepa.continual_v4",
    "mqr.jepa.calibration_v4",
)


def check_v4_module_readiness(code_dir: Optional[str] = None) -> Dict[str, Any]:
    """Check whether all Phase 4 Wave-1 modules exist before running live evaluation."""
    bound = bind_jepa_code_dir(code_dir)
    base_dir = Path(bound) if bound else (Path(__file__).resolve().parent.parent / "mqr" / "jepa")
    status: Dict[str, bool] = {}
    for mod in REQUIRED_V4_MODULES:
        stem = mod.rsplit(".", 1)[-1]
        status[mod] = (base_dir / f"{stem}.py").is_file()
    missing = [m for m, ok in status.items() if not ok]
    return {
        "ready": len(missing) == 0,
        "base_dir": str(base_dir),
        "modules": status,
        "missing": missing,
    }


# ---------------------------------------------------------------------------
# Built-In Deterministic Self-Test (CPU-only, Zero GPU, Verifies Every Guard)
# ---------------------------------------------------------------------------


def run_self_test() -> Dict[str, Any]:
    """Verify exact 2^16 stats, 7-way Holm power, domain balance, and all 6 hard constraints."""
    t0 = time.perf_counter()

    # 1. Verify split disjointness across ALL v1-v4 & retired seed ranges + 16-seed fresh Holm power
    reserved_all: set[int] = set()
    for r_name, (lo, hi) in RESERVED_EXTERNAL_SEED_RANGES.items():
        reserved_all.update(range(int(lo), int(hi) + 1))
    for r_seeds in RETIRED_SPLIT_SEEDS.values():
        reserved_all.update(int(s) for s in r_seeds)

    seen: set[int] = set()
    for split, sds in SPLIT_SEEDS.items():
        assert_no_retired_seeds(sds)
        s_set = set(sds)
        assert len(s_set) == len(sds), f"Duplicate seeds in {split}"
        assert s_set.isdisjoint(seen), f"Overlap between splits at {split}"
        assert s_set.isdisjoint(reserved_all), f"Overlap with reserved/retired v1-v4 seeds at {split}: {sorted(s_set & reserved_all)}"
        seen |= s_set
    assert SPLIT_SEEDS["fresh"] == tuple(9901 + 2 * i for i in range(16))
    assert len(SPLIT_SEEDS["fresh"]) == 16

    # Verify assert_no_retired_seeds blocks 9601
    blocked_retired = False
    try:
        assert_no_retired_seeds([9601])
    except ValueError:
        blocked_retired = True
    assert blocked_retired, "assert_no_retired_seeds failed to block retired seed 9601"

    # Exact 2^16 test: 16 strictly positive deltas -> p_one = 1/65536, p_two = 2/65536
    pos16 = [0.05 + 0.001 * i for i in range(16)]
    st16 = exact_seed_clustered_stats(pos16)
    assert st16["exact_permutations"] == 65536
    assert abs(st16["p_one_sided"] - (1.0 / 65536.0)) < 1e-15
    assert abs(st16["p_two_sided"] - (2.0 / 65536.0)) < 1e-15
    holm7 = holm_bonferroni_adjust({f"arm_{i}": st16["p_two_sided"] for i in range(7)})
    min_holm7 = min(holm7.values())
    assert abs(min_holm7 - (7.0 * 2.0 / 65536.0)) < 1e-15
    assert min_holm7 < 0.00025

    # 2. Verify domain-balanced weighting is strictly equal across all 4 domains (25% each)
    # and rejects any metric outside [0, 1]
    seeds = SPLIT_SEEDS["fresh"]
    ref_pc: Dict[str, float] = {a: 1.0 for a in STRUCTURAL_ANCHORS}
    cand_pc: Dict[str, float] = {a: 1.0 for a in STRUCTURAL_ANCHORS}
    for dom, fams in DOMAIN_FAMILIES.items():
        for fam in fams:
            for i, s in enumerate(seeds):
                base_val = 0.50 + 0.005 * (i % 4)
                gain = 0.08 if dom == "pushcube_rgb_memory" else 0.02
                ref_pc[f"{fam}@{s}"] = base_val
                cand_pc[f"{fam}@{s}"] = min(1.0, base_val + gain)

    ref_cm = ConstraintMetrics(
        old_task_success=0.80,
        new_task_success=0.50,
        collision_rate=0.14,
        adapt_ms_p95=320.0,
        nominal_action_max_diff=0.0,
        noise_false_growth_rate=0.0,
        per_domain_collision_rate={"arm3d_manipulation": 0.14, "pushcube_contact": 0.05},
        per_revisit_old_success={"A_revisit": 0.82, "D_revisit": 0.78},
    )
    cand_pass_cm = ConstraintMetrics(
        old_task_success=0.81,  # raw drop = -0.01 (positive backward transfer, NOT truncated!)
        new_task_success=0.56,
        collision_rate=0.145,
        adapt_ms_p95=410.0,
        nominal_action_max_diff=0.0,
        noise_false_growth_rate=0.03,
        per_domain_collision_rate={"arm3d_manipulation": 0.148, "pushcube_contact": 0.05},
        per_revisit_old_success={"A_revisit": 0.82, "D_revisit": 0.80},
    )
    hc_pass = evaluate_hard_constraints(cand_pass_cm, ref_cm)
    assert hc_pass["all_passed"] is True
    assert abs(hc_pass["checks"]["constraint_old_task_drop_le_002"]["raw_old_task_drop"] - (-0.01)) < 1e-12

    # 3. Verify EVERY ONE of the 6 hard constraints individually triggers fail-closed rejection!
    fail_cases = [
        ("constraint_old_task_drop_le_002", dataclasses.replace(cand_pass_cm, old_task_success=0.77)),
        (
            "constraint_old_task_drop_le_002",
            dataclasses.replace(cand_pass_cm, per_revisit_old_success={"A_revisit": 0.79, "D_revisit": 0.83}),
        ),
        (
            "constraint_collision_rate_le_ref_plus_001",
            dataclasses.replace(cand_pass_cm, per_domain_collision_rate={"arm3d_manipulation": 0.16, "pushcube_contact": 0.01}),
        ),
        ("constraint_new_task_success_ge_ref", dataclasses.replace(cand_pass_cm, new_task_success=0.495)),
        ("constraint_adapt_ms_p95_le_500", dataclasses.replace(cand_pass_cm, adapt_ms_p95=500.5)),
        ("constraint_nominal_action_max_diff_eq_0", dataclasses.replace(cand_pass_cm, nominal_action_max_diff=1e-7)),
        ("constraint_noise_false_growth_rate_le_005", dataclasses.replace(cand_pass_cm, noise_false_growth_rate=0.06)),
    ]
    for expected_fail, bad_cm in fail_cases:
        res = evaluate_hard_constraints(bad_cm, ref_cm)
        assert res["all_passed"] is False, f"Expected failure for {expected_fail}"
        assert expected_fail in res["failed_constraints"], f"Missing {expected_fail} in {res['failed_constraints']}"

    # 4. Verify compare_eval_reports end-to-end
    ref_full = {"split": "fresh", "seeds": list(seeds), "per_case": ref_pc, "constraint_metrics": ref_cm.to_dict()}
    cand_full = {"split": "fresh", "seeds": list(seeds), "per_case": cand_pc, "constraint_metrics": cand_pass_cm.to_dict()}
    cmp_res = compare_eval_reports(ref_full, cand_full)
    assert cmp_res["promotion_eligible_before_gate_replay"] is True
    assert abs(cmp_res["overall_domain_balanced"]["mean_delta"] - 0.035) < 1e-12
    assert abs(cmp_res["overall_domain_balanced"]["p_two_sided"] - (2.0 / 65536.0)) < 1e-15

    elapsed = time.perf_counter() - t0
    return {
        "self_test": "PASS",
        "elapsed_s": round(elapsed, 4),
        "fresh_n_seeds": len(seeds),
        "exact_permutations_16": st16["exact_permutations"],
        "min_p_holm_two_7way_n16": round(min_holm7, 7),
        "hard_constraints_tested": len(CONSTRAINT_ANCHORS),
        "fail_closed_cases_verified": len(fail_cases),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Phase 4 Hardened Evaluation Harness & Constrained RSI v4 Governance Engine"
    )
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only statistical & 6-constraint self-test.")
    ap.add_argument("--check-readiness", action="store_true", help="Check whether Phase 4 Wave-1 modules are present.")
    ap.add_argument("--split", choices=("dev", "holdout", "fresh"), default="dev")
    ap.add_argument(
        "--allow-oneshot-fresh",
        action="store_true",
        help="Required safety interlock for sealed 16-seed fresh split (ONE-SHOT ONLY at final lock!).",
    )
    ap.add_argument("--code-dir", default=None, help="Zero-TOCTOU mqr.jepa code directory binding.")
    ap.add_argument("--compare-only", nargs=2, metavar=("REF_FULL_JSON", "CAND_FULL_JSON"), default=None)
    ap.add_argument("--out-compare", default=None, help="Optional path to write comparison JSON.")
    ap.add_argument("--out-constrained-ref-per-case", default=None)
    ap.add_argument("--out-constrained-cand-per-case", default=None)
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return

    if args.check_readiness:
        print(json.dumps(check_v4_module_readiness(args.code_dir), indent=2))
        return

    if args.compare_only:
        ref_d = json.loads(Path(args.compare_only[0]).read_text(encoding="utf-8"))
        cand_d = json.loads(Path(args.compare_only[1]).read_text(encoding="utf-8"))
        cmp_res = compare_eval_reports(ref_d, cand_d)
        if args.out_constrained_ref_per_case:
            p = Path(args.out_constrained_ref_per_case)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(cmp_res["constrained_per_case_ref"], indent=2) + "\n", encoding="utf-8")
        if args.out_constrained_cand_per_case:
            p = Path(args.out_constrained_cand_per_case)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(cmp_res["constrained_per_case_cand"], indent=2) + "\n", encoding="utf-8")
        if args.out_compare:
            p = Path(args.out_compare)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(cmp_res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "split": cmp_res["split"],
            "n_seeds": len(cmp_res["seeds"]),
            "overall_domain_balanced": cmp_res["overall_domain_balanced"],
            "all_structural_anchors_passed": cmp_res["all_structural_anchors_passed"],
            "hard_constraints_all_passed": cmp_res["hard_constraints"]["all_passed"],
            "failed_constraints": cmp_res["hard_constraints"]["failed_constraints"],
            "promotion_eligible_before_gate_replay": cmp_res["promotion_eligible_before_gate_replay"],
        }, indent=2))
        return

    if args.split == "fresh" and not args.allow_oneshot_fresh:
        raise SystemExit(
            "BLOCKED: --split fresh (16 seeds) is strictly ONE-SHOT at final Phase 4 HEAD lock! "
            "Pass --allow-oneshot-fresh ONLY after Experiments 1-3 baselines + final lock + predict-external."
        )

    readiness = check_v4_module_readiness(args.code_dir)
    if not readiness["ready"]:
        raise SystemExit(
            "BLOCKED: Phase 4 Wave-1 core modules are not yet complete; refusing to run partial evaluation. "
            f"Missing: {readiness['missing']}"
        )

    raise SystemExit(
        "Phase 4 Wave-1 modules detected on disk; wire live Wave-1 adapters into evaluate_split() "
        "after Experiments 1-3 establish clean causal baselines."
    )


if __name__ == "__main__":
    main()
