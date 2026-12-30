"""Runner for Route A Stage P0 Memory & Capacity Stress-Test (MQR-JEPA v4).

Executes all 9 comparison arms across Suites T1, T2 (L=16..96), and T3 (S1..S4 + revisits)
in real MuJoCo 3.3.7 PushCubeV4Env (full_state, neutral_body=False) + ContactServo.

Usage:
    python3 experiments/mqr_jepa_route_a_p0.py --split dev --device cuda:0
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mqr.jepa.route_a_p0_memory import (
    CONFIRM_SEEDS,
    DEV_SEEDS,
    P0ProtocolConfig,
    P0_ARM_NAMES,
    aggregate_p0_results,
    run_single_seed_p0,
)
from experiments.mqr_jepa_route_a_p1 import validate_compute_device

DEFAULT_OUT_DIR = ROOT / "analysis" / "results" / "mqr_jepa_v4" / "route_a"


def _code_hashes() -> Dict[str, str]:
    tracked = (
        ROOT / "mqr" / "jepa" / "route_a_p0_memory.py",
        ROOT / "experiments" / "mqr_jepa_route_a_p0.py",
        ROOT / "mqr" / "jepa" / "push_dynamics.py",
        ROOT / "mqr" / "jepa" / "contact_benchmark_v4.py",
        ROOT / "mqr" / "jepa" / "grow_world_model.py",
        ROOT / "mqr" / "jepa" / "zero_fusion.py",
        ROOT / "experiments" / "mqr_jepa_route_a_p1.py",
        ROOT / "mqr" / "online.py",
    )
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _worker_entry(seed: int, cfg: P0ProtocolConfig) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    rec = run_single_seed_p0(seed, cfg, progress=lambda line: print(line, flush=True))
    t1_dyn = rec["suites"]["T1_paired_order_overwrite"]["dynamic_noncomm_ortho_ring"]["bilateral_pair_mujoco_success"]
    t2_dyn = rec["suites"]["T2_unseen_addr_multikey_delay"]["dynamic_noncomm_ortho_ring"]["mean_delay_mujoco_success"]
    t3_dyn = rec["suites"]["T3_progressive_capacity_revisit"]["dynamic_noncomm_ortho_ring"]["all_6phases_eval_mean_success"]
    gates_ok = rec["antishortcut_gates"]["all_passed"]
    print(
        f"[P0 seed={seed}] done in {rec['elapsed_seconds']:.1f}s | gates={gates_ok} | "
        f"dyn_T1_bilat={t1_dyn:.3f} | dyn_T2_mean={t2_dyn:.3f} | dyn_T3_mean={t3_dyn:.3f}",
        flush=True,
    )
    return rec


def _print_summary_table(report: Dict[str, Any]) -> None:
    gate = report["gate_audit_summary"]
    print("\n" + "=" * 108)
    print(
        f"Route A Stage P0 Summary [{report['split']}] | Seeds={report['n_seeds']} | "
        f"Gates Passed={gate['seeds_passing_all_gates']}/{gate['total_seeds']} "
        f"(T1_max_probe={gate['t1_worst_seed_probe_acc']:.3f}, "
        f"T2_max_probe={gate['t2_worst_seed_probe_acc']:.3f}, "
        f"T3_max_probe={gate['t3_worst_seed_probe_acc']:.3f})"
    )
    print("-" * 108)
    header = (
        f"{'Arm':28s} | {'T1_Bilat':>8s} | {'T2_L16':>7s} | {'T2_L96':>7s} | "
        f"{'T3_S4':>7s} | {'T3_Rev':>7s} | {'T3_Drop':>8s} | {'MeanBytes':>10s} | {'StepFLOPs':>9s}"
    )
    print(header)
    print("-" * 108)
    arms = report["arms_summary"]
    for arm in P0_ARM_NAMES:
        a = arms[arm]
        t1_b = a["T1"]["bilateral_pair_mujoco_success"]["mean"]
        t2_16 = a["T2"]["by_delay_marginal_success"]["L16"]["mean"]
        t2_96 = a["T2"]["by_delay_marginal_success"]["L96"]["mean"]
        t3_s4 = a["T3"]["by_phase_eval_success"]["S4"]["mean"]
        t3_rv = a["T3"]["revisit_mean_success"]["mean"]
        t3_dr = a["T3"]["old_task_drop_raw"]["mean"]
        m_bytes = a["T3"]["stream_mean_resident_bytes"]["mean"]
        s_flops = a["T3"]["mean_step_flops"]["mean"]
        print(
            f"{arm:28s} | {t1_b:8.3f} | {t2_16:7.3f} | {t2_96:7.3f} | "
            f"{t3_s4:7.3f} | {t3_rv:7.3f} | {t3_dr:+8.3f} | {m_bytes:10.1f} | {s_flops:9.1f}"
        )
    print("=" * 108, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument(
        "--split",
        choices=("dev", "confirmation"),
        required=True,
        help="Disjoint seed pool to evaluate ('dev' = 6 seeds, 'confirmation' = 16 locked seeds).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional explicit subset of seeds within the selected split (for single-seed dev checks ONLY).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="CPU worker process count (capped at 24 per resource partitioning rule).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit output JSON path (defaults to analysis/results/mqr_jepa_v4/route_a/p0_<split>.json).",
    )
    args = parser.parse_args()

    if args.workers < 1 or args.workers > 24:
        parser.error("--workers must be between 1 and 24")

    allowed_pool: Sequence[int] = DEV_SEEDS if args.split == "dev" else CONFIRM_SEEDS
    if args.seeds is not None:
        if args.split == "confirmation" and tuple(args.seeds) != CONFIRM_SEEDS:
            parser.error("Confirmation split MUST run all 16 locked CONFIRM_SEEDS in one shot!")
        bad = [s for s in args.seeds if s not in allowed_pool]
        if bad:
            parser.error(f"Seeds {bad} do not belong to {args.split} pool {allowed_pool}")
        if len(args.seeds) != len(set(args.seeds)):
            parser.error("Repeated seeds are not independent observations")
        seeds = tuple(int(s) for s in args.seeds)
    else:
        seeds = tuple(int(s) for s in allowed_pool)

    out_path = args.out or (
        DEFAULT_OUT_DIR / ("p0_revisit_dev.json" if args.split == "dev" else "p0_confirmation.json")
    )
    if out_path.exists():
        raise FileExistsError(f"Choose an unused output path: {out_path}")

    hashes_before = _code_hashes()
    device = validate_compute_device(args.device, args.workers)
    cfg = P0ProtocolConfig(train_device=device)
    started = time.perf_counter()
    n_workers = 1 if device != "cpu" else min(int(args.workers), len(seeds), 24)
    print(
        f"[Route A P0] Starting split={args.split} across {len(seeds)} seeds on {device} with {n_workers} workers "
        f"(PyTorch={torch.__version__}, MuJoCo={mujoco.__version__})...",
        flush=True,
    )

    if n_workers == 1:
        records: List[Dict[str, Any]] = [_worker_entry(s, cfg) for s in seeds]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            futures = [pool.submit(_worker_entry, s, cfg) for s in seeds]
            records = [fut.result() for fut in futures]

    if hashes_before != _code_hashes():
        raise RuntimeError("Source files changed mid-evaluation; rejecting output!")

    records.sort(key=lambda r: int(r["seed"]))
    report = aggregate_p0_results(records, cfg, split_name=args.split)
    report["environment"] = {
        "python": sys.executable,
        "torch_version": str(torch.__version__),
        "mujoco_version": str(mujoco.__version__),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "workers": n_workers,
        "wall_clock_seconds": float(time.perf_counter() - started),
        "code_sha256": hashes_before,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, default=_json_default, indent=2, allow_nan=False) + "\n"
    tmp_path = out_path.with_suffix(f".{os.getpid()}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    tmp_path.replace(out_path)

    _print_summary_table(report)
    print(f"[Route A P0] Saved strict RFC-8259 JSON to {out_path} ({len(serialized)} bytes)", flush=True)


if __name__ == "__main__":
    main()
