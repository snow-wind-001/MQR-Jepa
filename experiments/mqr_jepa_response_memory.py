"""Online correction from a source JEPA tangent basis, on P1 development episodes.

The learned controller sees all original control inputs. The probe filter uses
nominal source directions and measured sensor differences from the actual
ten-transition tap. The order-reversal control reverses *weights*, never physics.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_probe_response as probe
from experiments import mqr_jepa_route_a_p1 as p1
from experiments.mqr_jepa_control_features import fit_source
from experiments.mqr_jepa_source_ablation import model_hash
from mqr.jepa.probe_adapt import ResponseEstimate
from mqr.jepa.response_memory import ResponseBasis, TangentResponse

SETTINGS = ("current", "legacy", "contact")
ARMS = ("raw_sadl", "scaled_sadl")
METHODS = {
    "jepa_ring": ("jepa", False, "ring"),
    "jepa_sum": ("jepa", False, "sum"),
    "jepa_cosine": ("jepa", False, "cosine"),
    "jepa_reverse": ("jepa", False, "reverse"),
    "jepa_first": ("jepa", False, "first"),
    "jepa_ema": ("jepa", False, "ema"),
    "jepa_signed": ("jepa", True, "ring"),
    "jepa_no_m": ("no_m", False, "ring"),
    "swap": ("swap", False, "ring"),
    "empirical_ring": ("empirical", False, "ring"),
    "empirical_sum": ("empirical", False, "sum"),
    "velocity_ring": ("velocity", False, "ring"),
    "velocity_sum": ("velocity", False, "sum"),
}


def hashes() -> dict:
    result = probe.hashes()
    for name in ("mqr/jepa/response_memory.py", "mqr/jepa/control_features.py",
                 "experiments/mqr_jepa_control_features.py", "experiments/mqr_jepa_response_memory.py"):
        result[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return result


def public_tap(episodes: list, offset: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain only observed transitions. In particular drop the fixture resets."""
    h = probe.PROBE_LENGTH
    x = torch.tensor(np.stack([e.obs_seq[:h+1] for e in episodes]))
    a = torch.tensor(np.stack([e.hist_actions[:h] for e in episodes]))
    x[..., 10:12] = offset + x[:, :1, 4:6] - x[..., 4:6]
    return x, a


def fit_filters(model, references: list, offset: torch.Tensor) -> dict[str, TangentResponse]:
    obs, act = public_tap(references, offset)
    bases = {}
    filters = {}
    for name, (direction, signed, memory) in METHODS.items():
        key = (direction, signed)
        if key not in bases:
            bases[key] = ResponseBasis.fit(model, obs, act, direction=direction, signed=signed)
        filters[name] = bases[key].compile(memory)
    return filters


def evaluate(model, episodes: list, filters: dict[str, TangentResponse], offset: torch.Tensor) -> dict:
    n = len(episodes)
    envs = [p1.PushCubeV4Env(p1.make_p1_env_config()) for _ in episodes]
    obs, action = public_tap(episodes, offset)
    ones = torch.ones(n, 2)
    quiet = ResponseEstimate(ones, ones, torch.zeros_like(ones, dtype=torch.bool))
    result = {}
    fixed = None
    for name, estimator in {"quiet_direct": None, **filters}.items():
        params = {}
        response = quiet
        if estimator is not None:
            params = {"center": estimator.center.tolist(), "spread": estimator.spread.tolist(),
                      "bytes": estimator.nbytes(), "weights_sha256": sha256(estimator.weights.numpy()).hexdigest()}
            response = estimator.estimate(obs, action)
        records, _ = probe.rollout(model, envs, episodes, response)
        if fixed is None:
            fixed = probe.prediction_panel(model, records)
        result[name] = {
            "source": params, "outcomes": [[int(r.success), int(r.collided)] for r in records],
            "steps": [len(r.act_seq)-r.control_start for r in records],
            "first_actions": [r.act_seq[r.control_start].tolist() for r in records],
            "gains": response.gain.tolist(), "ratios": response.ratio.tolist(),
            "enabled": response.enabled.tolist(), "predictions": probe.matched_predictions(model, fixed, response),
        }
    return result


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    files = hashes()
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    source, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    refs = probe.reference_trials(source)
    if len(refs) != 32:
        raise ValueError("Expected the same 32 source taps")
    offset = torch.tensor(np.stack([ep.obs_seq[0, 10:12] for ep in refs])).mean(0)
    panels = {setting: probe.test_panel(env, seed, setting) for setting in SETTINGS}
    for arm in args.arms:
        path = args.out / f"response-memory-{seed}-{arm}.json"
        if path.exists():
            raise FileExistsError(path)
        model, info = fit_source(arm, records, branches, seed, 160, device, args.source_cache)
        key = model_hash(model)
        filters = fit_filters(model, refs, offset)
        result = {}
        for setting, (eps, labels) in panels.items():
            arms = evaluate(model, eps, filters, offset)
            result[setting] = {
                "protocol": probe.protocol(setting), "labels_evaluation_only": labels,
                "integrity": p1.audit_v4_dataset_integrity(source, eps, require_unique_paths=True),
                "start_keys": [str(p1.record_key_v4(ep)) for ep in eps], "arms": arms,
            }
            print(seed, arm, setting, {k: sum(y[0] for y in v["outcomes"][12:]) for k, v in arms.items()},
                  flush=True)
        if model_hash(model) != key or hashes() != files:
            raise RuntimeError("Source policy or evaluator changed")
        p1.save_strict_json(path, {
            "seed": seed, "arm": arm, "split": "dev", "file_sha256": files,
            "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "torch": str(torch.__version__),
            "mujoco": p1.mujoco.__version__, "trained_model_sha256": key, "source_key": info["source_key"],
            "source_goal_offset": offset.tolist(), "taps": len(refs), "n_target_demonstrations": 0,
            "n_target_support_episodes": 0, "n_probe_transitions": probe.PROBE_LENGTH,
            "filter_design": METHODS, "panels": result,
        })


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", choices=p1.DEV_SEEDS, default=p1.DEV_SEEDS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--source-cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = p1.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        run(seed, args, device)


if __name__ == "__main__":
    main()
