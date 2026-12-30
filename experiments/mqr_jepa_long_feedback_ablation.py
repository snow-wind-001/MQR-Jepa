"""Intervene on h=3,5 action feedback only, retaining delayed learning and all Jacobians.

All P1 source weights, histories, trust limits and the three stacked slope
matrices are identical to the multi-step controller. The sole intervention is
to replace the last two residual vectors by zeros in its local inverse solve.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_deferred_feedback as experiment
from experiments.mqr_jepa_deferred_feedback import ARMS, CONFIGS, model_hash, p1, probe, projector, rm
from mqr.jepa import deferred_feedback as control
from mqr.jepa.online_transport import compensate

METHODS = ("ring", "state", "both")


def hashes() -> dict:
    return {**experiment.hashes(), "experiments/mqr_jepa_long_feedback_ablation.py":
            sha256(Path(__file__).read_bytes()).hexdigest()}


def one_residual(slope: torch.Tensor, drift: torch.Tensor, cfg) -> torch.Tensor:
    """Mask only the right-hand side of a [1,3,5] stacked inverse solve."""
    if slope.shape[:2] != drift.shape or drift.size(1) % 3:
        raise ValueError("Expected three equal blocks of latent residuals")
    masked = drift.clone()
    masked[:, drift.size(1)//3:] = 0.
    return compensate(slope, masked, cfg)


def first_divergence(left: list, right: list) -> int:
    """Require exact agreement until a long residual could have influenced control."""
    for t, (full, short) in enumerate(zip(left, right)):
        if full[:2] != short[:2]:
            if t < 6 or max(full[6:8]) <= 0. or not full[4] or full[2:8] != short[2:8]:
                raise ValueError("Actuator changed before a verified long residual")
            return t
        if full != short:
            raise ValueError("Nonmatching pre-intervention observation or weights")
    if len(left) != len(right):
        raise ValueError("Changed horizon with unchanged actions")
    return -1


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    files = hashes()
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    source, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    refs = probe.reference_trials(source)
    offset = torch.tensor(np.stack([e.obs_seq[0, 10:12] for e in refs])).mean(0)
    panels = {s: probe.test_panel(env, seed, s) for s in rm.SETTINGS}
    for arm in args.arms:
        path = args.root / "long_feedback" / f"long-{seed}-{arm}.json"
        if path.exists():
            raise FileExistsError(path)
        parent = args.root / "deferred" / f"deferred-{seed}-{arm}.json"
        raw = parent.read_bytes()
        record = json.loads(raw)
        model, _ = projector.fit(arm, records, branches, seed, device, args.source_cache)
        key = model_hash(model)
        if (record["file_sha256"] != experiment.hashes() or record["trained_model_sha256"] != key
                or record["split"] != "dev"):
            raise ValueError("Unmatched parent")
        filt = rm.fit_filters(model, refs, offset)["jepa_ring"]
        result = {}
        for s, (eps, _) in panels.items():
            ref = record["panels"][s]
            gain = filt.estimate(*rm.public_tap(eps, offset)).gain
            if gain.tolist() != ref["gains"]:
                raise ValueError("Changed pre-control observations")
            envs = [p1.PushCubeV4Env(p1.make_p1_env_config()) for _ in eps]
            table = {}
            for k in METHODS:
                if CONFIGS[k].horizons != (1, 3, 5) or control.compensate is not compensate:
                    raise ValueError("Unexpected solver before intervention")
                with patch.object(control, "compensate", one_residual):
                    masked = experiment.evaluate(model, envs, eps, gain, CONFIGS[k])
                full = ref["arms"][k]
                masked["first_difference"] = [first_divergence(a, b)
                                               for a, b in zip(full["trace"], masked["trace"])]
                table[k] = masked
            result[s] = table
            print(seed, arm, s, {k: (experiment.wins(ref["arms"][k]), experiment.wins(v))
                                 for k, v in table.items()}, flush=True)
        if (model_hash(model) != key or hashes() != files or parent.read_bytes() != raw
                or control.compensate is not compensate):
            raise ValueError("Changed policy, solver or reference")
        p1.save_strict_json(path, {
            "seed": seed, "arm": arm, "split": "dev", "file_sha256": files,
            "parent_sha256": sha256(raw).hexdigest(), "trained_model_sha256": key,
            "masked_residuals": [3, 5], "jacobians": [1, 3, 5], "panels": result,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--seeds", type=int, choices=p1.DEV_SEEDS, nargs="+", default=p1.DEV_SEEDS)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = p1.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        run(seed, args, device)


if __name__ == "__main__":
    main()
