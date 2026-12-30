"""Development-only 2x2 test of hidden normalization and input scaling.

The source and all pre-control excitations are identical to probe_response.
Only the training-time input conditioning and hidden LayerNorm vary. In
particular, no adaptation algorithm, nominal guard or command gain is tuned
separately to each projector.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
from experiments.mqr_jepa_control_features import heldout_source
from experiments.mqr_jepa_source_ablation import excitation_panel, model_hash, open_loop_diagnostics
from mqr.jepa.control_features import SourceScale, control_probes

ARMS = ("raw_hidden", "scaled_hidden", "raw_none", "scaled_none")
METHODS = {name: probe.METHODS[name] for name in (
    "quiet_direct", "jepa_ring", "jepa_sum", "jepa_no_m", "jepa_shuffle", "latent_ring", "velocity_sum", "frame4",
)}
SETTINGS = ("current", "legacy", "contact")


def hashes() -> dict:
    info = probe.hashes()
    for name in ("experiments/mqr_jepa_control_features.py", "mqr/jepa/control_features.py",
                 "experiments/mqr_jepa_projector_transfer.py"):
        info[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return info


def fit(arm: str, records: list, branches: dict, seed: int, device: str, cache: Path) -> tuple:
    """Fit a source policy and fold the affine normalizer into its input layer."""
    if arm not in ARMS:
        raise ValueError(arm)
    norm = "hidden_layer" if arm.endswith("hidden") else "none"
    config = p1.RouteAP1Config(projector_norm=norm)
    scale = SourceScale.fit(records) if arm.startswith("scaled") else None
    if scale is not None:
        records = [scale.transform_record(r) for r in records]
        branches = {k: v if k == "action" else scale.transform(v) for k, v in branches.items()}
    model, info = p1.source_model(records, config, branches, seed=seed, steps=160, device=device, cache=cache)
    if scale is not None:
        scale.fold_into(model.encoder[0])
    info.update(config=asdict(config), normalization=asdict(scale) if scale else None)
    return model, info


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    files = hashes()
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    source, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    refs = probe.reference_trials(source)
    test, targets = heldout_source(seed, env, 24)
    integrity = p1.audit_v4_dataset_integrity(source, test, require_unique_paths=True)
    random_trials = excitation_panel(seed, env)
    probe_train = [r for r in records if r.metadata.get("kind", "").startswith("nominal_")
                   and "twopad" not in r.metadata["kind"]]
    panels = {setting: probe.test_panel(env, seed, setting) for setting in SETTINGS}
    for arm in args.arms:
        path = args.out / f"projector-{seed}-{arm}.json"
        if path.exists():
            raise FileExistsError(path)
        model, info = fit(arm, records, branches, seed, device, args.source_cache)
        key = model_hash(model)
        probes = control_probes(model, probe_train, targets)
        metrics = p1.evaluate_prediction_and_value_on_records(model, targets)
        random_pred = open_loop_diagnostics(model, random_trials)
        outcomes = [p1.rollout_closed_loop_episode(env, model, ep, use_direct_actor=True)[1] for ep in test]
        direct = [[int(r["success"]), int(r["collided"])] for r in outcomes]
        print(seed, arm, "direct", sum(x[0] for x in direct), "rank", round(metrics["eff_rank_Z"], 3),
              "motion_r2", round(random_pred["5"]["z_plan"]["r2"], 3), flush=True)
        result = {}
        for setting, (eps, labels) in panels.items():
            if len(refs) != 32 or any(not np.array_equal(ep.hist_actions, refs[0].hist_actions) for ep in eps):
                raise ValueError("Unexpected probe protocol")
            panel = probe.evaluate(model, eps, refs, settings=METHODS)
            result[setting] = {
                "integrity": p1.audit_v4_dataset_integrity(source, eps, require_unique_paths=True),
                "start_keys": [str(p1.record_key_v4(ep)) for ep in eps],
                "labels_evaluation_only": labels, "protocol": probe.protocol(setting), **panel,
            }
            print(seed, arm, setting, {k: sum(y[0] for y in r["outcomes"][12:])
                                       for k, r in panel["arms"].items()}, flush=True)
        if key != model_hash(model) or files != hashes():
            raise RuntimeError("Files or frozen source changed")
        p1.save_strict_json(path, {
            "split": "dev", "seed": seed, "arm": arm, "source": info, "file_sha256": files,
            "trained_model_sha256": key, "parameters": sum(p.numel() for p in model.parameters()),
            "torch": str(torch.__version__), "mujoco": p1.mujoco.__version__,
            "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "integrity": integrity,
            "probes": probes, "metrics": metrics, "heldout_direct": direct, "random_plans": random_pred,
            "random_trials_sha256": sha256(b"".join(r.obs_seq.tobytes() + r.act_seq.tobytes()
                                                   for r in random_trials)).hexdigest(),
            "panels": result, "target_demonstrations": 0, "source_trials": len(refs),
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
