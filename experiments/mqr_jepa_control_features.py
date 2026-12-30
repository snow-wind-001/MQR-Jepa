"""Development-only paired source conditioning, representation and action diagnostics."""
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
from experiments import mqr_jepa_route_a_p1 as p1
from mqr.jepa.control_features import SourceScale, control_probes

ARMS = ("raw_sadl", "raw_unregularized", "scaled_sadl", "scaled_unregularized")


def heldout_source(seed: int, env: p1.PushCubeV4Env, n: int) -> tuple[list, list]:
    """Use a new source-only seed slice, outside the online and evaluation windows in P1."""
    episodes, records = [], []
    for i in range(n):
        ep = p1._build_probe_dynamics_episode(
            env, regime_name="nominal", geom_seed=seed * 100_000 + 81_000 + i,
            phys_jitter_seed=seed * 100_000 + 83_000 + i, shift_split="nominal",
        )
        episodes.append(ep)
        records.append(p1.OnlineEpisodeRecord(
            obs_seq=np.concatenate([ep.obs_seq[:-1], ep.nav_obs]),
            act_seq=np.concatenate([ep.hist_actions, ep.nav_actions]),
            goal_obs=ep.goal_obs, success=float(ep.meta["reference_clean"]),
            delivered=float(ep.meta["reference_clean"]), is_expert=True, reset_boundary_step=11,
        ))
    return episodes, records


def fit_source(
    arm: str, records: list, branches: dict, seed: int, steps: int, device: str, cache: Path,
) -> tuple[p1.BidirectionalMQRJEPAWorldModel, dict]:
    """Use the same initialization, optimizer, actions and examples in each arm."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    cfg = p1.RouteAP1Config(obs_dim=records[0].obs_seq.shape[1],
                            w_sadl=0. if arm.endswith("_unregularized") else 1.)
    scale = None
    if arm.startswith("scaled_"):
        scale = SourceScale.fit(records)
        records = [scale.transform_record(r) for r in records]
        branches = {k: v if k == "action" else scale.transform(v) for k, v in branches.items()}
    model, info = p1.source_model(records, cfg, branches, seed=seed, steps=steps, device=device, cache=cache)
    if scale is not None:
        scale.fold_into(model.encoder[0])
    info["config"] = asdict(cfg)
    info["normalization"] = asdict(scale) if scale is not None else None
    return model, info


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    source, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    test, reference = heldout_source(seed, env, args.episodes)
    integrity = p1.audit_v4_dataset_integrity(source, test, require_unique_paths=True)
    probe_train = [r for r in records if r.metadata.get("kind", "").startswith("nominal_")
                   and "twopad" not in r.metadata["kind"]]
    hashes = p1._code_hashes()
    for name in ("experiments/mqr_jepa_control_features.py", "mqr/jepa/control_features.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    for arm in args.arms:
        path = args.out / f"features-{seed}-{arm}.json"
        if path.exists():
            raise FileExistsError(path)
        model, info = fit_source(arm, records, branches, seed, args.steps, device, args.source_cache)
        probes = control_probes(model, probe_train, reference)
        metrics = p1.evaluate_prediction_and_value_on_records(model, reference)
        policies = {}
        for mode in ("direct", "mpc"):
            runs = [p1.rollout_closed_loop_episode(env, model, ep, use_direct_actor=(mode == "direct"))[1]
                    for ep in test]
            policies[mode] = {
                "success": float(np.mean([x["success"] for x in runs])),
                "collision": float(np.mean([x["collided"] for x in runs])),
                "outcomes": [[int(x["success"]), int(x["collided"])] for x in runs],
            }
        if any(sha256((ROOT / name).read_bytes()).hexdigest() != digest for name, digest in hashes.items()):
            raise RuntimeError("Source files changed while measuring features")
        p1.save_strict_json(path, {
            "seed": seed, "split": "dev", "arm": arm, "integrity": integrity,
            "source": info, "weights_frozen_for_probes": True, "file_sha256": hashes,
            "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "torch": str(torch.__version__),
            "mujoco": p1.mujoco.__version__, "test_starts_sha256": sha256(
                b"".join(ep.nav_obs[0].tobytes() + ep.goal_obs.tobytes() for ep in test)).hexdigest(),
            "n_eval": len(test), "expert_success": float(np.mean([r.success for r in reference])),
            "probes": probes, "metrics": metrics, "policies": policies,
        })
        print(seed, arm, "rank %.3f act_R2 %.3f motion5_R2 %.3f direct %.3f MPC %.3f" % (
            metrics["eff_rank_Z"], probes["expert_action_z"]["r2"], probes["motion_5_z"]["r2"],
            policies["direct"]["success"], policies["mpc"]["success"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=p1.DEV_SEEDS, default=p1.DEV_SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.episodes <= 1000 or args.steps <= 0:
        raise ValueError("Invalid development budget")
    torch.set_num_threads(1)
    device = p1.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        run(seed, args, device)


if __name__ == "__main__":
    main()
