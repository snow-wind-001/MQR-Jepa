"""Term-wise regularizer and predetermined-action diagnostics for the P1 development seeds.

The extra random rollouts are for evaluating frozen representations only. They never
enter the policy, training loss or online adaptation. The action schedule is sampled
in full before simulation, including for the first-action-only negative control.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import mqr_jepa_route_a_p1 as p1
from experiments.mqr_jepa_control_features import heldout_source
from mqr.jepa.control_features import control_probes, ridge_scores
from mqr.jepa.route_a_p1_bidirectional import collate_episode_records

ABLATIONS = {
    "full": {}, "no_supply": {"lambda_s": 0.}, "no_demand_weight": {"lambda_d": 0.},
    "no_balance": {"w_feature_balance": 0.}, "none": {"w_sadl": 0.},
}


def independent_plans(seed: int, n: int, steps: int) -> np.ndarray:
    """Return [N,T,2] open-loop excitation, independent of goals, states, and actions by experts."""
    if n < 1 or steps < 5:
        raise ValueError("At least one five-step plan is required")
    rng = np.random.default_rng(seed)
    plan = rng.uniform(-.85, .85, (n, steps, 2)).astype(np.float32)
    plan[:, :, 0] = .22 + .8 * plan[:, :, 0]
    plan[:, :, 1] *= .48
    return plan


def excitation_panel(seed: int, env: p1.PushCubeV4Env, n: int = 96) -> list:
    plans = independent_plans(seed * 100_000 + 89_000, n, 16)
    records = []
    for i, actions in enumerate(plans):
        ep = p1._build_probe_dynamics_episode(
            env, regime_name="nominal", geom_seed=seed * 100_000 + 85_000 + i,
            phys_jitter_seed=seed * 100_000 + 87_000 + i, shift_split="nominal",
        )
        first = env.reset(goal_xy=ep.goal_xy, obs_goal_xy=ep.goal_xy, qpos=ep.init_qpos,
                          qvel=ep.init_qvel, env_params=ep.env_params)
        observations = [p1._stationary_reading(first, ep.obs_seq[-1])]
        for a in actions:
            obs, info = env.step_physics(a)
            observations.append(obs)
            if info["hit_wall"]:
                break
        records.append(p1.OnlineEpisodeRecord(
            obs_seq=np.concatenate([ep.obs_seq[:-1], observations]),
            act_seq=np.concatenate([ep.hist_actions, actions[:len(observations)-1]]),
            goal_obs=ep.goal_obs, reset_boundary_step=11, control_start=p1.STAGE_STEPS,
        ))
    return records


@torch.no_grad()
def open_loop_diagnostics(model: p1.BidirectionalMQRJEPAWorldModel,
                          records: list, n_train: int = 64) -> dict:
    """Compare motion readout with actions, Z, and shared memory on unseen complete episodes."""
    if not 1 <= n_train < len(records) or model.training:
        raise ValueError("Require a frozen model with a disjoint train/evaluation partition")
    batch = collate_episode_records(records, device=model.device)
    o, a = batch["obs_seq"], batch["act_seq"]
    control = batch["control_mask"].bool()
    roll = model.forward_sequence(o, a)
    z, m = roll["z_seq"], roll["m_seq"]
    train = torch.arange(len(records), device=o.device) < n_train
    output = {}
    for h in (1, 3, 5):
        keep = control.unfold(1, h, 1).all(-1)
        tr, te = keep & train[:, None], keep & ~train[:, None]
        y = o[:, h:, :8] - o[:, :-h, :8]
        plan = a.unfold(1, h, 1).transpose(2, 3).flatten(2)
        zh, mh = z[:, :-h], m[:, :-h]
        probes = {
            "actions": plan, "z_first": torch.cat((zh, plan[..., :2]), -1),
            "z_plan": torch.cat((zh, plan), -1), "zm_plan": torch.cat((zh, mh, plan), -1),
            "sensors_plan": torch.cat((o[:, :-h, :8], plan), -1),
        }
        output[str(h)] = {k: ridge_scores((x[tr], y[tr]), (x[te], y[te])) for k, x in probes.items()}
        # Identical starting latents, targets and open-loop actions for all interventions.
        action = plan[te].reshape(-1, h, a.size(-1))
        target = z[:, h:][te]
        persist = (target - zh[te]).square().mean().clamp_min(1e-12)
        values = {}
        for k, state, act in (("full", mh[te], action), ("zero_m", 0 * mh[te], action),
                              ("shuffled_m", mh[te].roll(37, 0), action),
                              ("zero_action", mh[te], 0 * action)):
            pred = model.predict_open_loop(zh[te], state, act)[:, -1]
            values[k] = float((pred - target).square().mean() / persist)
        output[str(h)]["normalized_error"] = values
    return output


def model_hash(model: torch.nn.Module) -> str:
    digest = sha256()
    for k, v in sorted(model.state_dict().items()):
        digest.update(k.encode())
        digest.update(v.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    source, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    test, reference = heldout_source(seed, env, 24)
    integrity = p1.audit_v4_dataset_integrity(source, test, require_unique_paths=True)
    panel = excitation_panel(seed, env)
    keys = [sha256(r.obs_seq[r.control_start].tobytes() + r.goal_obs.tobytes()).hexdigest()
            for r in records + reference + panel]
    if len(set(keys[:-len(panel)]) & set(keys[-len(panel):])) or len(set(keys[-len(panel):])) != len(panel):
        raise ValueError("Probe start overlap")
    fit = [r for r in records if r.metadata.get("kind", "").startswith("nominal_")
           and "twopad" not in r.metadata["kind"]]
    fingerprint = sha256(b"".join(r.obs_seq.tobytes() + r.act_seq.tobytes() for r in panel)).hexdigest()
    hashes = p1._code_hashes()
    for name in ("experiments/mqr_jepa_control_features.py", "mqr/jepa/control_features.py",
                 "experiments/mqr_jepa_source_ablation.py"):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    for arm in args.arms:
        path = args.out / f"source-{seed}-{arm}.json"
        if path.exists():
            raise FileExistsError(path)
        config = replace(p1.RouteAP1Config(), **ABLATIONS[arm])
        model, info = p1.source_model(records, config, branches, seed=seed, steps=160, device=device,
                                      cache=args.source_cache)
        key = model_hash(model)
        probes = control_probes(model, fit, reference)
        pred = p1.evaluate_prediction_and_value_on_records(model, reference)
        independent = open_loop_diagnostics(model, panel)
        batch = collate_episode_records(reference)
        with torch.no_grad():
            h, z = model.encode(batch["obs_seq"][:, :-1][batch["control_mask"].bool()])
            _, sadl = model.sadl(h, z)
        policies = {}
        for mode in ("direct", "mpc"):
            runs = [p1.rollout_closed_loop_episode(env, model, ep, use_direct_actor=(mode == "direct"))[1]
                    for ep in test]
            policies[mode] = {
                "success": float(np.mean([x["success"] for x in runs])),
                "collision": float(np.mean([x["collided"] for x in runs])),
                "outcomes": [[int(x["success"]), int(x["collided"])] for x in runs],
            }
        if model_hash(model) != key or any(sha256((ROOT / k).read_bytes()).hexdigest() != v
                                           for k, v in hashes.items()):
            raise RuntimeError("Model or source files changed during evaluation")
        p1.save_strict_json(path, {
            "arm": arm, "seed": seed, "split": "dev", "file_sha256": hashes, "config": asdict(config),
            "source": info, "trained_model_sha256": key, "mujoco": p1.mujoco.__version__,
            "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "torch": str(torch.__version__),
            "integrity": integrity, "n_eval": len(test), "test_starts_sha256": sha256(
                b"".join(ep.nav_obs[0].tobytes() + ep.goal_obs.tobytes() for ep in test)).hexdigest(),
            "probes": probes, "metrics": pred, "policies": policies, "heldout_sadl": sadl,
            "open_loop": independent, "open_loop_sha256": fingerprint, "open_loop_split": [64, 32],
        })
        print(seed, arm, key[:10], "rank %.3f Direct %.3f MPC %.3f open_err=%.3f no_M=%.3f" % (
            pred["eff_rank_Z"], policies["direct"]["success"], policies["mpc"]["success"],
            independent["5"]["normalized_error"]["full"], independent["5"]["normalized_error"]["zero_m"]),
            flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=p1.DEV_SEEDS, default=p1.DEV_SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ABLATIONS, default=tuple(ABLATIONS))
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = p1.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        run(seed, args, device)


if __name__ == "__main__":
    main()
