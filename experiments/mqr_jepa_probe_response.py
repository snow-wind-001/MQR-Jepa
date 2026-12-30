"""Matched development experiment: frozen neural Direct with a ten-transition probe.

Each adaptation uses only its own completed physical trial. Recenter transitions
10..12 do not enter the response estimate or quiet-tail controller. The
archival Direct arm also replays the fixture to match P1's original protocol.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_route_a_p1 as p1
from experiments.mqr_jepa_source_ablation import model_hash
from mqr.jepa.probe_adapt import ProbeSignals, ResponseConfig, ResponseEstimate, SourceResponse, measure_probe
from mqr.jepa.route_a_p1_bidirectional import collate_episode_records

PROBE_LENGTH = 10
METHODS = {
    "direct": None,
    "quiet_direct": None,
    "jepa_ring": ResponseConfig(),
    "jepa_public_goal": ResponseConfig(),
    "jepa_linear_inverse": ResponseConfig(exponent=1.),
    "jepa_cosine": ResponseConfig(memory="cosine"),
    "jepa_shuffle": ResponseConfig(signal="shuffle"),
    "jepa_sum": ResponseConfig(memory="sum"),
    "jepa_reverse": ResponseConfig(memory="reverse"),
    "jepa_ema": ResponseConfig(memory="ema"),
    "jepa_positive": ResponseConfig(memory="positive"),
    "jepa_no_m": ResponseConfig(signal="no_m"),
    "latent_ring": ResponseConfig(signal="latent"),
    "velocity_ring": ResponseConfig(signal="velocity"),
    "velocity_sum": ResponseConfig(signal="velocity", memory="sum"),
    "velocity_positive": ResponseConfig(signal="velocity", memory="positive"),
    "frame4": ResponseConfig(signal="frame4", memory="sum"),
}
RESULTS = ROOT / "analysis/results/mqr_jepa_v4/route_a"


def hashes() -> dict:
    result = p1._code_hashes()
    for name in ("mqr/jepa/probe_adapt.py", "experiments/mqr_jepa_probe_response.py",
                 "experiments/mqr_jepa_source_ablation.py"):
        result[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return result


def protocol(setting: str) -> dict:
    if setting == "current":
        return p1.PROBE_DYNAMICS_REGIMES
    if setting == "legacy":
        return json.loads((RESULTS / "p1_dev.json").read_text())["protocol"]["regimes"]
    if setting == "contact":
        # Match motor, damping, geometry and randomization draw across each triple.
        nominal = p1.PROBE_DYNAMICS_REGIMES["nominal"]
        changes = {
            "low_drag": dict(cube_mass=.35, floor_friction=.13),
            "high_load": dict(cube_mass=1.30, floor_friction=.78, stiction_pos_x=1.,
                              stiction_neg_x=1., viscous_drag=1.5),
            "lateral_drag": dict(aniso_drag_major=4., aniso_drag_minor=.25,
                                 aniso_drag_angle=-np.pi/4, yaw_spin_drag=.12),
        }
        return {"nominal": nominal, **{name: dict(nominal, **v) for name, v in changes.items()}}
    raise ValueError(setting)


def test_panel(env: p1.PushCubeV4Env, seed: int, setting: str) -> tuple[list, list]:
    """Use P1's exact geometry/jitter seeds or independent, matched-motor stress cases."""
    eps, labels = [], []
    for i, (reg, params) in enumerate(protocol(setting).items()):
        nominal = reg == "nominal"
        for j in range(12 if nominal else 8):
            offset = 41000 if nominal else (91000 if setting == "contact" else 31000 + 8 * (i - 1))
            s = seed * 100_000 + offset + j
            eps.append(p1._build_probe_dynamics_episode(
                env, regime_name=reg if reg in p1.ALL_REGIMES else "nominal", geom_seed=s,
                phys_jitter_seed=s + 4000, shift_split="nominal" if nominal else "heldout_unseen",
                custom_phys_override=params,
            ))
            labels.append(reg)
    if setting == "contact":
        for j in range(8):
            triple = eps[12+j::8]
            if len({(ep.obs_seq[0].tobytes(), ep.obs_seq[-1].tobytes(), ep.goal_obs.tobytes(),
                     ep.env_params["pusher_gear"], ep.env_params["pusher_damping"],
                     ep.env_params["gear_ratio_y"]) for ep in triple}) != 1:
                raise ValueError("The matched contact panel changed geometry or actuators")
    return eps, labels


def trial(model: p1.BidirectionalMQRJEPAWorldModel, episodes: list,
          source_goal_offset: torch.Tensor | None = None) -> ProbeSignals:
    """No metadata, demonstration or recentering signal is passed into the estimator."""
    obs = torch.tensor(np.stack([ep.obs_seq[:PROBE_LENGTH + 1] for ep in episodes]))
    act = torch.tensor(np.stack([ep.hist_actions[:PROBE_LENGTH] for ep in episodes]))
    if source_goal_offset is not None:
        if source_goal_offset.shape != (2,):
            raise ValueError("Expected a single source goal displacement shared by all trials")
        obs[:, :, 10:12] = source_goal_offset + obs[:, :1, 4:6] - obs[:, :, 4:6]
    return measure_probe(model, obs, act)


def reference_trials(episodes: list) -> list:
    # Select the standardized physical tap from nominal recordings by *public applied actions*.
    return [ep for ep in episodes if np.array_equal(ep.hist_actions[:PROBE_LENGTH],
                                                    episodes[0].hist_actions[:PROBE_LENGTH])]


@torch.no_grad()
def rollout(
    model: p1.BidirectionalMQRJEPAWorldModel, envs: list, episodes: list, estimate: ResponseEstimate,
    *, replay_fixture: bool = False,
) -> tuple[list, np.ndarray]:
    """Evaluate CPU batched policy with independent environments, never use simulated expert rollouts."""
    b = len(episodes)
    if len(envs) != b or estimate.gain.shape != (b, 2) or model.training:
        raise ValueError("Require independent environment slots and a frozen neural policy")
    start = 0 if replay_fixture else p1.HOLD_START
    observations = np.stack([ep.obs_seq[start:] for ep in episodes])
    past = np.stack([ep.hist_actions[start:] for ep in episodes])
    for env, ep in zip(envs, episodes):
        first = env.reset(goal_xy=ep.goal_xy, obs_goal_xy=ep.goal_xy, qpos=ep.init_qpos,
                          qvel=ep.init_qvel, env_params=ep.env_params)
        p1._stationary_reading(first, ep.obs_seq[-1])
    current = observations[:, -1].copy()
    state = model.reset_online_state(b)
    prev = torch.zeros(b, 2)
    for i in range(past.shape[1]):
        _, _, state, _ = model.step_online_rings(observations[:, i], prev, state)
        prev = torch.tensor(past[:, i])
    goal = model.encode(torch.tensor(np.stack([ep.goal_obs for ep in episodes])))[1]
    done, success, collided = (np.zeros(b, dtype=bool) for _ in range(3))
    nav_obs = [[x.copy()] for x in current]
    nav_act = [[] for _ in episodes]
    durations = []
    for _ in range(p1.MAX_NAV_STEPS):
        begin = time.perf_counter()
        _, z, state, _ = model.step_online_rings(current, prev, state)
        proposal = model.propose_action(z, state.m_t, goal, prev, ring_readouts=state.ring_readouts)
        prev = estimate.apply(proposal)
        commands = prev.numpy()
        durations.append((time.perf_counter() - begin) * 1000.)
        for i in np.flatnonzero(~done):
            current[i], info = envs[i].step_physics(commands[i])
            nav_obs[i].append(current[i].copy())
            nav_act[i].append(commands[i].copy())
            collided[i] = info["hit_wall"]
            success[i] = bool(not collided[i] and info["reached"] and info["cube_speed"] < .40)
            done[i] = success[i] or collided[i]
        if done.all():
            break
    records = [p1.OnlineEpisodeRecord(
        obs_seq=np.concatenate([observations[i, :-1], nav_obs[i]]),
        act_seq=np.concatenate([past[i], nav_act[i]]),
        goal_obs=ep.goal_obs.copy(), control_start=past.shape[1],
        success=float(success[i]), collided=float(collided[i]), delivered=float(success[i]),
        reset_boundary_step=11 if replay_fixture else None,
    ) for i, ep in enumerate(episodes)]
    return records, np.asarray(durations)


@torch.no_grad()
def prediction_panel(model: p1.BidirectionalMQRJEPAWorldModel, records: list) -> dict:
    """Freeze all origins and transitions to the quiet-Direct trajectories, including collisions."""
    batch = collate_episode_records(records)
    seq = model.forward_sequence(batch["obs_seq"], batch["act_seq"])
    table = {}
    for h in (1, 3, 5):
        i, t = batch["control_mask"].bool().unfold(1, h, 1).all(-1).nonzero(as_tuple=True)
        action = batch["act_seq"].unfold(1, h, 1)[i, t].transpose(-1, -2)
        table[h] = (i, seq["z_seq"][i, t], seq["m_seq"][i, t], action, seq["z_seq"][i, t + h])
    return table


@torch.no_grad()
def matched_predictions(model: p1.BidirectionalMQRJEPAWorldModel, panel: dict,
                        estimate: ResponseEstimate) -> dict:
    """Evaluate the forward response estimate, independently of the inverse gain for control."""
    metrics = {}
    n = len(estimate.ratio)
    for h, (i, z, m, action, target) in panel.items():
        a_eff = (action * estimate.ratio[i, None]).clamp(-1, 1)
        z_hat = model.predict_open_loop(z, m, a_eff)[:, -1]
        count = i.bincount(minlength=n)
        def per_episode(y):
            return (i.bincount((y - target).square().mean(-1), minlength=n) / count.clamp_min(1)).tolist()
        metrics[str(h)] = {"windows": count.tolist(), "mse": per_episode(z_hat), "persistence": per_episode(z)}
    return metrics


def evaluate(
    model: p1.BidirectionalMQRJEPAWorldModel, episodes: list, references: list, settings: dict = METHODS
) -> dict:
    n = len(episodes)
    envs = [p1.PushCubeV4Env(p1.make_p1_env_config()) for _ in episodes]
    offset = torch.tensor(np.stack([ep.obs_seq[0, 10:12] for ep in references])).mean(0)
    source = trial(model, references, offset)
    public_source = trial(model, references)
    public_probe = trial(model, episodes)
    start = time.perf_counter()
    probe = trial(model, episodes, offset)
    shared_ms = (time.perf_counter() - start) * 1e3
    gains = torch.ones(n, 2)
    baseline = ResponseEstimate(gains, gains, torch.zeros(n, 2, dtype=torch.bool))
    quiet, quiet_times = rollout(model, envs, episodes, baseline)
    fixed = prediction_panel(model, quiet)
    arms = {}
    for name, config in settings.items():
        estimate = baseline
        extra_ms, source_info = 0., None
        if config is not None:
            public = name == "jepa_public_goal"
            ref = SourceResponse.fit(public_source if public else source, config)
            start = time.perf_counter()
            estimate = ref.estimate(public_probe if public else probe)
            extra_ms = (time.perf_counter() - start) * 1e3
            source_info = {"response": ref.center.tolist(), "spread": ref.spread.tolist(),
                           "stored_scalars": sum(x.numel() for x in vars(ref).values() if torch.is_tensor(x))}
        if name == "quiet_direct":
            records, durations = quiet, quiet_times
        else:
            records, durations = rollout(model, envs, episodes, estimate, replay_fixture=name == "direct")
        arms[name] = {
            "outcomes": [[int(r.success), int(r.collided)] for r in records],
            "steps": [len(r.act_seq)-r.control_start for r in records],
            "first_actions": [r.act_seq[r.control_start].tolist() for r in records],
            "ratios": estimate.ratio.tolist(), "gains": estimate.gain.tolist(),
            "enabled": estimate.enabled.tolist(),
            "batch_policy_ms_median": float(np.median(durations)), "batch_response_ms": extra_ms,
            "source_reference": source_info, "config": asdict(config) if config else None,
            "predictions": matched_predictions(model, fixed, estimate) if name != "direct" else None,
        }
    return {"shared_probe_batch_ms": shared_ms, "source_goal_offset": offset.tolist(), "arms": arms}


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    src_eps, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    refs = reference_trials(src_eps)
    if len(refs) != 32:
        raise ValueError(f"Unexpected reference trial count {len(refs)}")
    files = hashes()
    model, info = p1.source_model(records, p1.RouteAP1Config(), branches, seed=seed, steps=160,
                                  device=device, cache=args.source_cache)
    key = model_hash(model)
    for setting in args.settings:
        path = args.out / f"response-{seed}-{setting}.json"
        if path.exists():
            raise FileExistsError(path)
        eps, labels = test_panel(env, seed, setting)
        integrity = p1.audit_v4_dataset_integrity(src_eps, eps, require_unique_paths=True)
        if any(not np.array_equal(ep.hist_actions, refs[0].hist_actions) for ep in eps):
            raise ValueError("Probe schedule changed across environments")
        start = time.perf_counter()
        result = evaluate(model, eps, refs)
        result.update({
            "split": "dev", "seed": seed, "setting": setting, "protocol": protocol(setting),
            "revision": "source-goal-matched-contact-v2",
            "labels_evaluation_only": labels, "start_keys": [str(p1.record_key_v4(ep)) for ep in eps],
            "public_initial_sha256": [sha256(ep.obs_seq[-1].tobytes() + ep.goal_obs.tobytes()).hexdigest()
                                      for ep in eps],
            "n_probe_transitions": PROBE_LENGTH, "n_reference": len(refs), "n_support_episodes": 0,
            "n_target_demonstrations": 0, "source_key": info["source_key"], "trained_model_sha256": key,
            "file_sha256": files, "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "torch": str(torch.__version__),
            "mujoco": p1.mujoco.__version__, "integrity": integrity, "elapsed": time.perf_counter()-start,
        })
        if hashes() != files or key != model_hash(model):
            raise RuntimeError("Experiment code or weights changed during evaluation")
        p1.save_strict_json(path, result)
        print(seed, setting, " ".join(f"{k}={sum(o[0] for o in a['outcomes'][12:])}/24"
                                     for k, a in result["arms"].items()), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=p1.DEV_SEEDS, default=p1.DEV_SEEDS)
    parser.add_argument("--settings", nargs="+", choices=("current", "legacy", "contact"),
                        default=("current", "legacy", "contact"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = p1.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        run(seed, args, device)


if __name__ == "__main__":
    main()
