"""Test online latent correction on the P1 development split, after a common real probe.

Every control arm uses a frozen Direct network. Per-episode QR fits update only
after each observed transition. Multi-step comparisons are on a second set
of identical pre-sampled open-loop commands, never the expert trajectory.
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
from experiments import mqr_jepa_response_memory as rm
from experiments import mqr_jepa_route_a_p1 as p1
from experiments.mqr_jepa_control_features import fit_source
from experiments.mqr_jepa_source_ablation import independent_plans, model_hash
from mqr.jepa.online_transport import FeedbackConfig, OnlineTransport, residual_features

CONFIGS = {
    "probe": FeedbackConfig(strength=0., sign_history=False),
    "aligned": FeedbackConfig(strength=0.),
    "online_ring": FeedbackConfig(),
    "online_state": FeedbackConfig(feature="state"),
    "online_action": FeedbackConfig(feature="action"),
    "online_bias": FeedbackConfig(feature="bias"),
    "unguarded": FeedbackConfig(guard=False),
}
HORIZONS = (1, 3, 5)


def hashes() -> dict:
    result = rm.hashes()
    for name in ("mqr/jepa/online_transport.py", "experiments/mqr_jepa_online_transport.py"):
        result[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return result


def reset(model, envs: list, eps: list):
    n = len(eps)
    obs = np.stack([e.obs_seq[-1] for e in eps])
    for env, e in zip(envs, eps):
        init = env.reset(goal_xy=e.goal_xy, obs_goal_xy=e.goal_xy, qpos=e.init_qpos,
                         qvel=e.init_qvel, env_params=e.env_params)
        p1._stationary_reading(init, e.obs_seq[-1])
    state, prev = model.reset_online_state(n), torch.zeros(n, 2)
    for i in range(p1.HOLD_START, p1.STAGE_STEPS):
        _, _, state, _ = model.step_online_rings(np.stack([e.obs_seq[i] for e in eps]), prev, state)
        prev = torch.tensor(np.stack([e.hist_actions[i] for e in eps]))
    goal = model.encode(torch.tensor(np.stack([e.goal_obs for e in eps])))[1]
    return state, prev, obs, goal


@torch.no_grad()
def closed_loop(model, envs: list, eps: list, gain: torch.Tensor, config: FeedbackConfig) -> dict:
    ctrl = OnlineTransport(model, gain, config)
    n = len(eps)
    state, prev, obs, goal = reset(model, envs, eps)
    done, success, collided = (np.zeros(n, dtype=bool) for _ in range(3))
    trace = [[] for _ in eps]
    for _ in range(p1.MAX_NAV_STEPS):
        hist = ctrl.history(prev)
        _, z, state, _ = model.step_online_rings(obs, hist, state)
        proposal = model.propose_action(z, state.m_t, goal, hist, ring_readouts=state.ring_readouts)
        prev, diag = ctrl.propose(z, state.m_t, proposal)
        applied = prev.numpy()
        live = ~done
        for i in np.flatnonzero(live):
            obs[i], info = envs[i].step_physics(applied[i])
            collided[i] = info["hit_wall"]
            success[i] = not collided[i] and info["reached"] and info["cube_speed"] < .40
            done[i] = success[i] or collided[i]
        outcomes = ctrl.observe(model.encode(torch.tensor(obs))[1], torch.tensor(live))
        delta = (prev - (proposal*gain).clamp(-1, 1)).norm(dim=-1)
        for i in np.flatnonzero(live):
            trace[i].append([float(applied[i, 0]), float(applied[i, 1]), int(diag["enabled"][i]),
                             float(delta[i]), float(outcomes["raw_mse"][i]), float(outcomes["online_mse"][i])])
        if done.all():
            break
    if [len(t) for t in trace] != ctrl.ls.count.tolist():
        raise ValueError("Inactive episode received a correction")
    return {"outcomes": np.stack([success, collided], -1).astype(int).tolist(),
            "qr_bytes_per_slot": ctrl.ls.nbytes() // n, "trace": trace}


@torch.no_grad()
def excitation(model, envs: list, eps: list, seed: int) -> dict:
    """Execute predetermined physical commands without reacting to future observations or feedback."""
    # Each contact triplet shares the same eight underlying trajectories.
    plan = independent_plans(seed * 100000 + 93500, 20, 18)
    plan = np.concatenate([plan, plan[12:], plan[12:]])
    _, _, x, _ = reset(model, envs, eps)
    frames = [x.copy()]
    valid = np.ones(len(eps), dtype=bool)
    masks = []
    for actions in plan.transpose(1, 0, 2):
        masks.append(valid.copy())
        for i in np.flatnonzero(valid):
            x[i], info = envs[i].step_physics(actions[i])
            valid[i] = not info["hit_wall"]
        frames.append(x.copy())
    return {"obs": torch.tensor(np.stack(frames, 1)), "actions": torch.tensor(plan),
            "live": torch.tensor(np.stack(masks, 1)),
            "sha256": sha256(plan.tobytes() + np.stack(frames, 1).tobytes() + np.stack(masks, 1).tobytes()).hexdigest()}


@torch.no_grad()
def prequential(model, eps: list, panel: dict, gain: torch.Tensor, config: FeedbackConfig) -> dict:
    """At origin t freeze the online QR fit. Score before folding in transition t.

    Multiple open-loop steps keep memory fixed at the origin and advance z
    using only the predetermined commands. The state is never fit on a later
    target in the same evaluation window.
    """
    obs, u, valid = panel["obs"], panel["actions"], panel["live"]
    n, steps, _ = u.shape
    ctrl = OnlineTransport(model, gain, config)
    st, prev = model.reset_online_state(n), torch.zeros(n, 2)
    for i in range(p1.HOLD_START, p1.STAGE_STEPS):
        _, _, st, _ = model.step_online_rings(np.stack([e.obs_seq[i] for e in eps]), prev, st)
        prev = torch.tensor(np.stack([e.hist_actions[i] for e in eps]))
    errors = {h: torch.zeros(n, 4) for h in HORIZONS}
    truth = model.encode(obs)[1]
    for t in range(steps):
        _, z, st, _ = model.step_online_rings(obs[:, t], ctrl.history(prev), st)
        m = st.m_t
        # The physical commands here are independent of the adaptive controller.
        # Use signed orientation only for all dynamics models in this panel.
        a = ctrl.history(u[:, t])
        x = residual_features(config.feature, z, m, a)
        if ctrl.ls is None:
            from mqr.jepa.online_transport import OrthogonalLeastSquares
            ctrl.ls = OrthogonalLeastSquares(x, z.size(-1), ridge=config.ridge)
        raw, online = z, z
        for h in range(1, min(max(HORIZONS), steps - t) + 1):
            cmd = ctrl.history(u[:, t+h-1])
            f = residual_features(config.feature, online, m, cmd)
            raw = model.predict_next(raw, m, cmd)
            online = model.predict_next(online, m, cmd) + ctrl.ls.predict(f)
            if h == 1:
                base = raw
            if h in HORIZONS:
                ok = valid[:, t+h-1]
                y = truth[:, t+h]
                errors[h][ok, 0] += 1
                for idx, pred in enumerate((z, raw, online)):
                    err = (pred - y).square().mean(-1)
                    errors[h][ok, idx+1] += err[ok]
        ctrl.ls.observe(x, truth[:, t+1] - base, valid[:, t])
        prev = u[:, t]
    return {str(h): vals.tolist() for h, vals in errors.items()}


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    files = hashes()
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    source, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    refs = probe.reference_trials(source)
    offset = torch.tensor(np.stack([ep.obs_seq[0, 10:12] for ep in refs])).mean(0)
    panels = {setting: probe.test_panel(env, seed, setting) for setting in rm.SETTINGS}
    for arm in args.arms:
        path = args.out / f"online-{seed}-{arm}.json"
        if path.exists():
            raise FileExistsError(path)
        model, info = fit_source(arm, records, branches, seed, 160, device, args.source_cache)
        key = model_hash(model)
        filters = rm.fit_filters(model, refs, offset)
        result = {}
        for setting, (eps, labels) in panels.items():
            gain = filters["jepa_ring"].estimate(*rm.public_tap(eps, offset)).gain
            envs = [p1.PushCubeV4Env(p1.make_p1_env_config()) for _ in eps]
            fixed = excitation(model, envs, eps, seed)
            rolls = {k: closed_loop(model, envs, eps, gain, cfg) for k, cfg in CONFIGS.items()}
            preds = {k: prequential(model, eps, fixed, gain, config)
                     for k, config in CONFIGS.items() if k.startswith("online_")}
            result[setting] = {
                "protocol": probe.protocol(setting), "labels_evaluation_only": labels,
                "integrity": p1.audit_v4_dataset_integrity(source, eps, require_unique_paths=True),
                "start_keys": [str(p1.record_key_v4(ep)) for ep in eps],
                "gains": gain.tolist(), "arms": rolls, "excitation_sha256": fixed["sha256"],
                "prequential": preds,
            }
            print(seed, arm, setting, {k: sum(y[0] for y in v["outcomes"][12:]) for k, v in rolls.items()},
                  flush=True)
        if model_hash(model) != key or hashes() != files:
            raise RuntimeError("Policy or evaluation changed during adaptation")
        p1.save_strict_json(path, {
            "seed": seed, "arm": arm, "split": "dev", "file_sha256": files,
            "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "torch": str(torch.__version__),
            "mujoco": p1.mujoco.__version__, "trained_model_sha256": key, "source_key": info["source_key"],
            "taps": len(refs), "n_target_demonstrations": 0, "n_target_support_episodes": 0,
            "n_probe_transitions": probe.PROBE_LENGTH, "methods": {k: asdict(c) for k, c in CONFIGS.items()},
            "trace_columns": ["action_x", "action_y", "enabled", "change_l2", "frozen_mse", "updated_mse"],
            "excitation_columns": ["n", "persistence_sse", "frozen_sse", "updated_sse"], "panels": result,
        })


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", choices=p1.DEV_SEEDS, default=p1.DEV_SEEDS)
    p.add_argument("--arms", nargs="+", choices=rm.ARMS, default=rm.ARMS)
    p.add_argument("--source-cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = p1.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        run(seed, args, device)


if __name__ == "__main__":
    main()
