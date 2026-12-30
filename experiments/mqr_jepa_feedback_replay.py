"""Paired first-intervention test and direct multi-step JEPA residuals on P1 dev.

Uses the frozen source models, measured probe gains and recorded actuator
traces from mqr_jepa_online_transport. All branches start at the same reset.
Only one online action is injected in the first-only branch. Later actions
are closed-loop aligned Direct outputs from its *own* resulting history.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_online_transport as old
from experiments.mqr_jepa_online_transport import independent_plans, model_hash, p1, probe, rm
from mqr.jepa.horizon_residual import matched_horizons

FORKS = ("aligned", "first", "full")
FEATURES = ("bias", "action", "state", "ring", "both")
COLUMNS = ("windows", "persistence", "frozen", "recursive", "direct", "scaled", "weight_sum")


def hashes() -> dict:
    files = old.hashes()
    for name in ("mqr/jepa/horizon_residual.py", "experiments/mqr_jepa_feedback_replay.py"):
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def state_digest(env: p1.PushCubeV4Env) -> str:
    """Hash all integration variables, including warm starts, before applying an action."""
    spec = p1.mujoco.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(p1.mujoco.mj_stateSize(env.model, spec), dtype=np.float64)
    p1.mujoco.mj_getState(env.model, env.data, buf, spec)
    return sha256(buf.tobytes()).hexdigest()


def first_change(left: list, right: list) -> int:
    """Return the zero-based first divergent motor command or -1 for an identical run."""
    for t, (u, v) in enumerate(zip(left, right)):
        if u[:2] != v[:2]:
            return t
    if len(left) != len(right):
        raise ValueError("Unequal termination with the same controls")
    return -1


def predictions(model, z: list, m: list, actions: list, live: list, gain: torch.Tensor) -> dict:
    """Score the exact executed actions after undoing signed calibration and clipping."""
    z, m, physical, valid = [torch.stack(items, dim=1) for items in (z, m, actions, live)]
    source = (physical / gain[:, None]).clamp(-1., 1.)
    digest = sha256()
    for v in (z, m, physical, source, valid):
        digest.update(v.contiguous().numpy().tobytes())
    return {"path_sha256": digest.hexdigest(), "steps": valid.sum(1).tolist(),
            "predictions": {feature: {h: data.tolist() for h, data in
                                        matched_horizons(model, z, m, source, valid, feature=feature).items()}
                            for feature in FEATURES}}


@torch.no_grad()
def replay(model, envs: list, eps: list, gain: torch.Tensor, data: dict, fork: str, switch: list) -> tuple:
    """Replay measured actions or apply exactly one intervention before returning to Direct."""
    if fork not in FORKS:
        raise ValueError(fork)
    state, prev, obs, goal = old.reset(model, envs, eps)
    aligned, online = (data["arms"][name] for name in ("aligned", "online_ring"))
    n = len(eps)
    rows = [{"reset": state_digest(e), "before": None, "after": None, "measurements": []}
            for e in envs]
    traces = [sha256() for _ in eps]
    done = np.zeros(n, dtype=bool)
    zs, ms, us, live = [], [], [], []
    starts = np.stack([o[4:6] for o in obs]).astype(np.float64)
    goals = np.stack([e.goal_xy for e in eps]).astype(np.float64)
    axes = goals - starts
    axes /= np.maximum(np.linalg.norm(axes, axis=-1, keepdims=True), 1e-8)
    for t in range(p1.MAX_NAV_STEPS):
        hist = prev * gain.sign()
        _, z, state, _ = model.step_online_rings(obs, hist, state)
        proposal = model.propose_action(z, state.m_t, goal, hist, ring_readouts=state.ring_readouts)
        cmd = (proposal.clamp(-1., 1.) * gain).clamp(-1., 1.)
        if fork == "aligned":
            zs.append(z)
            ms.append(state.m_t)
            live.append(torch.tensor(~done))
        for i in np.flatnonzero(~done):
            k, row = switch[i], rows[i]
            if fork == "aligned" or k < 0 or t <= k:
                if cmd[i].tolist() != aligned["trace"][i][t][:2]:
                    raise ValueError(f"Direct replay mismatch at {fork}/{i}/{t}")
            if t == k:
                row["before"] = state_digest(envs[i])
                row["prefix_actions"] = traces[i].hexdigest()
            if fork == "full" or (fork == "first" and t == k):
                cmd[i] = torch.tensor(online["trace"][i][t][:2])
            u = cmd[i].numpy()
            traces[i].update(u.tobytes())
            obs[i], info = envs[i].step_physics(u)
            if t == k:
                row["after"] = state_digest(envs[i])
                row["at_fork"] = u.tolist()
            projection = (info["cube_xy"] - goals[i]) @ axes[i]
            row["measurements"].append([info["goal_dist"], info["cube_speed"], float(projection),
                                        int(info["pusher_cube_contact"]), int(info["hit_wall"])])
            done[i] = info["hit_wall"] or (info["reached"] and info["cube_speed"] < .40)
        prev = cmd
        if fork == "aligned":
            us.append(cmd)
        if done.all():
            break
    for i, (row, actions) in enumerate(zip(rows, traces)):
        row["action_sha256"] = actions.hexdigest()
        if fork != "first":
            arm = online if fork == "full" else aligned
            d, speed, _, _, wall = row["measurements"][-1]
            outcome = [int(not wall and d <= envs[i].cfg.goal_radius and speed < .40), wall]
            if outcome != arm["outcomes"][i] or len(row["measurements"]) != len(arm["trace"][i]):
                raise ValueError("Outcome or termination mismatch")
    pred = None
    if fork == "aligned":
        zs.append(model.encode(torch.tensor(obs))[1])
        pred = predictions(model, zs, ms, us, live, gain)
    return rows, pred


@torch.no_grad()
def predetermined(model, envs: list, eps: list, gain: torch.Tensor, seed: int) -> dict:
    """Commands sampled before navigation, no goal feedback or successful-trial filtering."""
    plans = independent_plans(seed * 100000 + 93500, 20, 18)
    plans = torch.tensor(np.concatenate([plans, plans[12:], plans[12:]]))
    physical = (plans * gain[:, None]).clamp(-1., 1.)
    state, prev, obs, _ = old.reset(model, envs, eps)
    valid = np.ones(len(eps), dtype=bool)
    zs, ms, us, live = [], [], [], []
    for cmd in physical.unbind(1):
        _, z, state, _ = model.step_online_rings(obs, prev * gain.sign(), state)
        zs.append(z)
        ms.append(state.m_t)
        us.append(cmd)
        live.append(torch.tensor(valid))
        for i in np.flatnonzero(valid):
            obs[i], info = envs[i].step_physics(cmd[i].numpy())
            valid[i] = not info["hit_wall"]
        prev = cmd
    zs.append(model.encode(torch.tensor(obs))[1])
    result = predictions(model, zs, ms, us, live, gain)
    result["plan_sha256"] = sha256(plans.numpy().tobytes()).hexdigest()
    return result


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    files = hashes()
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    source, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    panels = {s: probe.test_panel(env, seed, s) for s in rm.SETTINGS}
    refs = probe.reference_trials(source)
    offset = torch.tensor(np.stack([e.obs_seq[0, 10:12] for e in refs])).mean(0)
    for arm in args.arms:
        path = args.out / f"fork-{seed}-{arm}.json"
        if path.exists():
            raise FileExistsError(path)
        parent = args.online / f"online-{seed}-{arm}.json"
        raw = parent.read_bytes()
        old_data = json.loads(raw)
        if (old_data["file_sha256"] != old.hashes() or old_data["split"] != "dev" or
                (old_data["seed"], old_data["arm"]) != (seed, arm)):
            raise ValueError("Unmatched parent source or development split")
        model, info = old.fit_source(arm, records, branches, seed, 160, device, args.source_cache)
        key = model_hash(model)
        if key != old_data["trained_model_sha256"] or info["source_key"] != old_data["source_key"]:
            raise ValueError("Wrong source policy")
        filt = rm.fit_filters(model, refs, offset)["jepa_ring"]
        result = {}
        for setting, (eps, labels) in panels.items():
            data = old_data["panels"][setting]
            gain = filt.estimate(*rm.public_tap(eps, offset)).gain
            if (gain.tolist() != data["gains"] or labels != data["labels_evaluation_only"]
                    or [str(p1.record_key_v4(e)) for e in eps] != data["start_keys"]):
                raise ValueError("Paired trials changed")
            switch = [first_change(x, y) for x, y in zip(data["arms"]["aligned"]["trace"],
                                                          data["arms"]["online_ring"]["trace"])]
            envs = [p1.PushCubeV4Env(p1.make_p1_env_config()) for _ in eps]
            values = {"switch": switch, "goal_radius": env.cfg.goal_radius}
            for fork in FORKS:
                values[fork], pred = replay(model, envs, eps, gain, data, fork, switch)
                if pred is not None:
                    values["recorded"] = pred
            for a, b, c in zip(*(values[k] for k in FORKS)):
                if any(a[k] != b[k] or a[k] != c[k] for k in ("reset", "before")) or b["after"] != c["after"]:
                    raise ValueError("Counterfactual changed pre-intervention state or first transition")
            values["preset"] = predetermined(model, envs, eps, gain, seed)
            print(seed, arm, setting, sum(k >= 0 for k in switch[12:]), "target changes", flush=True)
            result[setting] = values
        if model_hash(model) != key or files != hashes() or parent.read_bytes() != raw:
            raise ValueError("Frozen policy, parent or program changed")
        p1.save_strict_json(path, {
            "seed": seed, "arm": arm, "split": "dev", "trained_model_sha256": key,
            "file_sha256": files, "parent_sha256": sha256(raw).hexdigest(),
            "measurement_columns": ["distance", "speed", "along_goal_axis", "contact", "wall"],
            "prediction_columns": COLUMNS, "panels": result,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=p1.DEV_SEEDS, default=p1.DEV_SEEDS)
    parser.add_argument("--arms", nargs="+", choices=rm.ARMS, default=rm.ARMS)
    for name in ("online", "out", "source-cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = p1.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        run(seed, args, device)


if __name__ == "__main__":
    main()
