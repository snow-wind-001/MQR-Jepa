"""Isolate the source action directions in the calibrated JEPA response memory.

All controllers receive the same ten test transitions and frozen Direct actor.
The 'branched' comparator uses extra *source-only* simulator counterfactuals
from the same integration states as the real pulses. Three random comparators
rotate the entire basis into a different subspace while preserving its Gram
matrix. The runtime tap and alignment of action histories stay unchanged.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_online_transport as old
from experiments import mqr_jepa_projector_transfer as projector
from experiments.mqr_jepa_online_transport import model_hash, p1, probe, rm
from mqr.jepa.probe_adapt import measure_probe
from mqr.jepa.response_memory import ResponseBasis

ARMS = ("raw_hidden", "scaled_hidden", "scaled_none")
DIRECTIONS = ("jepa", "no_m", "empirical", "velocity", "branched", "random_0", "random_1", "random_2")


def hashes() -> dict:
    files = {**old.hashes(), **projector.hashes()}
    files["experiments/mqr_jepa_response_direction.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return files


def matched_branches(env: p1.PushCubeV4Env, refs: list, offset: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Recreate nominal taps exactly, varying only the principal action at each time."""
    spec = p1.mujoco.mjtState.mjSTATE_INTEGRATION
    snap = np.empty(p1.mujoco.mj_stateSize(env.model, spec), np.float64)
    history = sha256()
    idle = []
    n_changed = 0
    for ep in refs:
        if ep.shift_split != "nominal":
            raise ValueError("Branches are permitted only on source trials")
        rng = np.random.default_rng(ep.meta["geometry_seed"])
        rng.random(6)  # The source generator draws six navigation coordinates before the tap.
        cx, cy = rng.uniform(-.008, .008, 2)
        px = cx - .150 + rng.uniform(-.004, .004)
        py = cy - .015 + rng.uniform(-.004, .004)
        initial = env.reset(pusher_xy=(px, py), cube_xy=(cx, cy), cube_yaw=0.,
                            goal_xy=ep.goal_xy, obs_goal_xy=ep.goal_xy, env_params=ep.env_params)
        if not np.array_equal(initial, ep.obs_seq[0]):
            raise ValueError("Failed to reproduce the initial source tap")
        alternative = []
        for t, action in enumerate(ep.hist_actions[:probe.PROBE_LENGTH]):
            p1.mujoco.mj_getState(env.model, env.data, snap, spec)
            history.update(snap.tobytes())
            cmd = action.copy()
            cmd[np.argmax(abs(cmd))] = 0.
            n_changed += int(not np.array_equal(cmd, action))
            other, _ = env.step_physics(cmd)
            alternative.append(other)
            p1.mujoco.mj_setState(env.model, env.data, snap, spec)
            restore = np.empty_like(snap)
            p1.mujoco.mj_getState(env.model, env.data, restore, spec)
            if restore.tobytes() != snap.tobytes():
                raise ValueError("Actuator counterfactual did not use the same state")
            actual, _ = env.step_physics(action)
            if not np.array_equal(actual, ep.obs_seq[t+1]):
                raise ValueError(f"Source tap diverged at {t}")
        idle.append(np.stack(alternative))
    obs = torch.tensor(np.stack(idle))
    obs[..., 10:12] = offset + torch.tensor(np.stack([ep.obs_seq[:1, 4:6] for ep in refs])) - obs[..., 4:6]
    return obs, {"state_sha256": history.hexdigest(), "counterfactual_steps": len(refs)*probe.PROBE_LENGTH,
                 "different_commands": n_changed, "idle_obs_sha256": sha256(obs.numpy().tobytes()).hexdigest()}


def random_basis(rows: torch.Tensor, seed: int) -> torch.Tensor:
    """Map two directions to a random orthonormal frame with the original inner products."""
    gen = torch.Generator(device=rows.device).manual_seed(seed)
    frame, _ = torch.linalg.qr(torch.randn(rows.T.shape, generator=gen, device=rows.device, dtype=rows.dtype))
    _, factor = torch.linalg.qr(rows.T)
    result = (frame @ factor).T
    torch.testing.assert_close(result @ result.T, rows @ rows.T, atol=1e-5, rtol=2e-5)
    return result


def pullback(model, obs: torch.Tensor, template: ResponseBasis, directions: torch.Tensor) -> ResponseBasis:
    """As in ResponseBasis.fit, only replace the source matrix before its pseudoinverse."""
    dual = torch.linalg.pinv(directions, rtol=.005).T
    with torch.enable_grad():
        anchors = obs[:, :-1].detach().mean(0).requires_grad_()
        z = model.encode(anchors)[1]
        weights = torch.autograd.grad(z, anchors, grad_outputs=template.mask @ dual)[0].detach()
    pulses = ((obs.diff(dim=1) * weights).sum(-1, keepdim=True) * template.mask.abs()).detach()
    return ResponseBasis(template.schedule, template.mask, weights, pulses, torch.linalg.svdvals(directions))


@torch.no_grad()
def directions(model, obs: torch.Tensor, actions: torch.Tensor, idle: torch.Tensor, seed: int) -> tuple:
    sig = measure_probe(model, obs, actions)
    template = ResponseBasis.fit(model, obs, actions)
    actual = sig.observed - model.encode(idle)[1]
    basis = {name: template.mask.T @ x.mean(0) for name, x in (
        ("jepa", sig.prediction - sig.idle), ("no_m", sig.prediction_no_m - sig.idle_no_m),
        ("empirical", sig.dz), ("branched", actual))}
    for j in range(3):
        basis[f"random_{j}"] = random_basis(basis["jepa"], seed * 101 + j)
    result, stats = {}, {}
    for k in DIRECTIONS:
        if k == "velocity":
            base = ResponseBasis.fit(model, obs, actions, direction="velocity")
            cosine = None
        else:
            base = pullback(model, obs, template, basis[k])
            cosine = F.cosine_similarity(basis[k], basis["branched"]).tolist()
        if k == "jepa" and not torch.equal(base.weights, template.weights):
            raise ValueError("JEPA reference reconstruction failed")
        result[k] = base.compile("ring")
        stats[k] = {"cosine_to_branched": cosine, "weights_sha256": sha256(base.weights.numpy()).hexdigest(),
                    "source_center": result[k].center.tolist(), "source_spread": result[k].spread.tolist(),
                    "basis": basis[k].tolist() if k in basis else None, "tap_bytes": result[k].nbytes()}
    return result, stats


@torch.no_grad()
def direct(model, envs: list, eps: list, gain: torch.Tensor) -> dict:
    """No gradient or secondary compensation. Only signed actuator coordinate alignment."""
    done, win, wall = (np.zeros(len(eps), dtype=bool) for _ in range(3))
    state, prev, obs, goal = old.reset(model, envs, eps)
    trace = [sha256() for _ in eps]
    steps = np.zeros(len(eps), int)
    for _ in range(p1.MAX_NAV_STEPS):
        past = prev * gain.sign()
        _, z, state, _ = model.step_online_rings(obs, past, state)
        proposal = model.propose_action(z, state.m_t, goal, past, ring_readouts=state.ring_readouts)
        prev = (proposal * gain).clamp(-1, 1)
        for i in np.flatnonzero(~done):
            u = prev[i].numpy()
            trace[i].update(u.tobytes())
            steps[i] += 1
            obs[i], info = envs[i].step_physics(u)
            wall[i] = info["hit_wall"]
            win[i] = not wall[i] and info["reached"] and info["cube_speed"] < .4
            done[i] = win[i] or wall[i]
        if done.all():
            break
    return {"gains": gain.tolist(), "steps": steps.tolist(), "actions": [x.hexdigest() for x in trace],
            "outcomes": np.stack([win, wall], 1).astype(int).tolist()}


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    files = hashes()
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    source, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    refs = probe.reference_trials(source)
    offset = torch.tensor(np.stack([e.obs_seq[0, 10:12] for e in refs])).mean(0)
    obs, actions = rm.public_tap(refs, offset)
    idle, info = matched_branches(env, refs, offset)
    panels = {s: probe.test_panel(env, seed, s) for s in rm.SETTINGS}
    for arm in args.arms:
        out = args.root / "direction" / f"direction-{seed}-{arm}.json"
        if out.exists():
            raise FileExistsError(out)
        original = args.root / "projector" / f"projector-{seed}-{arm}.json"
        ref = json.loads(original.read_text())
        model, _ = projector.fit(arm, records, branches, seed, device, args.source_cache)
        key = model_hash(model)
        if key != ref["trained_model_sha256"]:
            raise ValueError("Source weights differ")
        filters, stats = directions(model, obs, actions, idle, seed)
        results = {}
        for s, (eps, labels) in panels.items():
            if [str(p1.record_key_v4(e)) for e in eps] != ref["panels"][s]["start_keys"]:
                raise ValueError("Geometry differs")
            envs = [p1.PushCubeV4Env(p1.make_p1_env_config()) for _ in eps]
            tap = rm.public_tap(eps, offset)
            table = {k: direct(model, envs, eps, f.estimate(*tap).gain) for k, f in filters.items()}
            results[s] = table
            print(seed, arm, s, {k: sum(y[0] for y in v["outcomes"][12:]) for k, v in table.items()}, flush=True)
        if key != model_hash(model) or files != hashes():
            raise ValueError("Model or files changed")
        p1.save_strict_json(out, {
            "split": "dev", "seed": seed, "arm": arm, "file_sha256": files,
            "trained_model_sha256": key, "source_branches": info, "sources": stats,
            "source_taps": len(refs), "anchor_sha256": sha256(original.read_bytes()).hexdigest(),
            "panels": results,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=p1.DEV_SEEDS, default=p1.DEV_SEEDS, nargs="+")
    parser.add_argument("--arms", choices=ARMS, default=ARMS, nargs="+")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = p1.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        run(seed, args, device)


if __name__ == "__main__":
    main()
