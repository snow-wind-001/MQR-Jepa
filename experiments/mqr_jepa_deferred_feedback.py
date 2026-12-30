"""Evaluate multi-horizon feedback in the actual P1 development control loop.

The first two source policies and taps match the fork experiment. The third
source is the scaled projector without hidden normalization. No per-shift
settings, terminal signals, expert target actions or contact flags enter the
controller. All evaluation interventions operate on held-out physical episodes.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_online_transport as old
from experiments import mqr_jepa_projector_transfer as projector
from experiments.mqr_jepa_online_transport import model_hash, p1, probe, rm
from mqr.jepa.deferred_feedback import DeferredConfig, DeferredController

ARMS = ("raw_hidden", "scaled_hidden", "scaled_none")
CONFIGS = {
    "aligned": DeferredConfig(strength=0.),
    "ring_one": DeferredConfig(horizons=(1,)),
    "unbounded": DeferredConfig(bound="none"),
    "angle": DeferredConfig(bound="rotate"),
    "ring": DeferredConfig(),
    "state": DeferredConfig(feature="state"),
    "both": DeferredConfig(feature="both"),
    "action": DeferredConfig(feature="action"),
    "bias": DeferredConfig(feature="bias"),
}
TRACE = ("x", "y", "base_x", "base_y", "eligible", "weight_1", "weight_3", "weight_5",
         "distance", "cube_speed", "wall", "contact")


def hashes() -> dict:
    files = {**projector.hashes(), **old.hashes()}
    for name in ("mqr/jepa/horizon_residual.py", "mqr/jepa/deferred_feedback.py",
                 "experiments/mqr_jepa_deferred_feedback.py"):
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


@torch.no_grad()
def evaluate(model, envs: list, eps: list, gain: torch.Tensor, cfg: DeferredConfig) -> dict:
    ctrl = DeferredController(model, gain, cfg)
    state, prev, obs, goal = old.reset(model, envs, eps)
    done = np.zeros(len(eps), dtype=bool)
    traces = [[] for _ in eps]
    for _ in range(p1.MAX_NAV_STEPS):
        past = prev * gain.sign()
        _, z, state, _ = model.step_online_rings(obs, past, state)
        proposal = model.propose_action(z, state.m_t, goal, past, ring_readouts=state.ring_readouts)
        prev, diag = ctrl.propose(z, state.m_t, proposal)
        live = ~done
        for i in np.flatnonzero(live):
            obs[i], info = envs[i].step_physics(prev[i].numpy())
            done[i] = info["hit_wall"] or (info["reached"] and info["cube_speed"] < .40)
            weights = diag["weights"][i].tolist()
            traces[i].append([*prev[i].tolist(), *diag["base"][i].tolist(), int(diag["eligible"][i]),
                              *weights, *([0.] * (3 - len(weights))), info["goal_dist"], info["cube_speed"],
                              int(info["hit_wall"]), int(info["pusher_cube_contact"])])
        ctrl.observe(model.encode(torch.tensor(obs))[1], torch.tensor(live))
        if done.all():
            break
    counts = torch.tensor([len(r) for r in traces])
    for h, fit in ctrl.fit.items():
        if not torch.equal(fit.fit.count, (counts - h + 1).clamp_min(0)):
            raise ValueError("Not exactly one observation per valid endpoint")
    return {"trace": traces, "scores": {str(h): table.tolist() for h, table in ctrl.scores.items()},
            "qr_bytes_per_slot": sum(r.fit.nbytes() for r in ctrl.fit.values()) // len(eps)}


def wins(rows: dict) -> int:
    return sum(r[-1][8] <= p1.GOAL_RADIUS and r[-1][9] < .4 and not r[-1][10] for r in rows["trace"][12:])


def run(seed: int, args: argparse.Namespace, device: str) -> None:
    files = hashes()
    env = p1.PushCubeV4Env(p1.make_p1_env_config())
    source, records, branches = p1.build_nominal_source_training_data(seed, env, n_expert=64, n_exploratory=56)
    refs = probe.reference_trials(source)
    offset = torch.tensor(np.stack([e.obs_seq[0, 10:12] for e in refs])).mean(0)
    panels = {s: probe.test_panel(env, seed, s) for s in rm.SETTINGS}
    for arm in args.arms:
        out = args.root / "deferred" / f"deferred-{seed}-{arm}.json"
        if out.exists():
            raise FileExistsError(out)
        original = args.root / "projector" / f"projector-{seed}-{arm}.json"
        anchor = json.loads(original.read_text())
        model, info = projector.fit(arm, records, branches, seed, device, args.source_cache)
        key = model_hash(model)
        if key != anchor["trained_model_sha256"] or info["source_key"] != anchor["source"]["source_key"]:
            raise ValueError("Projector weights do not match")
        filt = rm.fit_filters(model, refs, offset)["jepa_ring"]
        result = {}
        for setting, (eps, labels) in panels.items():
            anchor_panel = anchor["panels"][setting]
            if ([str(p1.record_key_v4(e)) for e in eps] != anchor_panel["start_keys"]
                    or anchor_panel["labels_evaluation_only"] != labels):
                raise ValueError("Unmatched probe histories")
            gain = filt.estimate(*rm.public_tap(eps, offset)).gain
            envs = [p1.PushCubeV4Env(p1.make_p1_env_config()) for _ in eps]
            arms = {k: evaluate(model, envs, eps, gain, cfg) for k, cfg in CONFIGS.items()}
            if arm.endswith("hidden"):
                name = arm.split("_")[0] + "_sadl"
                ref = json.loads((args.root / "online" / f"online-{seed}-{name}.json").read_text())["panels"][setting]
                if (ref["gains"] != gain.tolist() or
                        any([x[:2] for x in a] != [x[:2] for x in b] for a, b in
                            zip(arms["aligned"]["trace"], ref["arms"]["aligned"]["trace"]))):
                    raise ValueError("Original motor commands not replicated")
            result[setting] = {"gains": gain.tolist(), "arms": arms}
            print(seed, arm, setting, {k: wins(rows) for k, rows in arms.items()}, flush=True)
        if model_hash(model) != key or hashes() != files:
            raise ValueError("Source changed")
        p1.save_strict_json(out, {
            "seed": seed, "split": "dev", "arm": arm, "trained_model_sha256": key,
            "file_sha256": files, "anchor_sha256": sha256(original.read_bytes()).hexdigest(),
            "probe_length": probe.PROBE_LENGTH, "source_trials": len(refs),
            "configs": {k: asdict(cfg) for k, cfg in CONFIGS.items()}, "trace_columns": TRACE,
            "panels": result,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=p1.DEV_SEEDS, default=p1.DEV_SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = p1.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        run(seed, args, device)


if __name__ == "__main__":
    main()
