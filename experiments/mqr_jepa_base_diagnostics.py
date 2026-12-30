"""Evaluate MQR source learnability on separate nominal PushCube episodes (CPU dev protocol)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import sys
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import mqr_jepa_exp3_continual_grow as ex
from experiments import mqr_jepa_exp1_anticollapse as exp1
from mqr.jepa.sadl import effective_rank, shuffled_transmission_null

RECIPES = {"legacy": ("sigreg", False), "balanced": ("sigreg", True),
           "vicreg": ("vicreg", False), "vicreg_balanced": ("vicreg", True)}


@torch.no_grad()
def probe(model: ex.MQRJEPAGrowWorldModel, episodes: list, seed: int) -> dict[str, Any]:
    """Compare the first action with a paired intervention on the staging history only."""
    data = ex.collate_full_trajectories(episodes, action_dim=model.cfg.action_dim)
    obs, act, starts = (data[key] for key in ("obs_seq", "act_seq", "ctrl_starts"))
    if not (starts == starts[0]).all() or starts[0] <= 0:
        raise ValueError("This probe requires a common non-empty staging history")
    control = data["control_mask"].bool() & data["valid_mask"].bool()
    idx = torch.arange(len(obs))
    goal = model.encode(data["goal_obs"])[1]
    result = {}
    for swap in (False, True):
        inputs, history_actions = obs.clone(), act.clone()
        if swap:
            length = int(starts[0])
            inputs[:, :length] = obs[:, :length].roll(1, 0)
            # Keep the executed action at the boundary and the actor input identical.
            history_actions[:, :length - 1] = act[:, :length - 1].roll(1, 0)
        roll = model.forward_sequence(inputs, history_actions)
        h, z, m, dyn = (roll[key][:, :-1] for key in ("h_enc_seq", "z_seq", "m_seq", "h_dyn_seq"))
        pred = model.act_direct(z[idx, starts], m[idx, starts], dyn[idx, starts], goal, act[idx, starts - 1])
        truth = act[idx, starts]
        result["swapped" if swap else "original"] = {
            "first_mse": float((pred - truth).square().mean()),
            "first_y_sign": float(((pred[:, 1] * truth[:, 1]) > 0).double().mean()),
        }
        if not swap:
            for label, mask in (("decision", (idx, starts)), ("control", control),
                                ("valid", data["valid_mask"].bool())):
                features = [x[mask] for x in (h, z, m)]
                ranks = {k: effective_rank(x) for k, x in zip(("H", "Z", "memory"), features)}
                rows = torch.linspace(0, len(features[0]) - 1, min(len(features[0]), 512)).long()
                stats = shuffled_transmission_null(features[0][rows], features[1][rows], n_shuffles=64, seed=seed)
                result[label] = {**ranks, "tr_excess": stats["tr_excess"], "rows": len(features[0])}
    return result


def contact_probe(seed: int, recipe: str, suite: str) -> dict[str, Any]:
    """Extra source-only diagnostics outside the Exp1 ten-arm protocol and its blocked gate."""
    demand, balanced = RECIPES[recipe]
    spec = replace(exp1.get_suite_recipe(suite, smoke=True), n_train_p1=96, p1_steps=160,
                   p1_batch_size=32, n_eval_old=48, balanced_base=balanced)
    cfg = exp1.PushCubeV4Config(
        obs_protocol=spec.obs_protocol, mode=spec.mode, shift_name=spec.p1_shift,
        event_window=spec.event_window, delay=spec.delay, task_id=spec.p1_task_id,
        memory_rule=spec.memory_rule, max_steps=spec.max_env_steps)
    train = exp1.generate_pushcube_v4_dataset(seed * 100 + 1, spec.n_train_p1, cfg)
    test = exp1.generate_pushcube_v4_dataset(seed * 100 + 2, spec.n_eval_old, cfg)
    audit = exp1.audit_v4_dataset_integrity(train, test)
    if audit["exact_overlap"]:
        raise ValueError("Contact train/test overlap")
    device = torch.device("cpu")
    opts = ex.BALANCED_BASE_KWARGS if balanced else {}
    mcfg = replace(exp1._make_base_cfg(spec, use_ring=True, use_sadl=True),
                   sadl_demand_type=demand, **opts)
    exp1._seed_everything(seed + 5000, device)
    template = ex.MQRJEPAGrowWorldModel(mcfg)
    exp1._seed_everything(seed + 7000, device)
    model = ex.MQRJEPAGrowWorldModel(mcfg)
    exp1._copy_shared_core_weights(template, model)
    batch = exp1._collate_suite_episodes(train, spec, device)
    indices, erasures = exp1._build_shared_train_schedule(len(train), batch["obs_all"].shape[1], spec, seed)
    exp1._seed_everything(seed + 7001, device)
    exp1._train_phase1_shared(model, batch, indices, erasures, spec, device)
    health, _ = exp1._measure_exp1_health(model, test, spec, device, seed=seed + 11)
    return dict(seed=seed, recipe=recipe, config=asdict(spec), integrity=audit,
                health=health, gate_verified=False,
                closed=exp1._eval_closed_loop(model, exp1.PushCubeV4Env(cfg), test, seed=seed + 101))


def run(seed: int, recipe: str, suite: str = "stream") -> dict[str, Any]:
    torch.set_num_threads(1)
    if suite != "stream":
        return contact_probe(seed, recipe, suite)
    demand, balanced = RECIPES[recipe]
    cfg = ex.Exp3RunConfig(base_train_steps=160, train_phase_a_episodes=96, episodes_per_phase=8,
                           balanced_base=balanced, sadl_demand_type=demand)
    stream_cfg = ex.ContinualStreamConfig(episodes_per_phase=8, max_steps=cfg.max_steps,
                                          substeps=cfg.substeps, goal_radius=cfg.goal_radius)

    def sample(n, offset, train=None):
        return ex.build_continual_stream_v4(
            seed=seed * 1009 + offset, cfg=stream_cfg, train_episodes_for_overlap_check=train,
            phases=[ex.StreamPhaseSpec(name="A_train", n_episodes=n, physics_shift="nominal",
                                       decision_rule="nominal", expected_mechanism="nominal",
                                       delay=16, n_events=2)])

    source = sample(cfg.train_phase_a_episodes, 17)
    test = sample(48, 223, source.episodes)
    model = ex._train_phase_a_mqr_base(source.episodes, source.obs_dim, source.action_dim, cfg, seed=seed)
    env = ex.ContinualRobotEnvWrapper(domain=cfg.domain, obs_protocol=cfg.obs_protocol,
                                     max_steps=cfg.max_steps, substeps=cfg.substeps, goal_radius=cfg.goal_radius)
    return dict(seed=seed, recipe=recipe, config=asdict(cfg), integrity=test.integrity,
                health=probe(model, test.episodes, seed),
                closed=ex._evaluate_frozen_reference_on_episodes(env, model, test.episodes, seed=seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", default="9401,9403,9405,9407")
    parser.add_argument("--recipes", default=",".join(RECIPES))
    parser.add_argument("--suite", choices=("stream", "pushcube_partial_contact", "pushcube_state_multievent"),
                        default="stream")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run, int(seed), name, args.suite)
                for name in args.recipes.split(",") for seed in args.seeds.split(",")]
        records = [f.result() for f in jobs]
    ex._atomic_write_json(args.out, {"source_only": True, "held_out": 48, "suite": args.suite,
                                     "balanced_overrides": ex.BALANCED_BASE_KWARGS, "records": records})
