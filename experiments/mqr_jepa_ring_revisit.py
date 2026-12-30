"""Synthetic test for learning, sleeping and reusing a history-dependent dynamics ring.

This is an analytic oscillator with an intentionally available disturbance coordinate.
It isolates the ring pathway by disabling extra actuator slots for both methods.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mqr.jepa.continual_stream_v4 import _ring_version
from mqr.jepa.grow_admission import AutonomousAdmissionConfig, AutonomousMQRJEPAController
from mqr.jepa.grow_world_model import MQRJEPAGrowConfig, MQRJEPAGrowWorldModel


class _Oscillator(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # z = (horizontal displacement, alternating drive, vertical displacement, cue).
        drive = x[..., 1]
        dx = x[..., -2] + x[..., 13] * drive
        return torch.stack([dx, -2 * drive, x[..., -1], -x[..., 3]], dim=-1)


class _Controller(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Known feedback law with the same estimated disturbance as the predictor.
        return torch.stack([-0.6 * x[..., 0] - x[..., 13] * x[..., 1], -0.6 * x[..., 2]], dim=-1)


def _base(seed: int) -> MQRJEPAGrowWorldModel:
    torch.manual_seed(seed)
    cfg = MQRJEPAGrowConfig(
        obs_dim=4, action_dim=2, enc_dim=4, latent_dim=4, mem_dim=10, ring_dim=8,
        dyn_dim=4, projector_norm="none", ring_hidden_dim=16,
    )
    # Ring 0 has an identity projection onto the first eight of ten coordinates.
    # The last coordinate is initially zero. Only its value must be learned.
    model = MQRJEPAGrowWorldModel(cfg, encoder=nn.Identity(), projector=nn.Identity())
    model.predictor = _Oscillator()
    model.action_operator = _Controller()
    return model.eval()


def _step(state: np.ndarray, action: np.ndarray, strength: float) -> np.ndarray:
    nxt = state.copy()
    nxt[:3] = [state[0] + action[0] + strength * state[1], -state[1], state[2] + action[1]]
    return nxt


def _rmse(states: list[np.ndarray]) -> float:
    return float(np.sqrt((np.stack(states)[1:, :3:2] ** 2).sum(1).mean()))


def _no_feedback() -> dict:
    raise AssertionError("No expert available in this experiment")


def _episode(
    agent: AutonomousMQRJEPAController, rng: np.random.Generator, strength: float,
    cue: int, *, calibrate: bool = False, pulse_at: int | None = None,
) -> dict[str, Any]:
    state = np.array([0., rng.choice([-1., 1.]), rng.normal(0., .04), 0.], np.float32)
    prefix = np.zeros((6, 4), np.float32)
    prefix[1, -1] = 2 * cue
    prefix[-1] = state
    history = np.zeros((5, 2), np.float32)
    goal = np.zeros_like(state)
    agent.reset_episode(goal, pre_obs_seq=prefix, pre_act_seq=history)
    prev = history[-1]
    states, actions, trace = [state], [], []
    for t in range(10):
        before = agent.get_state_summary()
        active = [] if before["ephemeral_gauge_active"] else before["active_ring_ids"]
        trace.append([i for i in active if i > 0])
        prev = agent.act(state, t, prev)
        if calibrate:
            prev = rng.uniform(-.4, .4, size=2).astype(np.float32)
        active_drive = pulse_at is None or t == pulse_at
        nxt = _step(state, prev, strength * cue if active_drive else 0.)
        agent.observe_transition(state, prev, nxt, {"step": t})
        states.append(nxt)
        actions.append(prev)
        state = nxt
    nav = np.stack(states)
    if calibrate:
        return dict(nav_obs=nav, nav_actions=np.stack(actions), obs_seq=prefix,
                    hist_actions=history, goal_obs=goal)
    if pulse_at is not None:
        # No episode-end feedback or update. Count actual actions under a false wake.
        return dict(pulse_at=pulse_at, cue=cue, active=trace, rmse=_rmse(states),
                    false_wake=any(trace), misroute_steps=sum(map(bool, trace)))

    # Evaluation only, before any update. Replay the same activation schedule with
    # the learned ring disabled. Slot 0 is the only remaining path in this fixture.
    used = {rid for step in trace for rid in step}
    versions = {rid: _ring_version(agent, rid) for rid in used}
    off = None
    if used:
        policy = agent.model.make_live_closed_loop_policy(
            goal, pre_obs_seq=prefix, pre_act_seq=history,
            active_ring_mask=[i == 0 for i in range(agent.model.n_rings)])
        shadow, prev = [states[0]], history[-1]
        for t in range(10):
            prev = policy(shadow[-1], t, prev)
            shadow.append(_step(shadow[-1], prev, strength * cue))
        off = _rmse(shadow)
    error = _rmse(states)
    diag = agent.observe_episode_end(
        nav[:-1], np.stack(actions), nav[1:], goal_obs=goal, pre_obs_seq=prefix, pre_act_seq=history,
        success=error < .15, final_dist=error, feedback_oracle=_no_feedback,
    )
    return dict(rmse=error, active=trace, versions=versions, operation=diag["last_operation"],
                n_rings=agent.model.n_rings, nominal_replay_rmse=off)


def run(seed: int, persistent: bool, grow: bool, fixed_bank: bool = False,
        early_route_votes: bool = False) -> dict[str, Any]:
    """Alternate disturbance / calm / revisit, with the schedule hidden from the controller."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    cfg = AutonomousAdmissionConfig(
        seed=seed, enable_self_supervised_growth=True, allow_behavior_feedback=False,
        strict_prediction=True, persistent_routing=persistent and not fixed_bank, allow_ring_growth=grow,
        min_switch_step=0 if early_route_votes and not fixed_bank else 2,
        max_dynamics_slots=1,
    )
    agent = AutonomousMQRJEPAController(_base(seed), cfg)
    calibration = [_episode(agent, rng, 0., (-1)**i, calibrate=True) for i in range(6)]
    agent.calibrate_nominal(calibration)
    episodes = []
    frozen = {}
    for i in range(30):
        if fixed_bank and i == 14:
            # Identical original-router training prefix. Compare identifiers and weights
            # across runs below. Neither branch may fit additional slots or emergency gauges.
            agent._cancel_prediction("fixed_bank")
            agent.cfg.allow_ring_growth = False
            agent.cfg.enable_ephemeral_mid_gauge = False
            agent.cfg.persistent_routing = persistent
            agent.cfg.min_switch_step = 0 if early_route_votes else 2
            frozen = {rid: _ring_version(agent, rid) for rid in range(agent.model.n_rings)}
        row = _episode(agent, rng, 0. if 14 <= i < 22 else .35, (-1)**i)
        if frozen and frozen != {rid: _ring_version(agent, rid) for rid in range(agent.model.n_rings)}:
            raise RuntimeError("Fixed routing control changed its bank")
        episodes.append(row)
    seen = {(i, v) for r in episodes[:14] for i, v in r["versions"].items()}
    slept = {(i, v) for i, v in seen if any(i not in r["versions"] for r in episodes[14:22])}
    reuse_steps = sum(any((i, r["versions"][i]) in slept for i in step)
                      for r in episodes[22:] for step in r["active"])
    pulses = []
    if fixed_bank:
        # Independent rollout-only probes after the main evaluation. The controller
        # sees neither the perturbation time nor its duration. -1 is a clean control.
        for t in range(-1, 9):
            for cue in (1, -1):
                agent.reset_episode_prior(0)
                pulses.append(_episode(agent, rng, .35, cue, pulse_at=t))
    return dict(seed=seed, persistent=persistent, growth=grow, episodes=episodes, frozen_bank=frozen,
                early_route_votes=early_route_votes, pulse_probes=pulses,
                reuse_steps=reuse_steps, revisit_steps=80,
                calm_misroute_steps=sum(bool(step) for r in episodes[14:22] for step in r["active"]),
                revisit_rmse=float(np.mean([r["rmse"] for r in episodes[22:]])),
                trials=[r for r in agent.decision_log if r.get("stage") == "prediction_only_ring"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", default="9401,9403,9405,9407")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fixed-bank", action="store_true", help="Isolate routing after identical learned prefixes")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        modes = [(persistent, early) for persistent in (False, True)
                 for early in ((False, True) if args.fixed_bank else (False,))]
        jobs = [pool.submit(run, int(seed), persistent, grow, args.fixed_bank, early)
                for seed in args.seeds.split(",") for persistent, early in modes
                for grow in ((True,) if args.fixed_bank else (False, True))]
        results = [job.result() for job in jobs]
    if args.fixed_bank:
        for r in results:
            old = next(x for x in results if x["seed"] == r["seed"] and not x["persistent"])
            if old["frozen_bank"] != r["frozen_bank"] or old["episodes"][:14] != r["episodes"][:14]:
                raise RuntimeError("Routing comparison requires matching pre-change histories and parameters")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"synthetic": True, "records": results}, allow_nan=False, indent=2) + "\n")
