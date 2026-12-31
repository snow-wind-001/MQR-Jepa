"""Online two-plan controller for the released visual LeWM Reacher benchmark.

The goal is passed to the upstream CEM, never to the momentum observer.
The first plan is unchanged. Only surviving rows may use the 25 commands
they actually issued to adjust the first five requests of the second plan.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import torch
from torch import nn

from . import coast_observer as inertia


class ElitePlan(NamedTuple):
    """[B,5,192] start and four intermediate predictions, [B,5,10] commands."""
    trajectory: torch.Tensor
    commands: torch.Tensor


class EliteRecorder(nn.Module):
    """Observe the last of 30 CEM rounds without changing the score or sampling."""

    def __init__(self, world: nn.Module):
        super().__init__()
        self.world = world
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self._plans: list[ElitePlan] = []

    def get_cost(self, info: dict, candidates: torch.Tensor) -> torch.Tensor:
        if candidates.shape != (1, 300, 5, 10):
            raise ValueError("Requires the LeWM Reacher single-slot CEM configuration")
        costs = self.world.get_cost(info, candidates)
        self.calls += 1
        if self.calls % 30 == 0:
            selected = costs.topk(30, largest=False, dim=1).indices
            z = info["predicted_emb"][0, selected[0]]
            if z.shape != (30, 6, 192):
                raise ValueError("Unexpected LeWM trajectory length")
            path = z.mean(0)[:5].detach().clone()
            u = candidates[0, selected[0]].mean(0).detach()
            self._plans.append(ElitePlan(path, u))
        return costs

    def take(self, count: int) -> ElitePlan:
        if self.calls % 30 or count < 1 or len(self._plans) != count:
            raise RuntimeError("Planning and active slot counts disagree")
        plans = ElitePlan(*(torch.stack(x) for x in zip(*self._plans, strict=True)))
        self._plans.clear()
        return plans


def impulse(first: ElitePlan, actions: np.ndarray, start: tuple[np.ndarray, np.ndarray],
            end: tuple[np.ndarray, np.ndarray], measured: torch.Tensor) -> np.ndarray:
    """Compute a bounded command-offset estimate from two camera measurements.

    The returned impulse is in summed command units. The norm bound is
    applied at each actual dispatch in corrected(), after division by five.
    """
    n = len(actions)
    if (not n or actions.shape != (n, 25, 2) or actions.dtype != np.float32
            or first.trajectory.shape != (n, 5, 192) or first.commands.shape != (n, 5, 10)
            or measured.shape != (n, 192) or any(a.shape != (n,) for a in (*start, *end))
            or start[1].dtype != bool or end[1].dtype != bool or not np.isfinite(actions).all()):
        raise ValueError("Requires 25 real commands and two measurements per live slot")
    bend = torch.as_tensor(np.stack((start[0], end[0]), 1), device=measured.device, dtype=torch.float64)
    forecast = torch.cat((first.trajectory[:, 1:], measured[:, None]), 1)
    path = inertia.Path(first.trajectory[:, 0], forecast, first.commands)
    knots = inertia.smooth(path, measured, bend, "ring")
    u = torch.as_tensor(actions, device=knots.device)
    state = inertia.propagate(knots, u.new_zeros(n, 5, 2), u, "ring")
    if not torch.isfinite(state.full).all() or state.energy_error.max() >= 1.e-12:
        raise RuntimeError("Nonfinite estimate or invalid rotation")
    return np.where((start[1] & end[1])[:, None], state.full.detach().cpu().numpy(), 0.)


def corrected(action: np.ndarray, equivalent: np.ndarray) -> np.ndarray:
    """Modify one [B,2] dispatch with the same bound as coast.cancel_impulse."""
    if (action.shape != (len(action), 2) or equivalent.shape != action.shape
            or action.dtype != np.float32 or not np.isfinite(action).all()
            or not np.isfinite(equivalent).all()):
        raise ValueError("Expected live finite motor pairs and a matched impulse")
    delta = equivalent.astype(float)*(-1./5.)
    delta /= np.maximum(1., np.hypot(*delta.T)[:, None]/.12)
    return (action.astype(float)+delta).astype(np.float32)


class MomentumPolicy:
    """Wrap a native WorldModelPolicy with episode-local, fixed-size memory.

    Call set_env for each synchronous evaluation batch. This adapter rejects
    mid-batch episode resets because the original 50-step protocol has none.
    """

    def __init__(self, policy: Any, recorder: EliteRecorder) -> None:
        self.policy = policy
        self.recorder = recorder
        self.env = None
        self.type = "world_model"

    @classmethod
    def create(cls, model: nn.Module, scaler: Any, image_transform: Any, *, seed: int,
               device: str = "cuda:0") -> MomentumPolicy:
        """Use the original policy and solver from the optional stable-worldmodel package."""
        from stable_worldmodel.policy import PlanConfig, WorldModelPolicy
        from stable_worldmodel.solver.cem import CEMSolver

        recorder = EliteRecorder(model)
        solver = CEMSolver(model=recorder, batch_size=1, num_samples=300, var_scale=1.,
                           n_steps=30, topk=30, device=device, seed=seed)
        config = PlanConfig(horizon=5, receding_horizon=5, action_block=5)
        policy = WorldModelPolicy(solver=solver, config=config, process={"action": scaler},
                                  transform={"pixels": image_transform, "goal": image_transform})
        return cls(policy, recorder)

    def set_env(self, env: Any) -> None:
        self.env = env
        self.policy.set_env(env)
        self.recorder.reset()
        self.t = 0
        self.history = np.zeros((env.num_envs, 25, 2), np.float32)
        self.equivalent = np.zeros((env.num_envs, 2))
        self.live = np.ones(env.num_envs, bool)
        self._first: ElitePlan | None = None
        self._bend: tuple[np.ndarray, np.ndarray] | None = None

    @torch.inference_mode()
    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
        if self.env is None or self.t >= 50:
            raise RuntimeError("Begin each new evaluation batch with set_env")
        n = len(self.live)
        obs = {k: info_dict[k] for k in ("terminated", "_needs_flush") if k in info_dict}
        active = ~np.asarray(obs.get("terminated", np.zeros(n, bool)), dtype=bool).reshape(n)
        if (self.t and np.any(obs.get("_needs_flush", False))) or (active & ~self.live).any():
            raise RuntimeError("Unexpected reset during a paired evaluation")
        self.live = active
        ids = np.flatnonzero(active)
        if not len(ids) or (not self.t and len(ids) != n):
            raise RuntimeError("Invalid active population for a synchronized evaluation")
        if self.t in (0, 25):
            obs.update(pixels=info_dict["pixels"], goal=info_dict["goal"],
                       action=np.zeros((n, 1, 2), np.float32))
        before = self.recorder.calls
        action = self.policy.get_action(obs)
        rounds = self.recorder.calls-before
        if rounds != (30*len(ids) if self.t in (0, 25) else 0):
            raise RuntimeError("Unexpected number of LeWM planning calls")
        if self.t == 0:
            self._first = self.recorder.take(n)
            self._bend = inertia.extent(obs["pixels"][:, -1])
        elif self.t == 25:
            current = self.recorder.take(len(ids))
            if self._first is None or self._bend is None:
                raise RuntimeError("Missing first decision")
            first = ElitePlan(*(x[ids] for x in self._first))
            start = (self._bend[0][ids], self._bend[1][ids])
            end = inertia.extent(obs["pixels"][ids, -1])
            self.equivalent[ids] = impulse(first, self.history[ids], start, end, current.trajectory[:, 0])
            self._first = self._bend = None
        if self.t < 25:
            self.history[ids, self.t] = action[ids]
        elif self.t < 30:
            action = action.copy()
            action[ids] = corrected(action[ids], self.equivalent[ids])
        self.t += 1
        return action
