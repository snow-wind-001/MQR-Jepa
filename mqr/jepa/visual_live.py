"""Compact LeWM Reacher policy with a two-image, executed-command observer."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import torch
from torch import nn

from . import visual_port as vp
from .lewm_reacher import ElitePlan, EliteRecorder, corrected


class VisualResponse(nn.Module):
    """Keep only the learned spectral map, its normalization, and the causal estimation rule."""

    def __init__(self, observer: vp.Observer) -> None:
        super().__init__()
        if observer.kind != "ring":
            raise ValueError("This policy deploys the fitted main observer")
        self.spectrum = deepcopy(observer.spectrum)
        self.register_buffer("center", observer.center.detach().clone())
        self.register_buffer("rms", observer.rms.detach().clone())
        self.requires_grad_(False).eval()

    @property
    def nbytes(self) -> int:
        """Storage of learned weights, bias and persistent normalization in the inference dtype."""
        return sum(t.numel()*t.element_size() for t in self.state_dict().values())

    @torch.inference_mode()
    def forward(self, history: vp.History) -> torch.Tensor:
        """Return the unbounded estimated impulse [B,2] before dispatch correction."""
        x = vp.features(history)
        frames = torch.cat((x.forecast, x.measured[:, None]), 1)
        p = self.spectrum((frames-self.center)/self.rms)
        revised = p[:, :4]+(p[:, 5:6]-p[:, 4:5])*x.beta[..., None]
        state = vp.propagate(torch.cat((revised, p[:, 5:6]), 1), x.issued, "ring")
        if not state.isfinite().all():
            raise ValueError("Invalid visual response")
        return state


class FullRecorder(EliteRecorder):
    """Retain [start,5 forecasts] from each final elite set, without a new model call."""

    def get_cost(self, info: dict, candidates: torch.Tensor) -> torch.Tensor:
        if candidates.shape != (1, 300, 5, 10):
            raise ValueError("Requires 300 candidates, five blocks and two motors")
        score = self.world.get_cost(info, candidates)
        self.calls += 1
        if self.calls % 30 == 0:
            idx = score[0].topk(30, largest=False).indices
            z = info["predicted_emb"][0, idx]
            if z.shape != (30, 6, 192):
                raise ValueError("Missing forecast or unexpected embedding dimension")
            self._plans.append(ElitePlan(z.mean(0).detach(), candidates[0, idx].mean(0).detach()))
        return score


class LearnedMomentumPolicy:
    """Issue only live commands. Each batch must start with set_env and run for up to 50 steps.

    Set the observer to None to measure the original policy with identical observation capture.
    A camera pair is visible to the upstream planner only on steps zero and 25. The observer
    never receives the target, the second queue, intermediate frames or any physical state.
    """

    def __init__(self, policy: Any, recorder: FullRecorder, observer: VisualResponse | None) -> None:
        self.policy, self.recorder, self.observer = policy, recorder, observer
        self.type = "world_model"
        self.t = -1
        self._first: torch.Tensor | None = None

    @classmethod
    def create(cls, world: nn.Module, scaler: Any, transform: Any, observer: VisualResponse | None, *,
               seed: int, device: str = "cuda:0") -> LearnedMomentumPolicy:
        """Use the unchanged stable-worldmodel CEMSolver and WorldModelPolicy."""
        from stable_worldmodel.policy import PlanConfig, WorldModelPolicy
        from stable_worldmodel.solver.cem import CEMSolver
        recorder = FullRecorder(world)
        solver = CEMSolver(model=recorder, batch_size=1, num_samples=300, var_scale=1.,
                           n_steps=30, topk=30, device=device, seed=seed)
        policy = WorldModelPolicy(solver=solver, config=PlanConfig(horizon=5, receding_horizon=5, action_block=5),
                                  process={"action": scaler}, transform={"pixels": transform, "goal": transform})
        return cls(policy, recorder, observer)

    def set_env(self, env: Any) -> None:
        self.env = env
        self.policy.set_env(env)
        self.recorder.reset()
        self._first = None
        self.t = 0
        self.live = np.ones(env.num_envs, dtype=bool)
        self.history = np.zeros((env.num_envs, 25, 2), np.float32)
        self.equivalent = np.zeros((env.num_envs, 2), np.float64)

    @property
    def state_bytes(self) -> int:
        """Numeric episode buffers, excluding model, solver, temporary arrays and object overhead."""
        if self.t < 0:
            return 0
        codes = 0 if self._first is None else self._first.element_size()*self._first.numel()
        return codes+self.live.nbytes+self.history.nbytes+self.equivalent.nbytes

    @torch.inference_mode()
    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
        if not 0 <= self.t < 50:
            raise RuntimeError("A new evaluation batch requires set_env")
        n = len(self.live)
        exposed = {k: info_dict[k] for k in ("terminated", "_needs_flush") if k in info_dict}
        active = ~np.asarray(exposed.get("terminated", np.zeros(n, bool)), dtype=bool).reshape(n)
        if ((self.t and np.any(exposed.get("_needs_flush", False))) or (active & ~self.live).any()
                or not active.any() or (not self.t and not active.all())):
            raise RuntimeError("Unexpected reset or active population")
        self.live = active
        ids = np.flatnonzero(active)
        solving = self.t in (0, 25)
        if solving:
            exposed.update(pixels=info_dict["pixels"], goal=info_dict["goal"], action=np.zeros((n, 1, 2), "f"))
        begin = self.recorder.calls
        request = self.policy.get_action(exposed)
        if self.recorder.calls-begin != (30*len(ids) if solving else 0):
            raise RuntimeError("Planner call count changed")
        if request.shape != (n, 2) or request.dtype != np.float32 or not np.isfinite(request[ids]).all():
            raise ValueError("Expected finite FP32 motor requests on live slots")
        if solving:
            planned = self.recorder.take(len(ids))
            if self.t == 0:
                self._first = planned.trajectory
            else:
                if self._first is None:
                    raise RuntimeError("Missing first-stage observations")
                if self.observer is not None:
                    path = self._first[ids]
                    u = torch.tensor(self.history[ids], dtype=path.dtype, device=path.device)
                    h = vp.History(path[:, 0], planned.trajectory[:, 0], path[:, 1:], u)
                    self.equivalent[ids] = self.observer(h).cpu().numpy()
                self._first = None
        if self.t < 25:
            self.history[ids, self.t] = request[ids]
        elif self.t < 30 and self.observer is not None:
            request = request.copy()
            request[ids] = corrected(request[ids], self.equivalent[ids])
        self.t += 1
        return request
