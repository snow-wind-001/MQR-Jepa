"""Add candidate-local visual predictions to the released LeWM PushT score.

The upstream solver owns every draw and refit. This layer only observes the
codes already computed by LeWM. Its sole feedback is a previously completed
25-step plan from the same surviving slot.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from . import scene_content as reader, scene_motion as sm
from .scene_reader import VisibleHead


@dataclass(frozen=True)
class Rule:
    """Which readouts have cleared the validation gate, and which memory to evaluate."""
    name: str
    variant: str
    mode: str
    pose: bool
    code: bool
    online: bool


def recipes(gates: dict[str, bool]) -> dict[str, Rule]:
    if (set(gates) != {"reader", "pose", "code", "online"}
            or not all(type(v) is bool for v in gates.values())
            or not gates["reader"] or not (gates["pose"] or gates["code"])):
        raise ValueError("No independently qualified visual readout")
    pose, code = gates["pose"], gates["code"]
    learn = code and gates["online"]
    rules = {}
    for name in ("ring", "last", "gru", "plane", "sum", "path", "current", "swap"):
        kind = name if name in sm.VARIANTS else "ring"
        mode = "keep" if name in sm.VARIANTS else name
        rules[name] = Rule(name, kind, mode, pose, code, learn)
    rules["pusher"] = Rule("pusher", "ring", "keep", False, False, False)
    if learn:
        rules["offline"] = Rule("offline", "ring", "keep", pose, code, False)
    if pose and code:
        rules["pose_only"] = Rule("pose_only", "ring", "keep", True, False, False)
        rules["code_only"] = Rule("code_only", "ring", "keep", False, True, learn)
    return rules


class View(NamedTuple):
    """Two measured image poses, an earlier command and optional same-episode update."""
    current: torch.Tensor          # [1,2,9]
    goal: torch.Tensor             # [1,2,9]
    previous: torch.Tensor         # [1,2]
    feedback: sm.Feedback | None  # [1,...]


class Evaluation(NamedTuple):
    scores: torch.Tensor
    output: sm.Forecast | None
    geometry: torch.Tensor
    revised: torch.Tensor


def requests(actions: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Convert [N,5,10] to physical requests [N,25,2] with the scaler's float rounding."""
    if actions.shape != (len(actions), 5, 10) or scale.shape != (2, 2):
        raise ValueError("Requires 25 commands with two axes")
    y = actions.reshape(-1, 25, 2)
    return ((y.double()*scale[1]).float().double()+scale[0]).float().double()


def pose_error(view: View, commands: torch.Tensor, motion: sm.Motion, pose: torch.Tensor | None) -> torch.Tensor:
    """Normalized terminal error in image coordinates, using no physical target."""
    p = view.current[0, 0, :2]+commands.sum(1)*motion.slope
    p = p+(view.previous-commands[:, -1])*motion.boundary
    error = (p-view.goal[0, 0, :2]).square().sum(1)/(8.75**2)
    if pose is not None:
        goal, _ = sm.od.target(view.current, view.goal[:, None])
        y = goal[:, 0]
        shift = (pose[:, :2]-y[:, :2]).double()*16.
        identity = y.new_tensor([1., 0.])
        dot = ((pose[:, 2:]+identity)*(y[:, 2:]+identity)).sum(-1)
        error = error + shift.square().sum(-1)/(8.75**2) + (1.-dot.clamp(-1., 1.))/(1.-math.cos(math.pi/9.))
    return error.to(torch.float32)


def score(net: sm.ScenePredictor | None, view: View, rule: Rule, motion: sm.Motion,
          commands: torch.Tensor, path: torch.Tensor, goal: torch.Tensor,
          raw: torch.Tensor) -> Evaluation:
    """Score one independent observation and N candidate sequences with no population reductions."""
    n = len(commands)
    if (not n or path.shape != (n, 6, 192) or goal.shape != (1, 192)
            or commands.shape != (n, 25, 2) or raw.shape != (n,) or view.current.shape != (1, 2, 9)
            or view.goal.shape != (1, 2, 9) or view.previous.shape != (1, 2)):
        raise ValueError("Invalid single-slot candidate layout")
    output, revised = None, raw
    if rule.name != "pusher":
        if net is None or net.variant != rule.variant:
            raise ValueError("Mismatched scene predictor")
        x = sm.candidate(path[:, 0], view.current.expand(n, -1, -1), view.previous.expand(n, -1),
                         commands, path[:, 1:], motion)
        output = net(x, rule.mode)
        if rule.code:
            z = output.codes
            if rule.online and view.feedback is not None:
                f = sm.Feedback(*(v.expand(n, -1) for v in view.feedback))
                z = sm.apply(f, x.start, output, "joint")
            revised = (z[:, -1]-goal).square().sum(1)
    costs = .8*raw+.2*revised if rule.code else raw
    if rule.pose or rule.name == "pusher":
        geometry = pose_error(view, commands, motion, output.pose[:, -1] if rule.pose else None)
        costs = costs*(1.+geometry.clamp(0., 25.)).pow(.125)
    else:
        geometry = torch.zeros_like(raw)
    return Evaluation(costs, output, geometry, revised)


class Evidence(NamedTuple):
    """Own the original elite mean forecast, without an observation of its outcome yet."""
    start: torch.Tensor
    codes: torch.Tensor
    memory: torch.Tensor

    def receive(self, measured: torch.Tensor) -> sm.Feedback:
        if measured.shape != (1, 192):
            raise ValueError("One measured endpoint required")
        return sm.Feedback(self.codes-self.start, self.memory.clone(), measured-self.codes)


class SceneCost(nn.Module):
    """Adapter for the native CEMSolver, expecting one active slot and 30 rounds.

    Call begin with the active environment indices for each of two solves.
    Only that slot's stored record may be read while replanning.
    """

    def __init__(self, world: nn.Module, net: sm.ScenePredictor | None, rule: Rule,
                 reader_head: reader.Map | VisibleHead,
                 motion: sm.Motion, scale: np.ndarray, *, diagnostics: bool = False) -> None:
        super().__init__()
        if scale.shape != (2, 2) or not np.isfinite(scale).all() or (scale[1] <= 0.).any():
            raise ValueError("Invalid physical calibration")
        if world.training or (net is not None and net.training):
            raise ValueError("Evaluation mode required")
        self.world, self.net, self.rule, self.head = world, net, rule, reader_head
        self.motion, self.diagnostics = motion, diagnostics
        self.register_buffer("scale", torch.tensor(scale, device=next(world.parameters()).device,
                                                   dtype=torch.float64))
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.stage = -1
        self.order: list[int] = []
        self.index = 0
        self.past: dict[int, Evidence] = {}
        self.records: list[np.ndarray] = []
        self.traces: list[dict] = []
        self.view: View | None = None
        self.snapshot = None

    def begin(self, ids: np.ndarray, previous: np.ndarray) -> None:
        if (self.stage >= 1 or self.index != len(self.order) or self.count % 30
                or ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
                or not np.array_equal(ids, np.unique(ids)) or ids[0] < 0
                or previous.shape != (len(ids), 2) or not np.isfinite(previous).all()):
            raise ValueError("Invalid synchronized solve or incomplete previous round")
        if self.stage < 0:
            if np.any(previous) or not np.array_equal(ids, np.arange(len(ids))):
                raise ValueError("A new episode has no issued action history")
        elif not set(ids).issubset(self.order):
            raise ValueError("Unknown environment slot")
        self.stage += 1
        self.order, self.index = ids.tolist(), 0
        self.previous = torch.tensor(previous, device=self.scale.device, dtype=torch.float64)

    def physical(self, x: torch.Tensor) -> torch.Tensor:
        """Optimization is in the original standardized action coordinates."""
        return x

    def _open(self, info: dict, action: torch.Tensor, slot: int) -> torch.Tensor:
        if "emb" in info or "goal_emb" in info:
            raise ValueError("Expected two new upstream encodings")
        tokens = []

        def collect(_, args, result):
            x = result.last_hidden_state
            if x.shape != (1, 257, 192):
                raise ValueError("Changed ViT layout")
            tokens.append(x[0, 1:].half().detach().clone())

        handle = self.world.encoder.register_forward_hook(collect)
        try:
            raw = self.world.get_cost(info, action)
        finally:
            handle.remove()
        if len(tokens) != 2:
            raise RuntimeError("Changed upstream image count")
        # Released get_cost encodes goal first, then the current frame.
        features = torch.stack(tokens).cpu().numpy()
        pose = (self.head.decode(features) if isinstance(self.head, VisibleHead)
                else reader.decode(features, self.head))
        image = sm.as_image(torch.as_tensor(pose.values, device=action.device),
                            torch.as_tensor(pose.valid, device=action.device))
        self.snapshot = features if self.diagnostics else None
        if not pose.valid.all():
            self.view = None
        else:
            measured = info["predicted_emb"][0, :1, 0]
            update = self.past[slot].receive(measured) if slot in self.past and self.rule.online else None
            self.view = View(image[1:], image[:1], self.previous[self.index:self.index+1], update)
        return raw

    def get_cost(self, info: dict, candidates: torch.Tensor) -> torch.Tensor:
        if candidates.shape != (1, 300, 5, 10) or self.index >= len(self.order):
            raise ValueError("Expected a scheduled single-slot solve")
        slot = self.order[self.index]
        raw = (self._open(info, candidates, slot) if not self.count % 30
               else self.world.get_cost(info, candidates))
        path = info["predicted_emb"][0]
        goal = info["goal_emb"][0]
        if self.view is None:
            result = Evaluation(raw[0], None, torch.zeros_like(raw[0]), raw[0])
        else:
            result = score(self.net, self.view, self.rule, self.motion, requests(candidates[0], self.scale),
                           path, goal, raw[0])
        self.count += 1
        if not self.count % 30:
            idx = result.scores.topk(30, largest=False).indices
            self.records.append(torch.cat((goal, path[idx].mean(0)), 0).detach().cpu().numpy())
            if self.stage == 0 and result.output is not None and self.rule.online:
                self.past[slot] = Evidence(*(v[idx].mean(0, keepdim=True).detach().clone() for v in
                    (path[:, 0], result.output.codes[:, -1], result.output.memory[:, -1])))
            if self.diagnostics:
                self.traces.append(dict(features=self.snapshot, path=path.detach().cpu().numpy(),
                                        goal=goal.detach().cpu().numpy(), commands=candidates[0].detach().cpu().numpy(),
                                        raw=raw[0].detach().cpu().numpy(), scores=result.scores.detach().cpu().numpy(),
                                        geometry=result.geometry.detach().cpu().numpy(),
                                        revised=result.revised.detach().cpu().numpy(), elites=idx.cpu().numpy(),
                                        slot=np.int64(slot), stage=np.int64(self.stage), ok=np.bool_(self.view is not None)))
            self.index += 1
            self.view = self.snapshot = None
        return result.scores[None]
