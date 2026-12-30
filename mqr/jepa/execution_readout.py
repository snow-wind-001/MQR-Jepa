"""Bounded visual readouts with physically normalized command histories.

Policy inference and command-conditional forecasting have disjoint arguments.
A whole block is proposed before actual requests may enter forecast(). Its
images are revealed only after the forecasts and controls have been submitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch

from . import execution_alignment as channel
from .compact_recording import BoundedRidge, Dictionary
from .recording_memory import Standardizer, _finite

TIMES = (5, 15, 25)
PRIMARY = "ring"


@dataclass
class Head:
    scales: tuple[Standardizer, ...]
    basis: Dictionary
    learner: BoundedRidge
    frozen: torch.Tensor

    @staticmethod
    def combine(parts: tuple, scales: tuple) -> torch.Tensor:
        return torch.cat([s.apply(x) for x,s in zip(parts,scales,strict=True)], 1) / sqrt(len(parts))

    @classmethod
    def fit(cls, parts: tuple, anchors: torch.Tensor, y: torch.Tensor) -> Head:
        scales = tuple(Standardizer.fit(x) for x in parts)
        x = cls.combine(parts,scales)
        basis = Dictionary.fit(x,anchors)
        learner = BoundedRidge(basis.features(x),y)
        return cls(scales,basis,learner,learner.coefficients())

    def issue(self, step: int, parts: tuple) -> tuple:
        phi = self.basis.features(self.combine(parts,self.scales))
        live = self.learner.submit(step,phi)["online"]
        return live, phi @ self.frozen + self.learner.center

    def probe(self, parts: tuple) -> torch.Tensor:
        if self.learner.pending is None:
            raise RuntimeError("Counterfactual supplied without a prior forecast")
        phi = self.basis.features(self.combine(parts,self.scales))
        return phi @ self.learner.coefficients()+self.learner.center

    @property
    def nbytes(self) -> int:
        return self.learner.nbytes+self.basis.nbytes+sum(
            x.numel()*x.element_size() for s in self.scales for x in (s.mean,s.scale))


@dataclass(frozen=True)
class Observation:
    past: torch.Tensor
    frames: torch.Tensor

    def __post_init__(self) -> None:
        if self.frames.shape != (len(self.past),3,192) or self.past.shape != (len(self.frames),25,2):
            raise ValueError("Three images and the last 25 requests are required")
        _finite(self.frames,self.past)

    @property
    def now(self) -> torch.Tensor:
        return self.frames[:,2]


def policy_inputs(current: torch.Tensor, goal: torch.Tensor, history: torch.Tensor) -> tuple:
    if goal.shape != current.shape or history.shape != (len(current),25,2):
        raise ValueError("One goal and history required per window")
    _finite(current,goal,history)
    return current, goal, goal-current, history[:,-5:].flatten(1), history[:,-1]


def prediction_inputs(current: torch.Tensor, trajectory: torch.Tensor, v: torch.Tensor,
                      h: int, omit: bool = False) -> tuple:
    if h not in TIMES or trajectory.shape != (len(current),5,192) or v.shape != (len(current),25,2):
        raise ValueError("Misaligned visual forecast")
    p = () if omit else (trajectory[:,h//5-1]-current,)
    return current, *p, v[:,:h].sum(1), v[:,:h].flatten(1)


def cap_commands(u: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    """Support-derived scalar bound applied to labels only, never to scoring."""
    if cap.ndim or cap <= 0 or u.shape != (len(u),25,2):
        raise ValueError("Expected 25 subsequent commands and a positive scale")
    _finite(u,cap)
    peak = u.norm(dim=-1).amax(1)
    return u*(cap/peak.clamp_min(cap))[:,None,None]


def coordinates(maps: dict, data: Observation, controls: bool) -> dict:
    if set(maps) != set(channel.HEADS):
        raise ValueError("Incomplete actuator comparison")
    past = {k:m.prepare(data.past) for k,m in maps.items()}
    if controls:
        for k in channel.HISTORY:
            shown, state = maps[PRIMARY].prepare(data.past,k)
            if not torch.equal(shown,past[PRIMARY][0]):
                raise ValueError("History intervention changed exposed context")
            past[k] = shown, state
    return past


def requests(maps: dict, past: dict, u: torch.Tensor) -> dict:
    return {k:maps[k if k in channel.HEADS else PRIMARY].transform(u,s)[0] for k,(_,s) in past.items()}


def actor_parts(data: Observation, goal: torch.Tensor, past: dict) -> dict:
    result = {k:policy_inputs(data.now,goal,past[k][0]) for k in channel.HEADS}
    result["history_only"] = result[PRIMARY]
    result["target_only"] = result["direct"]
    return result


def actor_labels(maps: dict, history: dict, u: torch.Tensor, cap: torch.Tensor) -> dict:
    labels = cap_commands(u,cap)
    values = {k:maps[k].transform(labels,history[k][1])[0].flatten(1) for k in channel.HEADS}
    return dict(values, history_only=values["direct"], target_only=values[PRIMARY])


def visual_parts(model, stats: torch.Tensor, data: Observation, past: dict, v: dict) -> tuple:
    forecasts = {k:torch.cat([channel.imagine(model,data.frames[j:j+32],past[k][0][j:j+32],
                                               given[j:j+32],stats)
                              for j in range(0,len(given),32)]) for k,given in v.items()}
    result = {}
    for h in TIMES:
        parts = {k:prediction_inputs(data.now,forecast,v[k],h) for k,forecast in forecasts.items()}
        parts["world_only"] = prediction_inputs(data.now,forecasts[PRIMARY],v["direct"],h)
        parts["commands_only"] = prediction_inputs(data.now,forecasts["direct"],v[PRIMARY],h)
        parts["no_predictor"] = prediction_inputs(data.now,forecasts[PRIMARY],v[PRIMARY],h,True)
        result[h] = parts
    return result, forecasts


class Stream:
    """One camera and one frozen JEPA. Keep fixed-size per-variant online ridge statistics."""
    @torch.no_grad()
    def __init__(self, model, stats: torch.Tensor, maps: dict, data: Observation, u: torch.Tensor,
                 seen: torch.Tensor, cap: torch.Tensor, anchors: torch.Tensor):
        if seen.shape != (len(u),5,192):
            raise ValueError("Require complete support outcomes")
        self.model, self.stats, self.cap = model, stats.clone(), cap.clone()
        past = coordinates(maps,data,False)
        x = actor_parts(data,seen[:,4],past)
        y = actor_labels(maps,past,u,self.cap)
        self.actor = {k:Head.fit(parts,anchors,y[k]) for k,parts in x.items()}
        v = requests(maps,past,u)
        inputs, self.support_rollouts = visual_parts(model,stats,data,past,v)
        self.visual = {h:{k:Head.fit(parts,anchors,seen[:,h//5-1]-data.now)
                          for k,parts in cells.items()} for h,cells in inputs.items()}
        self.stage = "ready"
        self.round = 0
        self.rows = len(u)

    @torch.no_grad()
    def issue(self, step: int, maps: dict, data: Observation, goal: torch.Tensor) -> dict:
        """No current or future operator command, visual prediction, or batch-level transform."""
        if self.stage != "ready" or self.round != step:
            raise RuntimeError("Stale suggestion or missing update")
        self.maps = maps.copy()
        self.data = Observation(data.past.clone(),data.frames.clone())
        self.past = coordinates(maps,self.data,True)
        x = actor_parts(self.data,goal,self.past)
        requests_out = {}
        for k,head in self.actor.items():
            if head.learner.rows != self.rows:
                raise RuntimeError("Unexpected support for proposal")
            fitted, frozen = head.issue(step,x[k])
            kind = {"target_only":PRIMARY, "history_only":"direct"}.get(k,k)
            def inverse(proposal: torch.Tensor, key: str) -> torch.Tensor:
                start = self.past[key][1]
                v = proposal.reshape(-1,25,2)
                raw = maps[kind].transform(v,start,inverse=True)[0]
                if (maps[kind].transform(raw,start)[0]-v).abs().amax() > 1.e-10:
                    raise ArithmeticError("Invalid inverse response")
                return raw
            requests_out[k] = inverse(fitted,kind)
            if k == PRIMARY:
                requests_out["visual_fixed"] = inverse(frozen,kind)
                for control in channel.HISTORY:
                    requests_out[control] = inverse(fitted,control)
        self.stage = "suggested"
        return requests_out

    @torch.no_grad()
    def forecast(self, step: int, u: torch.Tensor) -> tuple:
        """After issuing every proposal, consume recorded requests, without any goal argument."""
        if self.stage != "suggested" or self.round != step:
            raise RuntimeError("Operator input before proposal or multiple forecasts")
        self.given = u.detach().clone()
        v = requests(self.maps,self.past,self.given)
        inputs, rollouts = visual_parts(self.model,self.stats,self.data,self.past,v)
        guesses = {}
        for h,items in self.visual.items():
            for k,head in items.items():
                if head.learner.rows != self.rows:
                    raise RuntimeError("Unexpected support for forecast")
                live, frozen = head.issue(step,inputs[h][k])
                guesses[f"f{h}_{k}"] = live+self.data.now
                if k == PRIMARY:
                    guesses[f"f{h}_visual_fixed"] = frozen+self.data.now
                    for tag in channel.HISTORY:
                        guesses[f"f{h}_{tag}"] = head.probe(inputs[h][tag])+self.data.now
        self.stage = "predicted"
        return guesses, rollouts

    @torch.no_grad()
    def mismatch(self, step: int, permutation: torch.Tensor) -> tuple:
        if self.stage != "predicted" or self.round != step:
            raise RuntimeError("Wrong-command diagnostic requires submitted forecasts")
        if (permutation.dtype != torch.long or permutation.ndim != 1
                or not torch.equal(permutation.sort().values,torch.arange(len(self.given),device=self.given.device))):
            raise ValueError("Not a complete permutation of the current batch")
        past, state = self.past[PRIMARY]
        v = self.maps[PRIMARY].transform(self.given[permutation],state)[0]
        roll = torch.cat([channel.imagine(self.model,self.data.frames[j:j+32],past[j:j+32],
                                          v[j:j+32],self.stats) for j in range(0,len(v),32)])
        out = {f"f{h}_wrong": self.visual[h][PRIMARY].probe(
            prediction_inputs(self.data.now,roll,v,h)) + self.data.now for h in TIMES}
        self.stage = "tested"
        return out, roll

    @torch.no_grad()
    def learn(self, step: int, seen: torch.Tensor) -> None:
        if (self.stage != "tested" or self.round != step or seen.shape != (len(self.given),5,192)):
            raise RuntimeError("No complete block of matched proposals and forecasts")
        _finite(self.data.now,seen)
        labels = actor_labels(self.maps,self.past,self.given,self.cap)
        for k,head in self.actor.items():
            head.learner.reveal(step,labels[k])
        for h,items in self.visual.items():
            for head in items.values():
                head.learner.reveal(step,seen[:,h//5-1]-self.data.now)
        self.rows += len(seen)
        self.round += 1
        del self.given, self.past, self.maps, self.data
        self.stage = "ready"
