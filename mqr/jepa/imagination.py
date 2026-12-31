"""Bidirectional LeWM rollouts with action-conditioned harmonic state.

Every imagined candidate keeps a private phase state. LeWM's clean-code
prediction corrects that state by a norm-preserving rotation, then receives
the decoded posterior as an input to its next causal step.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from . import erasure_memory as mem


HORIZON = 5
MODES = ("jepa", "ring_only", "coupled", "no_phase", "one_way",
         "parallel", "add", "gru", "integral")
LEARNED = ("coupled", "one_way", "parallel", "add", "gru", "integral")


def prior_name(mode: str) -> str:
    if mode not in MODES:
        raise ValueError("Unknown state transport")
    return mode if mode in mem.ARMS else "ring"


class Start(NamedTuple):
    """A visual code [B,192] and the observer state [B,128] of the same instant."""
    code: torch.Tensor
    memory: torch.Tensor


class Pair(NamedTuple):
    """LeWM step and independently decoded motion prior, before correction."""
    world: torch.Tensor
    latent: torch.Tensor
    memory: torch.Tensor
    position: torch.Tensor
    residual: torch.Tensor


class Forecast(NamedTuple):
    """Five posterior predictions and the common per-horizon coefficients."""
    code: torch.Tensor
    memory: torch.Tensor
    gains: torch.Tensor


def coefficient(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Box-constrained no-intercept scalar least squares, shared over all rows."""
    if x.shape != y.shape or x.ndim != 2 or not x.numel():
        raise ValueError("Aligned nonempty training residuals required")
    a, b = x.double(), y.double()
    energy = (a*a).sum()
    safe = torch.where(energy>0,energy,torch.ones_like(energy))
    return ((a*b).sum()/safe).clamp(0.,1.).to(x.dtype)


def rotate(prior: Pair, net: mem.Observer, scale: torch.Tensor) -> torch.Tensor:
    """The extra observation correction always preserves the prior norm."""
    return mem.turn(prior.memory, mem.angles(scale * prior.residual, net.frequency))


class Coupled(nn.Module):
    """Keep all hidden target access outside the public candidate rollout."""

    def __init__(self, world: nn.Module, chart: mem.Coordinates, net: mem.Observer,
                 stats: torch.Tensor, mode: str):
        super().__init__()
        if net.arm != prior_name(mode) or stats.shape != (2, 2):
            raise ValueError("Incorrect dynamics or action scale")
        self.world, self.chart, self.net = world, chart, net
        self.mode = mode
        self.register_buffer("stats", stats.clone())
        self.eval()
        if any(p.requires_grad for p in self.parameters()):
            raise ValueError("This adapter is calibrated on fixed weights")

    def anchors(self, z: torch.Tensor) -> Start:
        """Direct initialization for an observed frame [B,192]."""
        return Start(z, self.net.lift(self.chart(z)))

    def pair(self, world: torch.Tensor, h: torch.Tensor, control: torch.Tensor) -> Pair:
        prior = self.net.advance(h, control)
        decoded = self.net.decoder(prior)
        coord = self.chart(decoded)
        delta = (self.chart(world) - coord).clamp(-.125,.125)
        return Pair(world, decoded, prior, coord, delta)

    def _unroll(self, start: Start, commands: torch.Tensor, weights: torch.Tensor | None,
                labels: torch.Tensor | None) -> Forecast:
        z, h = start
        n = len(z)
        if (not n or z.shape != (n, mem.VISUAL) or h.shape != (n, mem.DIM)
                or commands.shape != (n,HORIZON,10)):
            raise ValueError("One image, state and five 5x2 action blocks required per candidate")
        fit = labels is not None
        if fit and (self.mode not in LEARNED or weights is not None
                    or labels.shape != (n,HORIZON,mem.VISUAL)):
            raise ValueError("Only registered training variants can fit coefficients")
        if not fit and (weights is None or weights.shape != (HORIZON, 2)):
            raise ValueError("A frozen 5x2 calibration is required")
        memory, gains, visual = [], [], [z]
        raw = mem.raw_controls(commands.reshape(n,HORIZON,5,2), self.stats)
        act = self.world.action_encoder(commands) if self.mode != "ring_only" else None
        for t in range(HORIZON):
            if self.mode != "ring_only":
                tokens = torch.stack(visual[-3:],1)
                w = self.world.predict(tokens,act[:,max(0,t-2):t+1])[:,-1]
            if self.mode == "jepa":
                # Matched initial image, identical three-token LeWM recurrence.
                z, row = w, torch.stack((z.new_zeros(()),z.new_ones(())))
            elif self.mode == "ring_only":
                h = self.net.advance(h, raw[:,t])
                z, row = self.net.decoder(h), z.new_zeros(2)
            else:
                both = self.pair(w, h, raw[:,t])
                if self.mode in ("one_way","no_phase"):
                    a = z.new_zeros(())
                elif fit:
                    a = coefficient(both.residual, self.chart(labels[:,t])-both.position)
                else:
                    a = weights[t,0]
                h = rotate(both,self.net,a)
                prop = self.net.decoder(h)
                update = both.world - prop
                c = coefficient(update, labels[:,t]-prop) if fit else weights[t,1]
                z, row = prop + c * update, torch.stack((a,c))
            visual.append(z)
            gains.append(row)
            memory.append(h)
        return Forecast(torch.stack(visual[1:],1),torch.stack(memory,1),torch.stack(gains))

    @torch.no_grad()
    def calibrate(self, start: Start, commands: torch.Tensor, clean: torch.Tensor) -> Forecast:
        """Fit ten corpus-level coefficients, never a per-candidate oracle."""
        return self._unroll(start, commands, None, clean)

    def forward(self, start: Start, commands: torch.Tensor, gains: torch.Tensor) -> Forecast:
        """Predict without labels or goal images."""
        return self._unroll(start, commands, gains, None)


class Objective(nn.Module):
    """Public LeWM terminal cost with feedback inside candidate imagination.

    The holder is for one current observation. Vectorized hypotheses do not
    update the holder or one another. It is also safe to capture in a CUDA graph.
    """

    def __init__(self, predictor: Coupled, gains: torch.Tensor) -> None:
        super().__init__()
        if (gains.shape != (HORIZON,2) or not torch.isfinite(gains).all()
                or not ((gains>=0)&(gains<=1)).all()):
            raise ValueError("A bounded, fixed calibration is required")
        self.predictor = predictor
        self.register_buffer("gains", gains.detach().clone())
        self.register_buffer("memory", gains.new_zeros((1,mem.DIM)))
        self.eval()

    @torch.no_grad()
    def set_memory(self, h: torch.Tensor) -> None:
        if h.shape != (mem.DIM,) or h.device!=self.memory.device or h.dtype!=self.memory.dtype:
            raise ValueError("One matched state required before each real decision")
        self.memory[0].copy_(h)

    def get_cost(self, info: dict, actions: torch.Tensor) -> torch.Tensor:
        if (actions.ndim!=4 or actions.shape[0]!=1 or actions.shape[2:]!=(HORIZON,10)
                or info["emb"].shape!=(1,actions.size(1),1,mem.VISUAL)):
            raise ValueError("Single origin with vectorized candidates required")
        state = Start(info["emb"][0,:,0], self.memory.expand(actions.size(1),-1))
        z = self.predictor(state, actions[0], self.gains).code[:,-1]
        target = info["goal_emb"][0,:,-1].detach()
        return (z-target).square().sum(-1, keepdim=False)[None]
