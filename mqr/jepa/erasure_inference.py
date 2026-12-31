"""Causal counterfactual observers for a point erased from the TwoRoom camera."""
from __future__ import annotations

from typing import NamedTuple

import torch

from . import erasure_memory as mem
from . import erasure_window as short


PUBLIC = ("blank", "last", "frozen_short", "frozen_roll", "window_short", "window_roll")
INTERVENTIONS = ("uncoupled", "reverse", "mismatch", "halt", "sum", "layer_swap",
                 "online", "online_integral")
NAMES = PUBLIC + mem.ARMS + INTERVENTIONS


class Calibration(NamedTuple):
    """Relative scalar speed [B,1], estimated using only the first two real images."""
    gain: torch.Tensor
    measured: torch.Tensor
    commanded: torch.Tensor


def calibrate(chart: mem.Coordinates, prefix: mem.Prefix, stats: torch.Tensor) -> Calibration:
    """One regularized least squares update per source. No hidden feedback."""
    q = chart(prefix.images[:, :2].contiguous())
    v = mem.raw_controls(prefix.blocks[:, 0], stats).sum(1)/20.
    observed = q[:, 1]-q[:, 0]
    raw = ((observed*v).sum(1, keepdim=True) + 1./64.) / (v.square().sum(1, keepdim=True) + 1./64.)
    return Calibration(raw.clamp(.75, 1.25), observed, v)


def reordered(net: mem.Observer, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Apply the same per-state angles in opposite layer order."""
    if net.arm != "ring":
        raise ValueError("Only the coupled observer has two layers")
    direction = net.transport(torch.cat((h, u.flatten(1)), -1)).tanh()
    move = u.sum(1)/20. + .25*direction[:, :2]
    inner, outer = (.1*direction[:, 2:]).chunk(2, -1)
    result = mem.turn(h, outer, shifted=True)
    return mem.turn(result, mem.angles(move, net.frequency) + inner)


def state(chart: mem.Coordinates, net: mem.Observer, prefix: mem.Prefix, stats: torch.Tensor,
          name: str) -> torch.Tensor:
    """Estimate current hidden state from an exact-erasure prefix with two initial anchors."""
    base = name if name in mem.ARMS else ("integral" if name == "online_integral" else "ring")
    if (name not in mem.ARMS+INTERVENTIONS or net.arm != base or prefix.blocks.size(1) < 2
            or prefix.images.shape != (len(prefix.blocks), prefix.blocks.size(1)+1, mem.VISUAL)):
        raise ValueError("Incompatible observation or observer")
    last = prefix.images[:, 1].contiguous()
    if name == "mismatch":
        last = last.roll(1, 0)
    q = chart(last)
    u = mem.raw_controls(prefix.blocks[:, 1:], stats)
    if name == "sum":
        # Sum each applied physical axis once in double, independently of block layout.
        return net.lift(q + (u.double().sum((1, 2))/20.).to(q))
    h = net.lift(q)
    if name == "halt":
        return h
    if name == "reverse":
        u = u.flip(1)
    if name in ("online","online_integral"):
        u = u * calibrate(chart, prefix, stats).gain[:, None, None]
    for a in u.unbind(1):
        h = reordered(net, h, a) if name == "layer_swap" else net.advance(h, a, coupled=name!="uncoupled")
    return h


class Observers:
    """Sensor adapter over frozen LeWM and optional learned state observers."""

    def __init__(self, frozen, window, chart, networks: dict, stats: torch.Tensor, empty: torch.Tensor):
        self.frozen, self.window, self.chart = frozen, window, chart
        self.networks, self.stats, self.empty = networks, stats, empty

    def __call__(self, name: str, prefix: mem.Prefix) -> torch.Tensor:
        z, u = prefix
        if (name not in NAMES or z.shape != (len(u), u.size(1)+1, mem.VISUAL) or u.size(1)<2
                or u.shape[2:]!=(5,2) or not torch.isfinite(z).all() or not torch.isfinite(u).all()
                or not (z[:, :2] != self.empty).any(-1).all() or not (z[:, 2:] == self.empty).all()):
            raise ValueError("Expected two visible anchors followed only by erased images")
        if name == "blank":
            return z[:, -1].clone()
        if name == "last":
            return z[:, 1].clone()
        if name in PUBLIC:
            model = self.frozen if name.startswith("frozen_") else self.window
            return short.estimate(model, prefix, rollout=name.endswith("_roll"))
        base = name if name in mem.ARMS else ("integral" if name=="online_integral" else "ring")
        net = self.networks[base]
        return net.decoder(state(self.chart, net, prefix, self.stats, name))
