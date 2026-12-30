"""Learn a persistent visual-to-command projection from previous Direct batches only."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import CommandFit, aligned, rotate
from .signed_control import distribute

MODES = ("ring", "swap", "sum", "endpoint", "last", "fifo", "unpaired")


@dataclass(frozen=True)
class Rule:
    memory: str | None = "ring"
    measured: bool = True
    schedule: str = "all"
    shuffled_sign: bool = False


RULES = {**{m: Rule(m) for m in MODES},
         "imagined": Rule(measured=False), "measured": Rule(memory=None),
         "first": Rule(schedule="first"), "recent": Rule(schedule="recent"),
         "random_sign": Rule(shuffled_sign=True)}


@torch.no_grad()
def compress(delta: torch.Tensor, motion: torch.Tensor, scale: float,
             mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress [B,5,D] predicted differences and [B,5,A] command sums with common weights."""
    if (mode not in MODES or delta.ndim != 3 or motion.ndim != 3 or delta.shape[:2] != motion.shape[:2]
            or motion.shape[2] == 0
            or delta.shape[1] != 5 or not math.isfinite(scale) or scale <= 0):
        raise ValueError("Invalid first-solve motion summary")
    aligned(delta, motion)
    a = motion.flip(1) if mode == "unpaired" else motion
    d, b = delta.shape[2], a.shape[2]
    sx, sy = math.sqrt(d), 5*math.sqrt(b)*scale
    x = torch.cat((delta.double()/sx, a.double()/sy), dim=2)
    if mode == "fifo":
        h = x
    elif mode == "endpoint":
        h = x.sum(1, keepdim=True)
    elif mode == "last":
        h = x[:, -1:]
    elif mode == "sum":
        h = (x*torch.rsqrt(1.+x.square().sum(2, keepdim=True))).sum(1, keepdim=True)
    else:
        h = torch.zeros_like(x[:, 0])
        s = torch.ones_like(h[:, :1])
        for i in ((0, 2, 1, 3, 4) if mode == "swap" else range(5)):
            h, s = rotate(h, s, x[:, i])
        h = h[:, None]
    visual, action = h[:, :, :d]*sx, h[:, :, d:]*sy
    energy = delta.double().square().sum((1, 2))
    mass = visual.square().sum((1, 2))
    factor = (energy/(mass+.01*energy).clamp_min(1.e-30)).sqrt()
    factor = torch.where(mass > 0., factor, 0.)[:, None, None]
    return (visual*factor).flatten(0, 1), (action*factor).flatten(0, 1)


@dataclass(frozen=True)
class FirstSolve:
    """First nominal plan and only those endpoint images the original solver actually obtained."""
    start: torch.Tensor
    imagined: torch.Tensor
    physical: torch.Tensor
    slots: torch.Tensor
    measured: torch.Tensor
    scale: float

    def __post_init__(self):
        z, y, u = self.start, self.imagined, self.physical
        if (z.ndim != 2 or y.shape != (len(z), 5, z.shape[1]) or u.shape != (len(z), 25, 2)
                or self.slots.ndim != 1 or self.slots.dtype != torch.long or self.slots.device != z.device
                or self.measured.shape != (len(self.slots), z.shape[1]) or self.measured.device != z.device
                or not math.isfinite(self.scale) or self.scale <= 0):
            raise ValueError("Wrong Direct evidence shapes or scale")
        aligned(z, y, u)
        if len(self.slots):
            aligned(z, self.measured)
            if (self.slots[0] < 0 or self.slots[-1] >= len(z)
                    or not (self.slots[1:] > self.slots[:-1]).all()):
                raise ValueError("Invalid or repeated live slots")

    def real(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.measured.double()-self.start[self.slots].double(), self.physical[self.slots].double().sum(1)

    def nominal(self, method: str) -> tuple[torch.Tensor, torch.Tensor]:
        delta = torch.cat((self.start[:, None], self.imagined), dim=1).double().diff(dim=1)
        commands = self.physical.double().reshape(len(delta), 5, 5, 2).sum(2)
        return compress(delta, commands, self.scale, method)


class Stream:
    """One update after a completed batch. No outcomes or unexecuted physical targets are accepted."""

    def __init__(self, rule: Rule):
        if (rule.memory not in (*MODES, None) or (not rule.measured and rule.memory is None)
                or (rule.shuffled_sign and rule.memory != "ring")
                or rule.schedule not in ("all", "recent", "first")):
            raise ValueError("Incorrect readout schedule")
        self.rule = rule
        self.fit = CommandFit(.01)
        self.real_rows = 0
        self.imagined_rows = 0
        self.batches = 0

    @torch.no_grad()
    def observe(self, batch: FirstSolve) -> None:
        if self.batches and self.rule.schedule == "first":
            return
        if self.rule.schedule == "recent":
            self.fit = CommandFit(.01)
            self.real_rows = self.imagined_rows = 0
        if self.rule.memory is not None:
            features, targets = batch.nominal(self.rule.memory)
            if self.rule.shuffled_sign:
                # Permute an equal number of +/- signs after forming the ring.
                # Preserve the visual features, actual measurements and row energies.
                seed = torch.Generator(device="cpu").manual_seed(71171+self.batches)
                order = torch.randperm(len(targets), generator=seed)
                signs = 1-2*(order % 2)
                targets = targets*signs.to(targets)[:, None]
            keep = features.abs().sum(1) > 0
            if keep.any():
                self.fit.observe(features[keep], targets[keep])
                self.imagined_rows += int(keep.sum())
        if self.rule.measured and len(batch.slots):
            x, y = batch.real()
            self.fit.observe(x, y)
            self.real_rows += len(x)
        self.batches += 1

    def head(self) -> torch.Tensor | None:
        return self.fit.coefficients() if self.fit.count else None

    @property
    def statistic_bytes(self) -> int:
        """Dense FP64 normal equations, excluding the readout, counters and Python objects."""
        return sum(x.numel()*x.element_size() for x in (self.fit.gram, self.fit.rhs) if x is not None)


def calibrate(head: torch.Tensor | None, start: torch.Tensor, goal: torch.Tensor,
              physical: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply a past-only head to [B,25,2] physical commands. The first ten steps never change."""
    if (start.ndim != 2 or start.shape != goal.shape or physical.shape != (len(start), 25, 2)
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError("Expected replanning start, target and raw relative plan")
    if head is None or not len(start):
        return physical.clone()
    aligned(start, goal, physical)
    if (head.shape != (start.shape[1], 2) or head.dtype != torch.float64 or head.device != start.device
            or not torch.isfinite(head).all()):
        raise ValueError("Invalid signed readout")
    desired = (goal.double()-start.double())@head
    return distribute(physical, desired-physical.double().sum(1), scale, 15)


class BatchReader:
    """For one weight and stream, require one frozen read before each numbered update."""

    def __init__(self, rules: dict[str, Rule] | None = None):
        self.streams = {key: Stream(rule) for key, rule in (RULES if rules is None else rules).items()}
        self.number = 0
        self.pending = False

    def begin(self, number: int) -> dict[str, torch.Tensor | None]:
        if self.pending or number != self.number:
            raise ValueError("Skipped or duplicate decision batch")
        result = {k: stream.head() for k, stream in self.streams.items()}
        self.pending = True
        return result

    def commit(self, number: int, batch: FirstSolve) -> None:
        if not self.pending or number != self.number:
            raise ValueError("Update without the corresponding prior decision")
        for stream in self.streams.values():
            stream.observe(batch)
        self.number += 1
        self.pending = False
