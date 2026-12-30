"""Batch-wise self-calibration on identical first-solve evidence from a frozen controller."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .arrival_memory import CommandFit
from .signed_stream import FirstSolve
from .temporal_planes import Planes, directions

MODES = ("adaptive", "single", "two", "full", "recurrent", "action_matched", "action_two",
         "swap_matched", "endpoint_matched", "measured", "imagined", "first", "recent", "random_sign")


@dataclass(frozen=True)
class Policy:
    """A mode selector. The trained parameters are in the preceding batch's frozen file."""
    mode: str
    gain: float = 1.
    tail: int = 15


def samples(batch: FirstSolve, number: int) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Compute shared visual rows only once. No observed motion is used for choosing a subspace."""
    if number < 0:
        raise ValueError("Expected nonnegative batch index")
    x = torch.cat((batch.start[:, None], batch.imagined), 1).double().diff(dim=1)
    a = batch.physical.double().reshape(len(x), 5, 5, 2).sum(2)
    options = directions(x, a, batch.scale)
    rank = options["adaptive"].rank
    for mode in ("swap", "endpoint"):
        options[mode+"_matched"] = Planes(options[mode].q, rank)
    result = {}
    for mode in MODES:
        if mode == "measured" or (mode == "first" and number):
            continue
        plane = options.get(mode, options["adaptive"])
        if mode in ("first", "recent", "imagined"):
            result[mode] = result["adaptive"]
            continue
        u, v = plane.rows(x, a)
        if mode == "random_sign":
            rng = torch.Generator(device="cpu").manual_seed(71171+number)
            signs = 1-2*(torch.randperm(len(x), generator=rng) % 2)
            v = v*torch.repeat_interleave(signs.to(v), plane.rank, output_size=len(v))[:, None]
        result[mode] = u, v, plane.rank
    return result, x, a


class OnlineReadouts:
    """Keep separate FP64 normal equations per comparator. A weight change requires a fresh instance."""

    def __init__(self):
        self.models = {k: CommandFit(.01) for k in MODES}
        self.number = 0
        self.pending = False

    def begin(self, number: int) -> dict[str, torch.Tensor | None]:
        """Freeze all [D,2] coefficients using only completed batches."""
        if number != self.number or self.pending:
            raise ValueError("Skipped or repeated batch start")
        heads = {k: m.coefficients() if m.count else None for k, m in self.models.items()}
        self.pending = True
        return heads

    @torch.no_grad()
    def complete(self, number: int, batch: FirstSolve) -> dict:
        """Update after plans for all arms are closed. The input excludes the second rollout."""
        if number != self.number or not self.pending:
            raise ValueError("Update outside matching decision batch")
        rows, x, a = samples(batch, number)
        actual, target = batch.real()
        results = {}
        for name in MODES:
            if name == "recent":
                self.models[name] = CommandFit(.01)
            model = self.models[name]
            imagined = measured = 0
            info = {}
            if name in rows:
                u, v, rank = rows[name]
                model.observe(u, v)
                imagined = len(u)
                info = dict(rank=rank.tolist(), visual_energy=u.square().sum().item(),
                            command_energy=v.square().sum().item())
            if name != "imagined" and not (name == "first" and number) and len(actual):
                model.observe(actual, target)
                measured = len(actual)
            results[name] = dict(imagined=imagined, measured=measured, count=model.count, **info)
        self.number += 1
        self.pending = False
        return dict(arms=results, visual_energy=x.square().sum().item(),
                    command_energy=a.square().sum().item())
