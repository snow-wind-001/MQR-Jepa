"""Learn a motion coordinate system for a frozen visual JEPA from executed controls.

The observer only sees images available at decision time. Clean frames are
targets of the training objective and never arguments to a hidden transition.
The action prior is specific to the two-axis translation task.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F


ARMS = ("ring", "parallel", "add", "gru", "integral")
VISUAL, AXES, STRIDE, PLANES = 192, 2, 5, 64
DIM = PLANES * 2


class Prefix(NamedTuple):
    """Observed codes [B,L+2,192] and executed commands [B,L+1,5,2]."""
    images: torch.Tensor
    blocks: torch.Tensor


class PlannerView(NamedTuple):
    """The observer never receives the goal or the unused demonstration."""
    past: Prefix
    goal: torch.Tensor


def planner_view(z: torch.Tensor, commands: torch.Tensor, empty: torch.Tensor,
                 span: int, *, visible: bool = False) -> PlannerView:
    """Copy permitted data out of an 81-frame archive with a decision at row 55."""
    if (z.ndim != 3 or z.shape[1:] != (81, VISUAL) or not len(z)
            or commands.shape != (len(z), 81, AXES) or empty.shape != (1, VISUAL)
            or span not in (2, 6, 10)):
        raise ValueError("Expected aligned 81-frame visual clips and a registered hidden span")
    begin = 55 - STRIDE * (span + 1)
    seen = z[:, begin:56:STRIDE] if visible else torch.cat(
        (z[:, begin:begin + 2*STRIDE:STRIDE], empty.expand(len(z), span, -1)), 1)
    u = commands[:, begin:55].reshape(len(z), span + 1, STRIDE, AXES)
    return PlannerView(Prefix(seen.clone().contiguous(), u.clone().contiguous()), z[:, 80].clone())


def raw_controls(blocks: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    """Undo the training standardization of [*,5,2] controls and apply motor limits."""
    if blocks.shape[-2:] != (STRIDE, AXES) or stats.shape != (2, AXES):
        raise ValueError("Two control units must be specified for every block")
    return (blocks * stats[1] + stats[0]).clamp(-1., 1.)


class Coordinates(nn.Module):
    """Infer two displacement coordinates [*,2] from a single visual code [*,192]."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(VISUAL, 384), nn.SiLU(),
                                 nn.Linear(384, 256), nn.SiLU(), nn.Linear(256, AXES))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def motion_loss(p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Self-supervised distances across 1/3/5/10 true blocks, never across clips."""
    if p.ndim != 3 or p.shape[1:] != (11, 2) or u.shape != (len(p), 10, STRIDE, AXES):
        raise ValueError("A training clip has eleven images and ten blocks")
    drift = torch.cat((torch.zeros_like(p[:, :1]), u.sum(-2).cumsum(1) / 20.), 1)
    r = p - drift
    return sum(F.smooth_l1_loss(r[:, k:], r[:, :-k], beta=.01)
               for k in (1, 3, 5, 10)) / 4. + .01 * p.mean((0, 1)).square().mean()


def angles(x: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
    """Two displacements give interleaved x and y angles at 32 frequencies."""
    return (x.unsqueeze(-2) * frequency[:, None]).flatten(-2)


def harmonics(theta: torch.Tensor) -> torch.Tensor:
    return torch.stack((theta.cos(), theta.sin()), -1).flatten(-2)


def turn(h: torch.Tensor, theta: torch.Tensor, *, shifted: bool = False) -> torch.Tensor:
    """Apply proper rotations on disjoint pairs or cyclic pairs (1,2),(3,4),... ."""
    if h.shape[:-1] != theta.shape[:-1] or h.shape[-1] != 2 * theta.shape[-1]:
        raise ValueError("One angle per pair required")
    x = h.roll(-1, -1) if shifted else h
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = theta.cos(), theta.sin()
    y = torch.stack((c*a - s*b, s*a + c*b), -1).flatten(-2)
    return y.roll(1, -1) if shifted else y


class Observer(nn.Module):
    """Propagate a visual memory of width 128; decode a 192-dimensional JEPA estimate."""

    def __init__(self, arm: str) -> None:
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown observer")
        self.arm = arm
        self.register_buffer("frequency", torch.arange(1, PLANES//2 + 1, dtype=torch.float32))
        self.decoder = nn.Sequential(nn.Linear(DIM, 384), nn.SiLU(),
                                     nn.Linear(384, 384), nn.SiLU(), nn.Linear(384, VISUAL))
        if arm == "gru":
            self.cell = nn.GRUCell(STRIDE * AXES, DIM)
            self.shift = nn.Sequential(nn.Linear(DIM + STRIDE*AXES, 46), nn.SiLU(), nn.Linear(46, AXES))
            self.mix = nn.Parameter(torch.zeros(DIM))
            nn.init.zeros_(self.shift[-1].weight)
            nn.init.zeros_(self.shift[-1].bias)
        elif arm != "integral":
            self.transport = nn.Sequential(nn.Linear(DIM + STRIDE*AXES, 224), nn.SiLU(),
                                           nn.Linear(224, DIM + AXES))
            nn.init.zeros_(self.transport[-1].weight)
            nn.init.zeros_(self.transport[-1].bias)

    def lift(self, coord: torch.Tensor) -> torch.Tensor:
        return harmonics(angles(coord, self.frequency))

    def advance(self, h: torch.Tensor, u: torch.Tensor, *, coupled: bool = True) -> torch.Tensor:
        """Input is current state [B,128] and the next *physical* action block [B,5,2]."""
        if h.ndim != 2 or h.size(-1) != DIM or u.shape != (len(h), STRIDE, AXES):
            raise ValueError("Expected one block and one state per origin")
        integrated = u.sum(1) / 20.
        if self.arm == "integral":
            return turn(h, angles(integrated, self.frequency))
        if self.arm == "gru":
            corrected = integrated + .25 * self.shift(torch.cat((h, u.flatten(1)), -1)).tanh()
            prior = turn(h, angles(corrected, self.frequency))
            # GRUCell already contains a carry term. Gate the innovation only.
            return prior + self.mix.tanh() * (self.cell(u.flatten(1), prior) - prior)
        offset = self.transport(torch.cat((h, u.flatten(1)), -1)).tanh()
        theta = angles(integrated + .25 * offset[:, :AXES], self.frequency)
        v = .1 * offset[:, AXES:]
        if self.arm == "add":
            return turn(h, theta) + v
        inner, outer = v.chunk(2, -1)
        prior = turn(h, theta + inner)
        if self.arm == "parallel":
            return turn(prior, outer)
        return turn(prior, outer, shifted=True) if coupled else prior

    def trajectory(self, coord: torch.Tensor, seen: torch.Tensor, u: torch.Tensor,
                   *, coupled: bool = True) -> torch.Tensor:
        """Predict each next state before observing its image. No clean targets here."""
        if (coord.shape != (len(u), u.size(1), AXES)
                or seen.shape != (*coord.shape[:2], 1) or seen.dtype != torch.bool):
            raise ValueError("Expected one visibility decision per actual input")
        obs = self.lift(coord)
        state = obs[:, 0]
        path = []
        for t in range(u.size(1)):
            if t:
                state = torch.where(seen[:, t], obs[:, t], state)
            state = self.advance(state, u[:, t], coupled=coupled)
            path.append(state)
        return torch.stack(path, 1)

    def infer(self, readout: Coordinates, view: Prefix, empty: torch.Tensor,
              stats: torch.Tensor, *, coupled: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Current state and code. The empty image is the only occlusion cue."""
        z, blocks = view
        if (z.shape != (len(blocks), blocks.size(1) + 1, VISUAL)
                or empty.shape != (1, VISUAL) or not blocks.size(1)):
            raise ValueError("A complete prefix, the last observation and the blank are required")
        seen = (z != empty).any(-1, keepdim=True)
        if not seen[:, 0].all():
            raise ValueError("An erased initial image cannot anchor the motion state")
        coord = readout(z)
        h = self.trajectory(coord[:, :-1], seen[:, :-1], raw_controls(blocks, stats),
                            coupled=coupled)[:, -1]
        state = torch.where(seen[:, -1], self.lift(coord[:, -1]), h)
        return state, torch.where(seen[:, -1], z[:, -1], self.decoder(state))

    def objective(self, coord: torch.Tensor, seen: torch.Tensor, u: torch.Tensor,
                  z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Ten causal forecasts, with detached clean targets [B,11,192] only for losses."""
        if (seen.shape != (len(u), 11, 1) or z.shape != (len(u), 11, VISUAL)
                or coord.shape != (len(u), 11, AXES) or u.shape != (len(u), 10, STRIDE, AXES)):
            raise ValueError("Training uses the registered eleven-frame clips")
        clean = coord.detach()
        # Erased inputs are constant and never selected as a state reset.
        x = torch.where(seen[:, :-1], clean[:, :-1], 0.)
        path = self.trajectory(x, seen[:, :-1], u)
        target = self.lift(clean[:, 1:])
        forecast, recon = self.decoder(torch.cat((path, target), 1)).chunk(2, 1)
        y = z[:, 1:].detach()
        components = torch.stack((F.mse_loss(forecast, y), F.mse_loss(path, target),
                                  F.mse_loss(recon, y)))
        return components[0] + .25*components[1] + components[2], components.detach()
