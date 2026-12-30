"""History-conditioned inverse dynamics for the two existing INTACT solves.

Fit command sums from visual displacement and the change in the last five
primitive actions. Orthogonal recurrence is applied separately to both axes.
Every correction includes its own effect on the proposed terminal history.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import aligned
from .signed_control import distribute
from .signed_stream import FirstSolve

MODES = ("visual", "last", "mean", "ema", "three", "harmonic", "swap", "both", "fifo", "history")
ARMS = ("frozen", *MODES, "imagined", "first", "mute", "swap_at_read", "dynamic")
TAIL = 15


def harmonics(history: torch.Tensor, count: int = 1) -> torch.Tensor:
    """[B,5,2] -> [B,1+2*count,2]. The recurrent part is orthogonal, writes add."""
    if history.ndim != 3 or history.shape[1:] != (5, 2) or count not in (1, 2):
        raise ValueError("Expected five two-axis commands and one or two harmonics")
    aligned(history)
    terms = [history.sum(1)/math.sqrt(5.)]
    for k in range(1, count+1):
        angle = 2.*math.pi*k/5.
        c, s = math.cos(angle), math.sin(angle)
        a, b = torch.zeros_like(terms[0]), torch.zeros_like(terms[0])
        for u in history.unbind(1):
            a, b = c*a-s*b+u, s*a+c*b
        terms.extend((a*math.sqrt(.4), b*math.sqrt(.4)))
    return torch.stack(terms, 1)


def encode(history: torch.Tensor, mode: str) -> torch.Tensor:
    """[B,5,2] -> [B,K,2]. Only historical differences are encoded."""
    if mode not in (*MODES, "mute", "swap_at_read") or history.ndim != 3 or history.shape[1:] != (5, 2):
        raise ValueError("Unknown basis or window")
    if mode == "visual":
        return history[:, :0]
    if mode == "last":
        return history[:, -1:]
    if mode == "three":
        return history[:, -3:]
    if mode == "mean":
        return history.sum(1, keepdim=True)/math.sqrt(5.)
    if mode == "ema":
        factors = history.new_tensor([1., 2., 4., 8., 16.])
        return (history*factors[None, :, None]).sum(1, keepdim=True)/factors.norm()
    if mode == "fifo":
        return history
    if mode in ("swap", "swap_at_read"):
        history = history[:, [0, 2, 1, 3, 4]]
    h = harmonics(history, 2 if mode == "both" else 1)
    if mode == "mute":
        h[:, 1:] = 0.
    return h


@dataclass(frozen=True)
class Evidence:
    """Paired [N,D] endpoint change, [N,5,2] history change, [N,2] issued sum."""
    visual: torch.Tensor
    change: torch.Tensor
    command: torch.Tensor

    def __post_init__(self) -> None:
        if (self.visual.ndim != 2 or self.change.shape != (len(self.visual), 5, 2)
                or self.command.shape != (len(self.visual), 2)):
            raise ValueError("Misaligned motion evidence")
        if len(self.visual):
            aligned(self.visual, self.change, self.command)


def evidence(batch: FirstSolve, previous: torch.Tensor) -> tuple[Evidence, Evidence]:
    """Form five imagined rows per first solve and one actual row per surviving slot."""
    if previous.shape != (len(batch.start), 5, 2):
        raise ValueError("Missing known five-step prefix")
    aligned(previous, batch.physical)
    u = batch.physical.double().reshape(len(previous), 5, 5, 2)
    seq = torch.cat([previous.double()[:, None], u], 1)
    x = torch.cat([batch.start[:, None], batch.imagined], 1).double().diff(dim=1)
    pred = Evidence(x.flatten(0, 1), seq.diff(dim=1).flatten(0, 1), u.sum(2).flatten(0, 1))
    z, goal = batch.real()
    return pred, Evidence(z, (seq[:, -1]-seq[:, 0])[batch.slots], goal)


@dataclass(frozen=True)
class Head:
    """Physical-unit decoder with projected visual and history rows."""
    mode: str
    w: torch.Tensor
    g: torch.Tensor

    def read(self, x: torch.Tensor, change: torch.Tensor) -> torch.Tensor:
        h = encode(change, self.mode).flatten(1)
        return x@self.w+h@self.g

    def revision(self, x: torch.Tensor, change: torch.Tensor, total: torch.Tensor) -> tuple:
        """Return [B,2] requested sum, direct discrepancy and two singular values."""
        discrepancy = self.read(x, change)-total
        # The terminal window is contained in the corrected suffix.
        identity = torch.eye(2, device=x.device, dtype=x.dtype)
        unit = identity[:, None].expand(-1, 5, -1)
        slope = encode(unit, self.mode).flatten(1)@self.g
        jac = TAIL*identity-slope
        spectrum = torch.linalg.svdvals(jac)
        if not torch.isfinite(jac).all() or spectrum[-1] < TAIL*.25:
            return torch.zeros_like(discrepancy), discrepancy, spectrum
        if self.mode == "visual":
            return discrepancy, discrepancy, spectrum
        return TAIL*torch.linalg.solve(jac.T, discrepancy.T).T, discrepancy, spectrum

    def plan(self, current: torch.Tensor, goal: torch.Tensor, previous: torch.Tensor,
             nominal: torch.Tensor, scale: float) -> tuple:
        """Use the already computed second plan; no measured terminal commands."""
        if (current.ndim != 2 or goal.shape != current.shape or nominal.shape != (len(current), 25, 2)
                or previous.shape != (len(current), 5, 2)):
            raise ValueError("Mismatched second solve")
        aligned(current, goal, previous, nominal)
        x = goal.double()-current.double()
        request, gap, singular = self.revision(x, nominal[:, -5:].double()-previous.double(), nominal.double().sum(1))
        return distribute(nominal, request, scale, TAIL), request, gap, singular


class HistoryFit:
    """Online ridge, isotropic penalty on *uncompressed* boundary coordinates."""

    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError("Unknown history")
        self.mode = mode
        self.gram: torch.Tensor | None = None
        self.rhs: torch.Tensor | None = None
        self.history_energy = 0.
        self.d = 0
        self.n = 0

    @torch.no_grad()
    def update(self, data: Evidence) -> None:
        if not len(data.visual):
            return
        x, h = data.visual.double(), data.change.double()
        if self.mode == "history":
            x = x[:, :0]
        design = torch.cat([x, encode(h, self.mode).flatten(1)], 1)
        g = design.T@design
        r = design.T@data.command.double()
        if self.gram is None:
            self.d = data.visual.shape[1]
            self.gram, self.rhs = g, r
        else:
            if self.d != data.visual.shape[1] or self.rhs is None:
                raise ValueError("Feature width changed")
            self.gram.add_(g)
            self.rhs.add_(r)
        self.history_energy += float(h.square().sum())/10.
        self.n += len(h)

    def head(self) -> Head:
        if self.gram is None or self.rhs is None:
            raise ValueError("No observations")
        width = 0 if self.mode == "history" else self.d
        diag = self.gram.diagonal().clone()
        diag[width:] = self.history_energy
        inv = torch.where(diag > 0., diag.sqrt().reciprocal(), 0.)
        g = self.gram*inv[:, None]*inv[None, :]
        g = g+.01*torch.eye(len(g), device=g.device, dtype=g.dtype)
        coef = inv[:, None]*torch.linalg.solve(g, self.rhs*inv[:, None])
        w = coef[:width] if width else coef.new_zeros(self.d, 2)
        return Head(self.mode, w, coef[width:])


@dataclass
class Admission:
    """A candidate must win two successive batches and on cumulative held-out error."""
    old: float = 0.
    new: float = 0.
    consecutive: int = 0
    batches: int = 0
    accepted: bool = False

    def observe(self, old: float, new: float) -> None:
        if not all(math.isfinite(v) and v >= 0. for v in (old, new)):
            raise ValueError("Invalid errors")
        self.old += old
        self.new += new
        self.batches += 1
        self.consecutive = self.consecutive+1 if new < old else 0
        if self.consecutive >= 2 and self.new <= .99*self.old:
            self.accepted = True


class OnlineHistory:
    """Simulation of independent comparators. An activation only affects future reads."""

    def __init__(self):
        self.fits = {m: HistoryFit(m) for m in MODES}
        self.fits["imagined"] = HistoryFit("harmonic")
        self.gate = Admission()
        self.initial: Head | None = None
        self.number = 0
        self.pending: dict | None = None

    def begin(self, index: int) -> dict[str, Head | None]:
        if index != self.number or self.pending is not None:
            raise ValueError("Uncommitted, repeated or out-of-order index")
        if not index:
            self.pending = {k: None for k in ARMS}
        else:
            heads = {k: fit.head() for k, fit in self.fits.items()}
            h = heads["harmonic"]
            self.pending = dict(heads, frozen=None, first=self.initial,
                                mute=Head("mute", h.w, h.g), swap_at_read=Head("swap_at_read", h.w, h.g),
                                dynamic=heads["both"] if self.gate.accepted else h)
        return self.pending.copy()

    @torch.no_grad()
    def commit(self, index: int, batch: FirstSolve, previous: torch.Tensor) -> dict:
        if self.pending is None or index != self.number:
            raise ValueError("Commit requires exactly one prior read")
        imagined, actual = evidence(batch, previous)
        before = self.gate.accepted
        checks = {}
        if index and len(actual.visual):
            for name, h in self.pending.items():
                if h is not None:
                    req, gap, singular = h.revision(actual.visual, actual.change, actual.command)
                    checks[name] = dict(reconstruction=float(gap.square().sum()), correction=float(req.square().sum()),
                                        minimum=float(singular[-1]))
            self.gate.observe(checks["harmonic"]["reconstruction"], checks["both"]["reconstruction"])
        for name, fit in self.fits.items():
            fit.update(imagined)
            if name != "imagined":
                fit.update(actual)
        if index == 0:
            self.initial = self.fits["harmonic"].head()
        self.number += 1
        self.pending = None
        return dict(before=before, after=self.gate.accepted, measured=len(actual.visual), checks=checks,
                    energy=float(actual.command.square().sum()), gate=vars(self.gate).copy())
