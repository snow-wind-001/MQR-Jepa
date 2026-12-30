"""Learn and revisit visual-to-actuator alignments from previous Direct batches.

The only persistent parameters after a confirmation are a scalar rotation and
two appearance keys. The nominal JEPA never sees a camera identity or reward.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import CommandFit, aligned
from .signed_stream import calibrate
from .temporal_planes import Planes, directions

FAMILIES = ("adaptive", "swap", "sum", "endpoint", "action_matched", "action_two", "full")
INDEPENDENT = ("swap", "sum", "action_two", "full")
ROUTES = ("bank", "neutral", "instant", "active", "recent", "pooled", "rgb", "border", "clear", "replace",
          "active_query", "symmetric")
ARMS = ("frozen", *ROUTES, "rotate_only", "measured", *("tail_"+k for k in FAMILIES[1:]),
        *("independent_"+k for k in INDEPENDENT))
MATCH = math.radians(10.)
QUERY = math.radians(15.)
LIMIT = math.radians(50.)


@torch.no_grad()
def fit_readouts(start: torch.Tensor, path: torch.Tensor, sent: torch.Tensor, sigma: float) -> tuple[dict, dict]:
    """One frozen fit from the first batch's unmodified imagined blocks [N,5,D]."""
    aligned(start, path, sent)
    if (start.ndim != 2 or path.shape != (len(start), 5, start.shape[1])
            or sent.shape != (len(start), 25, 2)):
        raise ValueError("Expected one 25-step physical plan and five latent forecasts per start")
    x = torch.cat((start[:, None], path), 1).double().diff(dim=1)
    a = sent.double().reshape(len(start), 5, 5, 2).sum(2)
    candidates = directions(x, a, sigma)
    heads, diagnostics = {}, {}
    for name in FAMILIES:
        p = candidates[name]
        if name in ("swap", "sum", "endpoint"):
            p = Planes(p.q, candidates["adaptive"].rank)
        features, actions = p.rows(x, a)
        fit = CommandFit(.01)
        fit.observe(features, actions)
        heads[name] = fit.coefficients()
        retained = ((p.q@a).square().sum(2)*p.active()).sum(1)
        below = retained < .95*(1.-1.e-12)*a.square().sum((1, 2))
        diagnostics[name] = dict(ranks=p.rank.tolist(), rows=len(features),
                                 below=int(below.sum()),
                                 visual=float(features.square().sum()), action=float(actions.square().sum()))
    return heads, diagnostics


def phase_evidence(q: torch.Tensor, issued: torch.Tensor, sigma: float) -> torch.Tensor:
    """Return [N,2] phases mapping q into actual commands, weighted by excitation."""
    aligned(q, issued)
    if q.ndim != 2 or q.shape[1] != 2 or q.shape != issued.shape or not math.isfinite(sigma) or sigma <= 0.:
        raise ValueError("Need paired two-dimensional displacements and a positive unit scale")
    q, a = q.double(), issued.double()
    dot = (q*a).sum(1)
    det = q[:, 0]*a[:, 1]-q[:, 1]*a[:, 0]
    denominator = (q.square()+a.square()).sum(1)+(5.*sigma)**2
    return 2.*torch.stack((dot, det), 1)/denominator[:, None]


def valid(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Weak or implausible evidence is rejected both in routing and fitting."""
    if raw.ndim != 2 or raw.shape[1] != 2 or raw.dtype != torch.float64 or not torch.isfinite(raw).all():
        raise ValueError("Invalid phase observation")
    phi = torch.atan2(raw[:, 1], raw[:, 0])
    keep = (raw.norm(dim=1) >= .30) & (phi.abs() <= LIMIT)
    return torch.where(keep, phi, 0.), keep


@dataclass(frozen=True)
class Prototype:
    angle: float
    appearance: tuple[float, ...]


@dataclass(frozen=True)
class Observation:
    """A summary formed only *after* the current decisions are committed."""
    cosine: float
    sine: float
    weight: float
    n: int
    appearance: tuple[float, ...]

    @property
    def angle(self) -> float:
        return math.atan2(self.sine, self.cosine)

    @property
    def accepted(self) -> bool:
        return self.n >= 5 and self.weight > 0. and math.hypot(self.cosine, self.sine) >= .80*self.weight

    def score(self, angle: float) -> float:
        return (self.cosine*math.cos(angle)+self.sine*math.sin(angle))/self.weight


def describe(appearance: torch.Tensor) -> tuple[float, ...]:
    if (appearance.ndim != 2 or appearance.shape[1] != 39 or not len(appearance)
            or not torch.isfinite(appearance).all()):
        raise ValueError("Expected [N,39] initial image descriptors")
    return tuple(appearance.double().mean(0).tolist())


def observe(raw: torch.Tensor, appearance: torch.Tensor) -> Observation:
    """Aggregate only accepted phases, plus the original initial images of the whole batch."""
    _, keep = valid(raw)
    evidence = raw[keep]
    c, s = evidence.sum(0).tolist()
    return Observation(c, s, float(evidence.norm(dim=1).sum()), len(evidence), describe(appearance))


@dataclass(frozen=True)
class CameraBank:
    """Immutable inference view. There is no environment field, time index or label."""
    slots: tuple[Prototype, ...]
    active: int = 0
    recent: float = 0.
    pooled: tuple[float, float] = (0., 0.)
    pending: Observation | None = None
    magnitude: tuple[float, int] = (0., 0)

    @classmethod
    def cold(cls, first: torch.Tensor) -> CameraBank:
        return cls((Prototype(0., describe(first)),))

    def advance(self, batch: Observation) -> CameraBank:
        """Use one held-out coherent batch to validate a proposed new parameter."""
        if not batch.accepted:
            return CameraBank(self.slots, self.active, 0., self.pooled, magnitude=self.magnitude)
        x = batch.angle
        total = (self.pooled[0]+batch.cosine, self.pooled[1]+batch.sine)
        m = self.magnitude
        if abs(x) > MATCH:
            m = (m[0]+abs(x), m[1]+1)
        nearest = min(range(len(self.slots)), key=lambda i: abs(self.slots[i].angle-x))
        if abs(self.slots[nearest].angle-x) <= MATCH:
            return CameraBank(self.slots, nearest, x, total, magnitude=m)
        p = self.pending
        if p and len(self.slots) < 4 and abs(p.angle-x) <= MATCH:
            gain = batch.score(p.angle)-batch.score(self.slots[nearest].angle)
            fitted = math.atan2(p.sine+batch.sine, p.cosine+batch.cosine)
            if gain >= .01 and all(abs(s.angle-fitted) > MATCH for s in self.slots):
                appearance = tuple(.5*(a+b) for a, b in zip(p.appearance, batch.appearance, strict=True))
                return CameraBank((*self.slots, Prototype(fitted, appearance)), len(self.slots), x, total, magnitude=m)
        return CameraBank(self.slots, self.active, x, total, batch if len(self.slots) < 4 else None, m)

    def route(self, raw: torch.Tensor, initial: torch.Tensor) -> tuple[dict, torch.Tensor]:
        """Only per-row queries against immutable old parameters. No peer statistics."""
        if initial.shape != (len(raw), 39) or raw.device != initial.device or not torch.isfinite(initial).all():
            raise ValueError("Missing initial appearance or paired evidence")
        phase, keep = valid(raw)
        angles = raw.new_tensor([s.angle for s in self.slots])
        gap, chosen = (phase[:, None]-angles).abs().min(1)
        chosen = torch.where(keep & (gap <= QUERY), chosen, 0)
        dormant = (chosen != 0) & (chosen != self.active)
        keys = raw.new_tensor([s.appearance for s in self.slots])
        dist = (initial.double()[:, None]-keys).square()
        rgb = dist[:, :, :3].sum(2).argmin(1)
        border = dist[:, :, 3:].sum(2).argmin(1)
        bank = angles[chosen]
        pooled = math.atan2(self.pooled[1], self.pooled[0])
        amplitude = self.magnitude[0]/max(1, self.magnitude[1])

        def against_zero(value: torch.Tensor) -> torch.Tensor:
            gap = (phase-value).abs()
            return torch.where(keep & (gap <= QUERY) & (gap < phase.abs()), value, 0.)

        rotations = dict(bank=bank, neutral=torch.zeros_like(phase), instant=phase,
                         active=angles[self.active].expand_as(phase), recent=phase.new_full(phase.shape, self.recent),
                         pooled=phase.new_full(phase.shape, pooled), rgb=angles[rgb], border=angles[border],
                         clear=torch.where(dormant, 0., bank), replace=torch.where(dormant, phase, bank),
                         active_query=against_zero(angles[self.active]),
                         symmetric=against_zero(phase.sign()*amplitude))
        return rotations, torch.stack((chosen, keep.long(), dormant.long(), rgb, border), 1)


def turn(plan: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate [N,25,2] relative commands in physical units around zero."""
    if (plan.ndim != 3 or plan.shape[1:] != (25, 2) or angle.shape != (len(plan),)
            or not torch.isfinite(plan).all() or not torch.isfinite(angle).all() or (angle.abs() > LIMIT).any()):
        raise ValueError("Malformed or unbounded compensation")
    c, s = angle.double().cos()[:, None], angle.double().sin()[:, None]
    x, y = plan.double().unbind(2)
    return torch.stack((c*x-s*y, s*x+c*y), 2).to(plan)


@dataclass(frozen=True)
class Feedback:
    """Inputs for live replan rows only. No second execution, label or time variable."""
    start: torch.Tensor
    imagined: torch.Tensor
    actual: torch.Tensor
    goal: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    initial: torch.Tensor
    sigma: float

    def evidence(self, w: torch.Tensor, measured: bool = False) -> torch.Tensor:
        a = self.first.double().sum(1)
        if measured:
            q = (self.actual.double()-self.start.double())@w
        else:
            q = a+(self.actual.double()-self.imagined.double())@w
        return phase_evidence(q, a, self.sigma)

    def revised(self, w: torch.Tensor) -> torch.Tensor:
        return calibrate(w, self.actual, self.goal, self.second, self.sigma)


BANKS = ("adaptive", "measured", *INDEPENDENT)


@torch.no_grad()
def decide(row: Feedback, heads: dict, banks: dict) -> dict[str, torch.Tensor]:
    """Fork all controls from one snapshot, including fixed-route counterfactuals."""
    if set(heads) != set(FAMILIES) or set(banks) != set(BANKS):
        raise ValueError("Incomplete control family")
    signals, selections, rotations = {}, {}, {}
    for key in BANKS:
        w = heads["adaptive" if key == "measured" else key]
        raw = row.evidence(w, measured=key == "measured")
        turns, selected = banks[key].route(raw, row.initial)
        signals[key], selections[key] = raw, selected
        if key == "adaptive":
            rotations.update(turns)
        elif key == "measured":
            rotations[key] = turns["bank"]
        else:
            rotations["independent_"+key] = turns["bank"]
    tails = {key: row.revised(w) for key, w in heads.items()}
    plan = {"frozen": row.second}
    for k in ROUTES:
        plan[k] = turn(tails["adaptive"], rotations[k])
    plan["rotate_only"] = turn(row.second, rotations["bank"])
    plan["measured"] = turn(tails["adaptive"], rotations["measured"])
    for k in FAMILIES[1:]:
        plan["tail_"+k] = turn(tails[k], rotations["bank"])
    for k in INDEPENDENT:
        plan["independent_"+k] = turn(tails[k], rotations["independent_"+k])
    if tuple(plan) != ARMS:
        raise RuntimeError("Control order drift")
    return dict(physical=torch.stack(list(plan.values())), evidence=torch.stack(list(signals.values())),
                routes=torch.stack(list(selections.values())),
                radians=torch.stack([rotations[k] for k in (*ROUTES, "measured", *("independent_"+m for m in INDEPENDENT))]))
