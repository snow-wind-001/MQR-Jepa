"""Within-episode consistency of visual inverse readouts for released Direct plans.

Every fit lives in a single episode. Neither task outcomes nor simulator states
are inputs. For the five-axis interface the last two commands pass through.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from .arrival_memory import aligned
from .local_inverse import projected
from .local_response import subspace
from .signed_control import distribute
from .temporal_planes import Planes, normalize, remainder, required, strongest, weights


@dataclass(frozen=True)
class Policy:
    mode: str
    basis: str
    guarded: bool = False
    gain: float = 1.
    tail: int = 15

    @property
    def keep(self) -> bool:
        return self.mode not in ("consistency_second", "consistency_damp")


POLICIES = {
    f"consistency_{name}": Policy(f"consistency_{name}", basis, name == "guard")
    for name, basis in (
        ("guard", "adaptive"), ("always", "adaptive"), ("swap", "swap"), ("sum", "sum"),
        ("endpoint", "endpoint"), ("matched", "action_matched"), ("action", "action"),
        ("full", "full"), ("second", "adaptive"), ("damp", "none"))
}


def decode(blocks: np.ndarray, statistics: np.ndarray) -> np.ndarray:
    """Decode [N,5,5*A] standardized commands with the upstream float32 roundings."""
    if (blocks.ndim != 3 or blocks.dtype != np.float32 or blocks.shape[1:] not in ((5,10), (5,25))
            or statistics.shape != (2, blocks.shape[2]//5) or not np.isfinite(statistics).all()
            or np.any(statistics[1] <= 0.) or not np.isfinite(blocks).all()):
        raise ValueError("Expected finite commands and the corresponding axis statistics")
    physical = blocks.reshape(len(blocks),25,-1).copy()
    physical *= statistics[1]
    physical += statistics[0]
    return physical


def encode(blocks: np.ndarray, revised: np.ndarray, statistics: np.ndarray) -> tuple[np.ndarray, float]:
    """Change only modified tail commands, preserving all untouched bits exactly."""
    old = decode(blocks, statistics)
    if (revised.shape != old.shape or old.dtype != revised.dtype or not np.isfinite(revised).all()
            or not np.array_equal(old[:, :10], revised[:, :10])
            or not np.array_equal(old[:, :, 3:], revised[:, :, 3:])):
        raise ValueError("Unexpected prefix or inactive axis change")
    scaled = revised.copy()
    scaled -= statistics[0]
    scaled /= statistics[1]
    new = np.where(old == revised, blocks.reshape(old.shape), scaled).reshape(blocks.shape)
    return new, float(np.max(np.abs(decode(new, statistics)-revised)))


def _frame(joint: torch.Tensor, motion: torch.Tensor, mode: str) -> torch.Tensor:
    """One time direction from the signed rotation, then residual action directions."""
    q = normalize(weights(joint, mode), joint.new_zeros(len(joint),0,5))
    scale = motion.norm(dim=(1,2))[:,None].clamp_min(1.e-30)
    batch = torch.arange(len(motion), device=motion.device)
    for _ in range(motion.shape[2]):
        r = remainder(q, motion)
        pivot = r.square().sum(1).argmax(1)
        v = r[batch,:,pivot]/scale
        q = torch.cat((q, normalize(v, q)),1)
    return q


def _action(x: torch.Tensor, a: torch.Tensor, k: int) -> torch.Tensor:
    q = x.new_zeros(len(x),0,5)
    for _ in range(k):
        v = strongest(a, q)
        v = torch.where(v.norm(dim=1, keepdim=True) > 0., v, strongest(x, q))
        q = torch.cat((q, normalize(v, q)),1)
    return q


def directions(x: torch.Tensor, a: torch.Tensor, scale: float, mode: str) -> Planes:
    """Time projection for [N,5,D] displacements and matched [N,5,m] command sums."""
    if (x.ndim != 3 or x.shape[1] != 5 or a.shape not in ((*x.shape[:2],2), (*x.shape[:2],3))
            or mode not in {p.basis for p in POLICIES.values()}-{"none"}
            or not math.isfinite(scale) or scale <= 0.):
        raise ValueError("Invalid motion time span or projection")
    aligned(x, a)
    m = a.shape[2]
    if m == 2:
        return subspace(x, a, scale, "action_two" if mode == "action" else mode)
    if mode == "full":
        return subspace(x, a, scale, mode)
    if mode == "action":
        count = torch.full((len(x),), m, device=x.device, dtype=torch.long)
        return Planes(_action(x, a, m), count)
    joint = torch.cat((x/math.sqrt(x.shape[2]), a/(5.*math.sqrt(m)*scale)), 2)
    q = _frame(joint, a, "ring")
    count = required(q, a)
    if mode == "action_matched":
        q = _action(x, a, m+1)
    elif mode != "adaptive":
        q = _frame(joint, a, mode)
    return Planes(q, count)


@dataclass(frozen=True)
class Plan:
    """Original [N,D] current codes, [N,5,D] forecasts and [N,25,A] physical commands."""
    start: torch.Tensor
    imagined: torch.Tensor
    commands: torch.Tensor

    def __post_init__(self) -> None:
        if (self.start.ndim != 2 or self.imagined.shape != (len(self.start),5,self.start.shape[1])
                or self.commands.shape not in ((len(self.start),25,2), (len(self.start),25,5))):
            raise ValueError("Misaligned original solve")
        aligned(self.start, self.imagined, self.commands)

    @property
    def motion(self) -> torch.Tensor:
        return self.commands[:, :, :3]

    def compress(self, policy: Policy, scale: float) -> tuple:
        x = torch.cat((self.start[:,None], self.imagined),1).double().diff(dim=1)
        a = self.motion.double().reshape(len(x),5,5,-1).sum(2)
        p = directions(x, a, scale, policy.basis)
        xp, ap = projected(x, a, p)
        energy = a.square().sum((1,2))
        retained = torch.where(energy > 0., ap.square().sum((1,2))/energy, 1.)
        return xp, ap, p.rank, x.square().sum((1,2)), retained


@dataclass(frozen=True)
class Memory:
    """Packed valid rows, scalar statistics and a separate observed-motion reference."""
    policy: Policy
    scale: float
    count: torch.Tensor
    values: torch.Tensor
    energy: torch.Tensor
    origin: torch.Tensor
    sent: torch.Tensor

    @property
    def nbytes(self) -> int:
        tensors = (self.count, self.values, self.energy, self.origin, self.sent)
        return sum(t.element_size()*t.numel() for t in tensors)

    def select(self, slots: list[int], width: int) -> tuple:
        if (not slots or slots != sorted(set(slots)) or slots[0] < 0 or slots[-1] >= len(self.count)
                or self.count.max() > width):
            raise ValueError("Invalid active slots")
        k = self.count[slots]
        start = (self.count.cumsum(0)-self.count)[slots]
        columns = torch.arange(width, device=k.device)[None]
        active = columns < k[:,None]
        index = start[:,None]+torch.where(active, columns, 0)
        values = self.values[index]*active[:,:,None]
        d = self.origin.shape[1]
        return values[:,:,:d], values[:,:,d:], k, self.energy[slots], self.origin[slots], self.sent[slots]


def _validate(policy: Policy, scale: float) -> None:
    if policy != POLICIES.get(policy.mode) or not math.isfinite(scale) or scale <= 0.:
        raise ValueError("Unregistered episode correction or invalid scale")


@torch.no_grad()
def remember(plan: Plan, policy: Policy, scale: float) -> tuple[Memory | None, dict]:
    """Compress only the current episode. Returned diagnostics are never future inputs."""
    _validate(policy, scale)
    if not policy.keep:
        return None, {}
    x, a, k, energy, retained = plan.compress(policy, scale)
    valid = torch.arange(x.shape[1], device=x.device)[None] < k[:,None]
    memory = Memory(policy, scale, k.clone(), torch.cat((x,a),2)[valid], energy,
                    plan.start.clone(), plan.motion.double().sum(1))
    return memory, dict(rows=k, retained=retained)


def consistent(predicted: torch.Tensor, measured: torch.Tensor, scale: float) -> torch.Tensor:
    """Require a strictly smaller squared error than a zero prediction, per slot."""
    if (predicted.ndim != 2 or predicted.shape != measured.shape or not math.isfinite(scale) or scale <= 0.):
        raise ValueError("Invalid consistency evidence")
    aligned(predicted, measured)
    energy = measured.double().square().sum(1)
    return (energy > 1.e-12*scale**2) & ((predicted.double()-measured.double()).square().sum(1) < energy)


@torch.no_grad()
def revise(plan: Plan, goal: torch.Tensor, memory: Memory | None, slots: list[int],
           policy: Policy, scale: float) -> tuple[torch.Tensor, dict]:
    """Return one bounded suffix proposal using this slot's existing two nominal solves."""
    _validate(policy, scale)
    if (goal.shape != plan.start.shape or len(slots) != len(goal) or not slots
            or slots != sorted(set(slots)) or slots[0] < 0 or policy.keep != (memory is not None)
            or memory is not None and (memory.policy != policy or memory.scale != scale
                or memory.sent.shape[1] != plan.motion.shape[2] or memory.origin.shape[1] != goal.shape[1])):
        raise ValueError("Incompatible plan history")
    aligned(goal, plan.start)
    total = plan.motion.double().sum(1)
    audit = {}
    if policy.basis == "none":
        request = -.5*total
    else:
        x, a, k, energy, retained = plan.compress(policy, scale)
        audit.update(rows=k, retained=retained)
        length = 5
        if memory is not None:
            old, u, prev, old_energy, origin, sent = memory.select(slots, x.shape[1])
            audit.update(previous=prev)
            x, a = torch.cat((old,x),1), torch.cat((u,a),1)
            energy = energy+old_energy
            length = 10
        ridge = .01*(energy/length).clamp_min(1.e-12)
        xt = x.transpose(1,2)
        system = x@xt+torch.eye(x.shape[1], dtype=x.dtype, device=x.device)*ridge[:,None,None]
        coeff = torch.linalg.solve(system, a)

        def read(delta: torch.Tensor) -> torch.Tensor:
            return ((delta[:,None]@xt)@coeff)[:,0]

        request = read(goal.double()-plan.start.double())-total
        if memory is not None:
            estimate = read(plan.start.double()-origin.double())
            audit.update(estimate=estimate, passed=consistent(estimate, sent, scale))
    audit.update(requested=request)
    proposal = distribute(plan.motion, request, scale, policy.tail)
    if policy.guarded:
        proposal = torch.where(audit["passed"][:,None,None], proposal, plan.motion)
    result = plan.commands.clone()
    result[:, :, :3] = proposal
    return result, audit
