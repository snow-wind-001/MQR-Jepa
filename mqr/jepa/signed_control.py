"""Read signed cumulative command error from matched, already generated JEPA plans."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import Path, aligned
from .signed_motion import secant


@dataclass(frozen=True)
class Correction:
    """A bounded post-plan residual. The nominal JEPA predictor never sees the revision."""

    mode: str
    tail: int = 5
    gain: float = 1.
    mapping: str = "main"


MEMORIES = ("ring", "swap", "sum", "fifo", "endpoint", "visual", "command")
ARM = {m: Correction(m) for m in ("frozen", *MEMORIES, "fixed", "reverse_history", "rotate_history",
                                "wrong_history", "secant", "predicted", "opposite", "first")}
ARM["random_sign"] = Correction("fixed", mapping="random_sign")
for _m in ("ring", "fixed"):
    for _k in (10, 15, 25):
        ARM[f"{_m}_{_k}"] = Correction(_m, _k)
    ARM[_m+"_half"] = Correction(_m, gain=.5)
    ARM[_m+"_weak"] = Correction(_m, mapping="weak")


def key(path: Path, mode: str) -> torch.Tensor:
    """Each [B,H] query reads the same five raw forecasts and standardized action blocks."""
    if mode not in MEMORIES or path.issued.shape[1] != 5:
        raise ValueError("Require a full, ordered plan")
    d = path.start.shape[1]
    if mode in ("endpoint", "fifo"):
        x = torch.cat((path.steps/math.sqrt(d), path.issued/math.sqrt(path.issued.shape[2])), 2)
        return x.sum(1) if mode == "endpoint" else x.flatten(1)
    h = path.state(mode if mode in ("sum", "swap") else "ring")[0]
    if mode == "visual":
        return h[:, :d]
    if mode == "command":
        return h[:, d:]
    return h


def similarity(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A signed match in [-1,1] with a zero read on the all-zero pair."""
    if x.ndim != 2 or y.shape != x.shape:
        raise ValueError("Require one aligned key per row")
    return 2*(x*y).sum(1, keepdim=True)/(x.square()+y.square()).sum(1, keepdim=True).clamp_min(1.e-24)


def distribute(physical: torch.Tensor, error: torch.Tensor, limit: float, tail: int) -> torch.Tensor:
    """Add bounded per-step correction to the last tail of a [B,25,A] relative plan."""
    if (physical.ndim != 3 or physical.shape[1] != 25 or error.shape != physical[:, 0].shape or
            not 1 <= tail <= 25 or not math.isfinite(limit) or limit <= 0.):
        raise ValueError("Invalid signed revision")
    delta = error.double()/tail
    delta = delta*(limit/delta.norm(dim=1, keepdim=True).clamp_min(1.e-24)).clamp_max(1.)
    plan = physical.clone()
    plan[:, -tail:] = (physical[:, -tail:].double()+delta[:, None]).to(physical)
    return plan


@torch.no_grad()
def proposals(first: Path, second: Path, goal: torch.Tensor, prior_commands: torch.Tensor,
              nominal: torch.Tensor, heads: dict[str, torch.Tensor], limit: float,
              configurations: dict[str, Correction] | None = None) -> dict[str, torch.Tensor]:
    """Inputs are two original rolls, actual replan frame (second.start), target and commands."""
    if (goal.shape != first.start.shape or second.start.shape != goal.shape or
            nominal.ndim != 3 or nominal.shape != prior_commands.shape or nominal.shape[1:] != (25, 2)
            or len(nominal) != len(goal)):
        raise ValueError("Require aligned PushT solves and commands")
    aligned(first.start, second.start, goal, prior_commands, nominal)
    if configurations is None:
        configurations = ARM
    a, c = prior_commands.double().sum(1), nominal.double().sum(1)
    h = second.start.double()-first.start.double()
    query = goal.double()-second.start.double()
    scores, changed, terms = {}, {}, {}
    for name, config in configurations.items():
        m = config.mode
        if m == "frozen":
            changed[name], terms[name] = nominal, torch.zeros_like(a)
            continue
        w = heads[config.mapping]
        if (w.shape != (goal.shape[1], 2) or w.dtype != torch.float64 or w.device != goal.device or
                not torch.isfinite(w).all() or not math.isfinite(config.gain) or config.gain < 0):
            raise ValueError("Incompatible signed readout")
        base = query@w-c
        residual = a-h@w
        if m == "fixed":
            adjustment = base
        elif m == "secant":
            adjustment = secant(w, h, a, query)-c
        elif m == "first":
            adjustment = base-residual
        elif m == "predicted":
            adjustment = (goal.double()-second.endpoint.double())@w
        elif m in (*MEMORIES, "reverse_history", "rotate_history", "wrong_history", "opposite"):
            family = m if m in MEMORIES else "ring"
            if family not in scores:
                scores[family] = similarity(key(first, family).double(), key(second, family).double())
            if m == "reverse_history":
                residual = -residual
            elif m == "rotate_history":
                residual = torch.stack((-residual[:, 1], residual[:, 0]), dim=1)
            elif m == "wrong_history":
                residual = a-h.roll(h.shape[-1]//2, -1)@w
            adjustment = base+.5*scores[family]*residual
            if m == "opposite":
                adjustment = -adjustment
        else:
            raise ValueError("Unknown signed motion control")
        terms[name] = adjustment*config.gain
        changed[name] = distribute(nominal, terms[name], limit, config.tail)
    return dict(physical=torch.stack(list(changed.values())), requested=torch.stack(list(terms.values())),
                history=a-h@heads["main"], estimate=query@heads["main"],
                scores=torch.cat(list(scores.values()), 1) if scores else a[:, :0])
