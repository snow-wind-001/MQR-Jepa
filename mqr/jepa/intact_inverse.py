"""Infer one bounded motor correction from a completed visual JEPA rollout.

Store a thin joint orthogonal frame during the first Direct plan. The next
real image identifies at most one directional response. Estimate a residual
operator before seeing any second-plan actions, then apply it in physical
coordinates. All slots are private. No cross-episode statistics are fitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import torch

from .intact_frame import FrameConfig, FrameFeedback, FrameState, FrameWriter, nbytes, norm

MODES = ("inverse_ring", "inverse_swap", "inverse_sum", "inverse_last",
         "inverse_parallel", "inverse_cross", "inverse_isotropic",
         "inverse_scalar", "inverse_command", "inverse_goal", "inverse_reverse")
NO_FRAME = ("inverse_scalar", "inverse_command", "inverse_goal")


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    return {p: sha256((root / p).read_bytes()).hexdigest()
            for p in ("mqr/jepa/intact_inverse.py", "experiments/mqr_jepa_intact_inverse.py")}


@dataclass(frozen=True)
class InverseConfig:
    """All dampings are relative to the source of the measured response."""

    mode: str
    gain: float = .5
    ridge: float = .05
    min_fraction: float = .01
    max_relative: float = .35
    step: float = .5
    sources: dict = field(default_factory=source_hashes)

    def __post_init__(self) -> None:
        if (self.mode not in MODES or not 0 <= self.gain <= 1 or not 0 < self.ridge <= 1
                or not 0 <= self.min_fraction <= 1 or not 0 < self.max_relative < 1 or not 0 < self.step <= 1):
            raise ValueError("Invalid inverse correction or trust bounds")

    def writer_config(self) -> FrameConfig:
        kind = {"inverse_swap": "frame_swap", "inverse_sum": "frame_sum",
                "inverse_last": "frame_last"}.get(self.mode, "frame_ring")
        return FrameConfig(kind, gain=self.gain, step=self.step)


def estimate(prior: FrameState, actual: torch.Tensor, mean_command: torch.Tensor,
             cfg: InverseConfig) -> tuple[torch.Tensor, dict]:
    """Return [B,A,A] corrections with spectral norm at most max_relative.

    Project both endpoints using the *same* visible frame, with unit
    Frobenius norm even for accumulator controls. A small visible response
    cannot identify a correction and is left exactly unchanged.
    """
    n, width = prior.start.shape
    axes = prior.frame.size(-1)
    if (axes not in (2, 3) or prior.frame.shape != (n, width + axes, axes)
            or actual.shape != prior.start.shape or mean_command.shape != (n, axes)
            or not all(torch.isfinite(t).all() for t in (
                prior.start, prior.end, prior.goal, prior.frame, actual, mean_command))):
        raise ValueError("Invalid calibration batch or frame dimensions")
    origin = prior.start
    x = (prior.goal if cfg.mode == "inverse_goal" else prior.end) - origin
    y = actual - origin
    scale = x.square().sum(1, keepdim=True)
    eligible = scale > 1e-10
    eye = torch.eye(axes, device=x.device, dtype=x.dtype).expand(n, -1, -1)
    if cfg.mode in NO_FRAME:
        p, q = x, y
    else:
        visible = prior.frame[:, :width]
        strength = torch.linalg.vector_norm(visible, dim=(1, 2))[:, None]
        eligible = eligible & (strength > 1e-6)
        basis = visible / strength.clamp_min(1e-6).unsqueeze(-1)
        p, q = torch.bmm(torch.stack([x, y], dim=1), basis).unbind(1)
    power = p.square().sum(1, keepdim=True)
    fraction = power / scale.clamp_min(1e-12)
    eligible = eligible & (fraction >= cfg.min_fraction) & (power > 1e-12)
    residual = p - q
    dot = (residual * p).sum(1, keepdim=True)
    ridge = power + cfg.ridge*scale
    rate = cfg.gain / ridge.clamp_min(1e-12)
    if cfg.mode in ("inverse_command", "inverse_goal"):
        amplitude = norm(mean_command)
        eligible = eligible & (amplitude > 1e-6)
        direction = mean_command / amplitude.clamp_min(1e-6)
        operator = (rate*dot)[:, :, None] * (direction[:, :, None] * direction[:, None, :])
        spectral = (rate*dot).abs()
    elif cfg.mode in ("inverse_scalar", "inverse_isotropic"):
        operator = (rate*dot)[:, :, None] * eye
        spectral = (rate*dot).abs()
    else:
        parallel = (dot / power.clamp_min(1e-12)) * p
        if cfg.mode == "inverse_parallel":
            residual = parallel
        elif cfg.mode == "inverse_cross":
            residual = residual - parallel
        elif cfg.mode == "inverse_reverse":
            residual = -residual
        operator = (rate*residual).unsqueeze(2)*p.unsqueeze(1)
        spectral = rate*norm(residual)*norm(p)
    clip = cfg.max_relative / spectral.clamp_min(cfg.max_relative)
    result = torch.where(eligible.unsqueeze(2), clip.unsqueeze(2)*operator, 0.)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite command correction")
    return result, {
        "projection_fraction": fraction[:, 0].tolist(), "eligible": eligible[:, 0].tolist(),
        "limited": (eligible & (spectral > cfg.max_relative))[:, 0].tolist(),
        "spectral": torch.where(eligible, spectral*clip, 0.)[:, 0].tolist(),
        "uses_frame": cfg.mode not in NO_FRAME, "uses_forecast": cfg.mode != "inverse_goal",
    }


class InverseFeedback(FrameFeedback):
    """Two calls only. A single observation precedes identification and actuation."""

    def __init__(self, config: InverseConfig, mean, scale) -> None:
        super().__init__(config.writer_config(), mean, scale)
        self.inverse = config
        self.command: torch.Tensor | None = None
        self.correction: torch.Tensor | None = None
        self.metrics: dict = {}
        self.second_blocks = 0
        self.writer_bytes = 0

    def begin(self, current: torch.Tensor, goal: torch.Tensor, horizon: int, slots: list[int]) -> None:
        if self.prior is None:
            super().begin(current, goal, horizon, slots)
            return
        if (self.closed or self.correction is not None or horizon != 5 or not slots
                or len(slots) != len(current) or len(set(slots)) != len(slots)
                or not set(slots) <= set(self.slots) or self.command is None):
            raise ValueError("Expected the same live slots at the second and last solve")
        index = {s: i for i, s in enumerate(self.slots)}
        idx = torch.tensor([index[s] for s in slots], device=current.device)
        self.prior = self.prior.select(idx)
        self.command = self.command.index_select(0, idx)
        if not torch.allclose(self.prior.goal, goal, rtol=1e-4, atol=1e-4):
            raise ValueError("Different goal on the second solve")
        self.slots = list(slots)
        self.correction, self.metrics = estimate(self.prior, current, self.command, self.inverse)

    def write(self, prediction: torch.Tensor, commands: torch.Tensor) -> None:
        if self.correction is None:
            super().write(prediction, commands)
        elif not self.closed and self.second_blocks < 5 and len(prediction) == len(self.slots):
            self.second_blocks += 1
        else:
            raise ValueError("Too many or misaligned blocks")

    def finish(self, plan: torch.Tensor, slots: list[int], log: dict) -> torch.Tensor:
        if (self.closed or slots != self.slots or plan.shape != (len(slots), 5, 5*len(self.mean))
                or not len(slots)):
            raise ValueError("Invalid nominal plan")
        first = self.prior is None
        if first:
            if self.writer is None:
                raise ValueError("First plan has no predictions")
            self.prior = self.writer.seal()
            self.command = self.raw(plan)[:, :, :self.axes].mean(1)
            self.writer_bytes = self.writer.nbytes()
            self.writer = None
            log["inverse_writer_bytes"] = self.writer_bytes
        if self.prior is None or self.command is None:
            raise RuntimeError("Missing first-plan memory")
        size = self.prior.nbytes() + nbytes(self.command)
        log["inverse_state_bytes"] = size
        log["forecast_bytes"] += size
        if self.inverse.mode not in ("inverse_sum", "inverse_last"):
            gram = self.prior.frame.transpose(1, 2) @ self.prior.frame
            eye = torch.eye(self.axes, device=gram.device, dtype=gram.dtype)
            log["max_inverse_gram_error"] = float((gram-eye).abs().max())
        if first:
            return plan
        if self.correction is None or self.second_blocks != 5:
            raise ValueError("Incomplete second horizon")
        log.update(self.metrics)
        log["correction_bytes"] = nbytes(self.correction)
        log["response_matrix"] = self.correction.tolist()
        log["online_updates"] = len(plan) if self.inverse.gain else 0
        log["nonzero_updates"] = int((self.correction != 0).any(dim=(1, 2)).sum())
        u = self.raw(plan)[..., :self.axes]
        addition = torch.bmm(u, self.correction.transpose(1, 2))
        result = plan.clone().reshape(len(plan), -1, len(self.mean))
        result[..., :self.axes] += addition / self.scale[:self.axes]
        self.closed = True
        self.prior = self.command = self.correction = None
        return result.reshape_as(plan)
