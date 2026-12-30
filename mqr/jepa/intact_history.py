"""Online visual residual memory for a frozen JEPA, independent of its actor.

Real prefix observations supply five consecutive one-block innovations. A
shared-axis spherical memory combines the earlier four. The most recent is
always available separately. Fit one scalar per direction and horizon with
no gradient through the backbone, committing all slots before learning.
"""
from __future__ import annotations

import torch

from .intact_frame import FrameConfig, advance


HORIZONS = (1, 3, 5)
WRITERS = ("ring", "swap", "sum", "ema", "last")
FITS = ("recent", *WRITERS)
FRAME_WRITERS = (*WRITERS, "free", "misaligned")


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-12)


def half_turn_towards(pole: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Rotate [B,D+1] unit poles halfway toward [B,D] residuals in their spans.

    The map for a single pole also has an ordinary normalized-sum
    representation. Zero or antipodal targets leave the pole unchanged.
    """
    if (target.ndim != 2 or pole.shape != (len(target), target.size(-1)+1)
            or pole.dtype != target.dtype or pole.device != target.device):
        raise ValueError("Inconsistent memory axis")
    y = torch.cat([unit(target), torch.zeros_like(pole[:, -1:])], -1)
    inner = (pole*y).sum(-1, keepdim=True)
    tangent = y - inner*pole
    tangent = tangent - (tangent*pole).sum(-1, keepdim=True)*pole
    width = tangent.norm(dim=-1, keepdim=True)
    angle = .5*torch.atan2(width, inner)
    step = angle.cos()*pole + angle.sin()*unit(tangent)
    valid = (target.norm(dim=-1, keepdim=True) > 1e-10) & (width > 1e-10)
    return torch.where(valid, step, pole)


def residual_memory(earlier: torch.Tensor) -> dict[str, torch.Tensor]:
    """Encode [B,4,D] completed errors. All controls receive identical inputs."""
    if (earlier.ndim != 3 or earlier.size(1) != 4 or earlier.size(-1) < 1
            or not earlier.is_floating_point() or not torch.isfinite(earlier).all()):
        raise ValueError("Expected four finite earlier residuals")
    poles = earlier.new_zeros(len(earlier), earlier.size(-1)+1)
    poles[:, -1] = 1.
    results = {}
    for name, order in (("ring", (0,1,2,3)), ("swap", (0,2,1,3))):
        q = poles
        for i in order:
            q = half_turn_towards(q, earlier[:, i])
        results[name] = q[:, :-1]
    directions = unit(earlier)
    mask = earlier.norm(dim=-1, keepdim=True) > 1e-10
    directions = torch.where(mask, directions, 0.)
    ema = earlier.new_zeros(len(earlier), earlier.size(-1))
    for i in range(4):
        ema = torch.where(mask[:, i], .5*(ema+directions[:, i]), ema)
    results.update(sum=directions.sum(1), ema=ema, last=directions[:, -1])
    scale = earlier.square().sum(2).mean(1, keepdim=True).sqrt()
    return {k:unit(v)*scale for k,v in results.items()}


def write_error_frame(earlier: torch.Tensor, commands: torch.Tensor, name: str) -> torch.Tensor:
    """Bind [B,4,D] errors to [B,4,2] physical actions in a [B,D+2,2] basis."""
    if (earlier.ndim != 3 or earlier.size(1) != 4 or name not in FRAME_WRITERS
            or commands.shape != (*earlier.shape[:2], 2)
            or earlier.dtype != commands.dtype or earlier.device != commands.device
            or not earlier.is_floating_point() or not torch.isfinite(earlier).all()
            or not torch.isfinite(commands).all()):
        raise ValueError("Expected four aligned finite error and command pairs")
    basis = earlier.new_zeros(len(earlier), earlier.size(-1)+2, 2)
    basis[:, -2:] = torch.eye(2, device=earlier.device, dtype=earlier.dtype)
    cfg = FrameConfig("frame_"+(name if name in ("sum","ema","last") else "ring"))
    order = (0, 2, 1, 3) if name == "swap" else range(4)
    for i in order:
        key = earlier[:, i]
        command = commands[:, (0, 2, 1, 3)[i] if name == "misaligned" else i]
        if name == "free":
            c = unit(command)
            current = (basis @ c.unsqueeze(-1)).squeeze(-1)
            goal = torch.nn.functional.pad(unit(key), (0, 2))
            halfway = unit(current)+goal
            valid = ((command.norm(dim=-1) > 1e-6) & (key.norm(dim=-1) > 1e-6)
                     & (current.norm(dim=-1) > 1e-6) & (halfway.norm(dim=-1) > 1e-6))
            # Change only the queried response. Do not co-rotate other columns.
            delta = (unit(halfway)-current).unsqueeze(-1)*c.unsqueeze(-2)
            basis = basis + torch.where(valid[:, None, None], delta, 0.)
        else:
            basis = advance(basis, key, command, cfg)
    return basis


def read_error_frame(frame: torch.Tensor, earlier: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
    """Read [H,B,D] directions using only the first h of five recorded blocks."""
    if (future.shape != (len(earlier), 5, 2) or frame.shape != (len(earlier), earlier.size(-1)+2, 2)
            or future.dtype != frame.dtype or future.device != frame.device or not torch.isfinite(future).all()):
        raise ValueError("Invalid frame query or action horizon")
    query = torch.stack([future[:, :h].mean(1) for h in HORIZONS])
    predicted = (frame[:, :-2] @ query.unsqueeze(-1)).squeeze(-1)
    scale = earlier.square().sum(2).mean(1, keepdim=True).sqrt()
    return torch.where(predicted.norm(dim=-1, keepdim=True) > 1e-10, unit(predicted)*scale, 0.)


def choose_growth(recent: torch.Tensor, ring: torch.Tensor) -> bool:
    """Require at least 1% relative gain and six improving batches at each horizon."""
    if (recent.shape != (8, 3) or ring.shape != recent.shape or (recent < 0).any()
            or (ring < 0).any() or not torch.isfinite(recent).all() or not torch.isfinite(ring).all()):
        raise ValueError("Expected eight finite causal validation batches at each of three horizons")
    return bool(((ring.sum(0) <= .99*recent.sum(0)) & ((ring < recent).sum(0) >= 6)).all())


class OnlineVisualHistory:
    """Small multi-horizon scalar projection including matched history controls.

    Design rows are latent coordinates. For each arm and horizon, G and b
    accumulate X^T X and X^T (actual - frozen). A diagonal penalty proportional
    to each column's energy prevents the result depending on its units.
    """

    def __init__(self, *, device: str | torch.device, dtype: torch.dtype = torch.float64,
                 multi_axis: bool = False):
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Use single or double precision")
        self.multi_axis = multi_axis
        self.writers = FRAME_WRITERS if multi_axis else WRITERS
        self.fits = ("recent", *self.writers)
        self.gram = torch.zeros(len(self.fits), 3, 4, 4, device=device, dtype=dtype)
        self.rhs = torch.zeros_like(self.gram[..., 0])
        self.count = 0
        self._pending = None
        self._frozen = False

    def coefficients(self) -> torch.Tensor:
        """Return [arms,3,4] causal gains. The recent-only arm has zero fourth column."""
        diag = self.gram.diagonal(dim1=-2, dim2=-1)
        scale = diag.clamp_min(1e-24).sqrt()
        normalized = self.gram / (scale.unsqueeze(-1)*scale.unsqueeze(-2))
        penalty = .05*torch.eye(4, device=scale.device, dtype=scale.dtype)
        gains = torch.linalg.solve(normalized + penalty, (self.rhs/scale).unsqueeze(-1))
        return gains.squeeze(-1)/scale

    @torch.no_grad()
    def predict(self, past: torch.Tensor, one_step: torch.Tensor, future: torch.Tensor,
                commands: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Use [B,6,D] history, [B,5,D] forecasts and optional [B,10,2] commands."""
        if self._pending is not None:
            raise RuntimeError("Observe the previous batch before predicting another")
        if (past.ndim != 3 or past.shape[1] != 6 or not len(past)
                or one_step.shape != past[:, 1:].shape or future.shape != one_step.shape
                or any(t.device != self.gram.device or t.dtype != self.gram.dtype
                       or not torch.isfinite(t).all() for t in (past, one_step, future))):
            raise ValueError("Invalid prefix, forecast shape or device")
        p = future[:, [h-1 for h in HORIZONS]].transpose(0, 1)
        z = past[:, -1].expand_as(p)
        errors = past[:, 1:] - one_step
        most_recent = errors[:, -1].expand_as(p)
        if self.multi_axis:
            if commands is None or commands.shape != (len(past), 10, 2):
                raise ValueError("Multi-axis reading requires ten two-axis command means")
            memory = {}
            for name in self.writers:
                frame = write_error_frame(errors[:, :-1], commands[:, :4], name)
                memory[name] = read_error_frame(frame, errors[:, :-1], commands[:, 5:])
        else:
            if commands is not None:
                raise ValueError("Single-axis reading takes no command inputs")
            memory = residual_memory(errors[:, :-1])
        base = torch.stack((p-z, z, most_recent), dim=-1)
        extra = torch.stack([torch.zeros_like(z), *(memory[k].expand_as(p) for k in self.writers)])
        features = torch.cat((base.expand(len(self.fits), -1, -1, -1, -1), extra.unsqueeze(-1)), dim=-1)
        beta = self.coefficients()
        parts = features * beta[:, :, None, None, :]
        proposals = p + parts.sum(-1)
        out = {name:proposals[i].transpose(0, 1) for i,name in enumerate(self.fits)}
        out["masked"] = (p+parts[self.fits.index("ring"), ..., :3].sum(-1)).transpose(0, 1)
        if not self._frozen:
            self._pending = (p, features)
        return out

    @torch.no_grad()
    def observe(self, actual: torch.Tensor) -> None:
        """Use [B,3,D] true future images encoded only after all forecasts."""
        if self._frozen or self._pending is None:
            raise RuntimeError("No pending prediction eligible for an update")
        p, features = self._pending
        if (actual.shape != p.transpose(0, 1).shape or not torch.isfinite(actual).all()
                or actual.dtype != p.dtype or actual.device != p.device):
            raise ValueError("Mismatched or nonfinite targets")
        x = features.flatten(2, 3)
        y = (actual.transpose(0, 1)-p).flatten(1, 2)
        self.gram.add_(x.transpose(-2, -1) @ x)
        self.rhs.add_((x.transpose(-2, -1) @ y.unsqueeze(-1)).squeeze(-1))
        self.count += len(actual)
        self._pending = None

    def freeze(self) -> None:
        """Stop accepting updates before the first validation batch."""
        if self._pending is not None:
            raise RuntimeError("Cannot freeze with unfinished observations")
        self._frozen = True
