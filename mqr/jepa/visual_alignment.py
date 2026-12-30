"""Online changes of coordinates for a frozen JEPA, using row vectors.

An orthogonal change of basis preserves the input Gram matrix. Its effect
on future predictions, decoded back into the original basis, is empirical.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


TRAINABLE = ("rotation", "free", "free_sigreg", "bounded")
CONTROLS = ("normalized", "reversed", "summed")


def cayley(s: torch.Tensor) -> torch.Tensor:
    """Compute (I-S/2)^-1(I+S/2) for a finite skew matrix [D,D]."""
    if s.ndim != 2 or s.shape[0] != s.shape[1] or not torch.allclose(s, -s.T):
        raise ValueError("Expected a square skew-symmetric matrix")
    eye = torch.eye(len(s), dtype=s.dtype, device=s.device)
    return torch.linalg.solve(eye-.5*s, eye+.5*s)


def capped_unit(x: torch.Tensor, budget: float) -> torch.Tensor:
    """Normalize nonzero gradients without amplifying numerical silence."""
    if budget <= 0 or not torch.isfinite(x).all():
        raise ValueError("Nonpositive budget or nonfinite gradient")
    return x * (budget / torch.linalg.vector_norm(x).clamp_min(1e-8))


@dataclass(frozen=True)
class FrameScale:
    """A single positive scale and a fixed visual center, learned on a prefix."""

    center: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def from_prefix(cls, prefix: torch.Tensor) -> FrameScale:
        if prefix.ndim != 3 or len(prefix) < 1 or not torch.isfinite(prefix).all():
            raise ValueError("Expected finite [batch, history, D] frames")
        p = prefix.detach().to(dtype=torch.float64)
        center = p.mean((0, 1))
        scale = (p-center).square().mean().sqrt()
        if not scale > 1e-8:
            raise ValueError("The prefix contains no variation")
        return cls(center, scale)

    def encode(self, x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        return ((x.double() - self.center) / self.scale) @ matrix

    def decode(self, y: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        inverse = torch.linalg.pinv(matrix, rtol=1e-6)
        return (y.double() @ inverse) * self.scale + self.center


class VisualAlignment:
    """One persistent [D,D] matrix for each view and trajectory stream.

    The two optional order controls are updated from the actual increments
    without saving the history. They never enter the gradient computation.
    """

    def __init__(self, scale: FrameScale, mode: str, *, step: float = .2):
        if mode not in TRAINABLE or not 0 < step <= 1:
            raise ValueError("Unknown adaptation or invalid step")
        self.mode = mode
        self.scale = scale
        self.step = step
        self.updates = 0
        self.frozen = False
        self.matrix = torch.eye(len(scale.center), device=scale.center.device, dtype=torch.float64)
        if mode == "rotation":
            self.reverse = self.matrix.clone()
            self.total = torch.zeros_like(self.matrix)

    @torch.no_grad()
    def apply_gradient(self, gradient: torch.Tensor) -> None:
        """Commit one completed-batch gradient, with no access to future frames."""
        if self.frozen:
            raise RuntimeError("Alignment has been frozen")
        if gradient.shape != self.matrix.shape:
            raise ValueError("Gradient shape must match alignment")
        g = gradient.double()
        if self.mode == "rotation":
            local = self.matrix.T @ g
            skew = capped_unit((local.T-local)*.5, self.step)
            increment = cayley(skew)
            new = self.matrix @ increment
            self.reverse = increment @ self.reverse
            self.total = self.total + skew
        else:
            new = self.matrix - capped_unit(g, self.step)
            if self.mode == "bounded":
                u, value, vh = torch.linalg.svd(new, full_matrices=False)
                new = (u * value.clamp(.8, 1.25)) @ vh
        self.matrix = new
        self.updates += 1

    @torch.no_grad()
    def controls(self) -> dict[str, torch.Tensor]:
        if self.mode != "rotation":
            raise RuntimeError("Only an ordered rotation has order controls")
        return {"normalized": torch.eye(len(self.matrix), device=self.matrix.device, dtype=self.matrix.dtype),
                "reversed": self.reverse, "summed": cayley(self.total)}

    def freeze(self) -> None:
        self.frozen = True


def adjacent(model, z: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    """From [B,T+1,D] and [B,T,A], predict T next frames, with at most three inputs."""
    if (z.ndim != 3 or command.ndim != 3 or z.shape[0] != command.shape[0]
            or z.shape[1] != command.shape[1]+1 or z.shape[1] < 4):
        raise ValueError("Inconsistent observation and command windows")
    u = model.action_encoder(command)
    first = model.predict(z[:, :3], u[:, :3])
    if command.shape[1] == 3:
        return first
    histories = [slice(i-2, i+1) for i in range(3, command.shape[1])]
    tail = model.predict(torch.cat([z[:, s] for s in histories]),
                         torch.cat([u[:, s] for s in histories]))[:, -1]
    tail = tail.reshape(len(histories), len(z), -1).transpose(0, 1)
    return torch.cat([first, tail], 1)


def observe_alignment(model, adapter: VisualAlignment, z: torch.Tensor, command: torch.Tensor,
                      regularizer=None) -> dict[str, float]:
    """Refine coordinates once on observed transitions, leaving all JEPA weights frozen."""
    if adapter.frozen:
        raise RuntimeError("Cannot train after freeze")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("A frozen eval-mode JEPA is required")
    if (adapter.mode == "free_sigreg") != (regularizer is not None):
        raise ValueError("Only the SIGReg control uses a regularizer")
    w = adapter.matrix.detach().requires_grad_(True)
    encoded = adapter.scale.encode(z.detach(), w).float()
    pred = adjacent(model, encoded, command.detach())
    mse = (pred-encoded[:, 1:]).square().mean()
    reg = regularizer(encoded.transpose(0, 1)) if regularizer is not None else mse.new_zeros(())
    grad, = torch.autograd.grad(mse+.03*reg, w)
    adapter.apply_gradient(grad)
    return {"prediction_loss": float(mse.detach()), "sigreg": float(reg.detach()),
            "gradient_norm": float(grad.norm())}
