"""Fixed-target controls for online calibration in frozen visual coordinates."""
from __future__ import annotations

import torch

from .visual_alignment import VisualAlignment, adjacent


CONTROL_SPECS = {
    "fixed_free": ("free", .2),
    "fixed_rotation": ("rotation", .2),
    "fixed_bounded": ("bounded", .2),
    "fixed_free_small": ("free", .05),
    "moving_free_small": ("free", .05),
    "moving_sigreg02": ("free_sigreg", .2),
}


def training_loss(model, normalized: torch.Tensor, actions: torch.Tensor, matrix: torch.Tensor,
                  fixed: bool) -> torch.Tensor:
    """Differentiate through both transformations, never through the observations."""
    z = normalized.detach() @ matrix
    encoded_prediction = adjacent(model, z.float(), actions.detach())
    if not fixed:
        return (encoded_prediction - z[:, 1:].float()).square().mean()
    flat = encoded_prediction.double().flatten(0, 1)
    restored = torch.linalg.solve(matrix.T, flat.T).T.reshape_as(encoded_prediction)
    return (restored - normalized[:, 1:].detach()).square().mean()


def observe_control(model, adapter: VisualAlignment, name: str, z: torch.Tensor,
                    actions: torch.Tensor, sigreg=None) -> dict[str, float]:
    """One update from a complete history including all realized targets."""
    if adapter.frozen or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Require an active adapter and frozen, eval-mode predictor")
    if CONTROL_SPECS.get(name) != (adapter.mode, adapter.step):
        raise ValueError("Control and update setting disagree")
    if (name == "moving_sigreg02") != (sigreg is not None):
        raise ValueError("Only the SIGReg control needs regularization")
    w = adapter.matrix.detach().requires_grad_(True)
    x = (z.detach().double()-adapter.scale.center) / adapter.scale.scale
    mse = training_loss(model, x, actions, w, name.startswith("fixed_"))
    reg = sigreg((x@w).float().transpose(0, 1)) if sigreg is not None else mse.new_zeros(())
    grad, = torch.autograd.grad(mse+.02*reg, w)
    adapter.apply_gradient(grad)
    return {"loss": float(mse.detach()), "regularizer": float(reg.detach()),
            "grad_norm": float(grad.norm())}
