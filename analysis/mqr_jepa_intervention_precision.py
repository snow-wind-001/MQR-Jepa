"""Separate local calibration, native floating-point replay and real-valued identities."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from analysis import mqr_jepa_intervention_reference as reference
from analysis.mqr_jepa_intact_audit import check


def adjustment(start: torch.Tensor, path: torch.Tensor, u: torch.Tensor, weights: dict,
               kind: str, mode: str) -> torch.Tensor:
    """Rebuild the last adjustment directly from the reference state and fifth event."""
    _, states = reference.predict(start, path, u, weights, kind, mode)
    s = weights["scale"]
    event = torch.cat((start/s[0], path[:, -1]/s[1], (path[:, -1]-path[:, -2])/s[2], u[:, -1]), 1)
    feature = (event@weights["input.weight"].T+weights["input.bias"]).tanh()
    local = states[:, -1]-weights["origin"]
    return (torch.cat((feature, local, feature*local), 1)@weights["output.weight"].T)*s[3]


def local(net, x: torch.Tensor, forecast: torch.Tensor, command: torch.Tensor,
          operation: str, goal: torch.Tensor) -> dict:
    """Check separate [B,5,D] and [B,5,A] Jacobian products, including stopped edges."""
    p = forecast.detach().requires_grad_()
    u = command.detach().requires_grad_()
    ref = adjustment(x, p, u, net.state_dict(), net.kind, operation)
    exact = net(x, p, u, operation).adjustment[:, -1]
    expected, measured = [ref], [exact]
    for c in (p[:, -1].detach()+exact.detach()-goal, p[:, -1].detach()-goal, exact.detach()):
        expected.extend(torch.autograd.grad(ref, (p,u), c, retain_graph=True))
        measured.extend(torch.autograd.grad(exact, (p,u), c, retain_graph=True))
    check(all(torch.allclose(a, b, rtol=4.e-5, atol=4.e-5) for a,b in zip(expected, measured)),
          "Incorrect local calibration or input derivative")
    gaps = [float((a.detach()-b.detach()).abs().max()) for a,b in zip(expected, measured)]
    return dict(value=gaps[0], path=max(gaps[1::2]), explicit=max(gaps[2::2]))


class DoubleCommand(torch.nn.Module):
    """The upstream Embedder casts to fp32. Reconstruct its 1x1 projection in fp64."""

    def __init__(self, encoder):
        super().__init__()
        m = encoder.patch_embed
        check(isinstance(m, torch.nn.Conv1d) and m.kernel_size==(1,) and m.groups==1 and
              m.stride==(1,) and m.padding==(0,) and m.dilation==(1,) and m.bias is not None,
              "Not a pointwise affine projection")
        self.register_buffer("weight", m.weight.detach()[:, :, 0].double())
        self.register_buffer("bias", m.bias.detach().double())
        self.embed = deepcopy(encoder.embed).double().eval().requires_grad_(False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.embed(F.linear(u, self.weight, self.bias))


def double_path(model) -> SimpleNamespace:
    return SimpleNamespace(action_encoder=DoubleCommand(model.action_encoder),
        predictor=deepcopy(model.predictor).double().eval().requires_grad_(False),
        pred_proj=deepcopy(model.pred_proj).double().eval().requires_grad_(False),
        predict_residual=model.predict_residual)


def row_errors(delta: np.ndarray, bound: float | np.ndarray) -> dict:
    check(np.isfinite(delta).all(), "Nonfinite diagnostic")
    high = np.abs(delta)
    mask = high > bound
    return dict(rows=len(delta), failed=np.flatnonzero(mask.any((1,2))).tolist(),
                max_error=float(high.max()), per_block=high.max((0,2)).tolist(),
                failures_by_block=mask.any(2).sum(0).tolist())


def compare_routes(gradients: dict, term: np.ndarray) -> dict:
    """Retain exact original inequalities per row, for unprojected derivatives."""
    g = gradients
    a = g["ring"]-g["slope"]-g["value"]+g["backward"]-term
    b = g["ring"]-g["path"]-g["command"]+g["value"]
    c = (g["ring"]-g["cut"])[:, -1:]
    r = dict(mixed=row_errors(a, 5.e-5+5.e-5*np.abs(term)),
             via=row_errors(b, np.nextafter(5.e-5, 0.)),
             final=row_errors(c, np.nextafter(1.e-5, 0.)))
    r["passed"] = not any(t["failed"] for t in r.values())
    return r


@torch.enable_grad()
def high_precision(model, net, views: dict, submitted: dict, nominal, step) -> dict:
    """Re-run all five JEPA positions on the same input at double precision, for diagnosis."""
    device = next(net.parameters()).device
    x, goal, u = [torch.tensor(views[k], device=device, dtype=torch.float64)
                  for k in ("start","goal","commands")]
    u.requires_grad_()
    p = nominal(double_path(model), x, u)
    check(p.dtype==torch.float64 and p.shape==views["path"].shape, "Unexpected double path")
    params = {k:v.double() for k,v in net.state_dict().items()}
    def delta(path, command, op="keep"):
        return adjustment(x, path, command, params, net.kind, op)
    d, y = delta(p, u), p[:, -1]
    def jacobian_product(value, residual):
        grad, = torch.autograd.grad(value, u, residual.detach(), retain_graph=True)
        return grad.detach().cpu().numpy()
    g, drift = {}, {}
    for name, v in (("backward", y), ("value", y+d.detach()), ("slope", y+(d-d.detach())),
                    ("ring", y+d), ("path", y+delta(p, u.detach())),
                    ("command", y+delta(p.detach(), u)), ("cut", y+delta(p, u, "cut"))):
        g[name] = jacobian_product(v, v-goal)
        expected = submitted[name]
        energy = .5*(v.detach()-goal).square().sum(1).cpu().numpy()
        reference_step = step(g[name], energy, "blocks")
        move = (reference_step-expected["step"]).reshape(len(u), -1)
        diff = np.linalg.norm(move, axis=1)
        drift[name] = dict(gradient=float(abs(g[name]-expected["gradient"]).max()),
                           step_max=float(diff.max()), step_sum=float(diff.sum()),
                           changed=int((diff>1.e-4).sum()))
    checks = compare_routes(g, jacobian_product(d, d))
    check(checks["passed"] and all(checks[k]["max_error"]<1.e-9 for k in ("mixed","via","final")),
          "Real-valued derivative identities failed at high precision")
    return dict(identities=checks, drift=drift,
                trajectory=float(abs(p.detach().cpu().numpy()-views["path"]).max()))
