"""Independent projected JEPA derivatives, explicit trigonometric states and ridge solves."""
from __future__ import annotations

import numpy as np
import torch

from analysis import mqr_jepa_kernel_reference as raw
from analysis import mqr_jepa_temporal_reference as reference
from analysis.mqr_jepa_intact_audit import check

CENTER = np.eye(5) - .2
FIELDS = {"actions", "step", "displacement", "gradient", "response", "weights", "shrink",
          "beta", "factor", "error"}


def coordinates(traj: tuple, mode: str) -> np.ndarray:
    """Trigonometric reconstruction from prefixes [B,6,D] and commands [B,5,5*A]."""
    h = reference.prefix_features(*traj, "ring" if mode == "drop" else mode)
    trace = CENTER @ h
    return trace / np.maximum(np.linalg.norm(trace, axis=(1, 2), keepdims=True), .25)


def innovation(traj: tuple, goal: np.ndarray, context: tuple | None) -> tuple:
    """Reconstruct the measured endpoint, ignoring the stored beta and clipping factor."""
    z, _ = traj
    error = z[:, -1]-goal
    if context is None:
        return error, np.zeros(len(z)), np.ones(len(z))
    old, prior, live, variant = context
    if variant.feedback == "off":
        return error, np.zeros(len(z)), np.ones(len(z))
    mode = variant.read_key or variant.first
    k, q = coordinates(old, mode)[live], coordinates(traj, mode)
    beta = np.sum(k*q, axis=(1, 2))/(1.+np.linalg.norm(k, axis=(1, 2))**2)
    end = old[0][live, -1].astype(float)
    if variant.feedback != "nominal":
        end += prior["displacement"][live]
    if variant.feedback == "fixed":
        beta.fill(.25)
    elif variant.feedback == "negative":
        beta *= -1.
    delta = (z[:, 0]-end)*beta[:, None]
    length = np.linalg.norm(delta, axis=1)
    radius = np.linalg.norm(error.astype(float), axis=1)*.5
    ratio = np.minimum(1., np.divide(radius, length, where=length>0., out=np.ones_like(length)))
    return error+(delta*ratio[:, None]).astype(error.dtype), beta, ratio


def basis(traj: tuple, gradient: np.ndarray, mode: str) -> np.ndarray:
    n = len(gradient)
    blocks = gradient.astype(float).reshape(n, 5, 5, -1).sum(2)/5.
    common = np.broadcast_to(blocks.mean(1, keepdims=True), blocks.shape)
    deviation = CENTER @ blocks
    if mode == "common":
        deviation.fill(0.)
    elif mode != "plain":
        t = coordinates(traj, mode)
        deviation = t @ (t.transpose(0, 2, 1) @ deviation)
    directions = []
    for value in (common, deviation):
        x = np.repeat(value, 5, axis=1).reshape(n, -1)
        size = np.linalg.norm(x, axis=1, keepdims=True)
        directions.append(np.divide(x, size, where=size>1.e-6, out=np.zeros_like(x)))
    result = np.stack(directions, -1)
    check(np.all(np.abs((result[:, :, 0]*result[:, :, 1]).sum(1)) < 1.e-9),
          "Non-orthogonal action directions")
    return result.reshape(*gradient.shape, 2).astype(gradient.dtype)


def regress(traj: tuple, error: np.ndarray, x: np.ndarray, y: np.ndarray, mode: str) -> dict:
    """Solve independent augmented least squares systems, then apply a common radius."""
    coefficients = []
    for matrix, target in zip(y.astype(float), error.astype(float), strict=True):
        penalty = max(.5*np.linalg.norm(matrix)**2, 1.e-12)
        augmented = np.vstack((matrix, np.sqrt(penalty)*np.eye(2)))
        coefficients.append(np.linalg.lstsq(augmented, -np.r_[target, 0., 0.], rcond=None)[0])
    w = np.stack(coefficients)
    motor = np.einsum("bijk,bk->bij", x.astype(float), w)
    peak = np.linalg.norm(motor.reshape(len(w), 25, -1), axis=2).max(1)
    shrink = np.minimum(1., .2/np.maximum(1.e-30, peak))
    w *= shrink[:, None]
    if mode == "drop":
        w[:, 1] = 0.
    d = np.einsum("bdk,bk->bd", y.astype(float), w)
    step = np.einsum("bijk,bk->bij", x.astype(float), w).astype(x.dtype)
    return dict(weights=w, shrink=shrink, displacement=d, step=step, actions=traj[1]+step)


@torch.enable_grad()
def independent(model, traj: tuple, error: np.ndarray, mode: str, device: str) -> tuple:
    """Rebuild each window and differentiate a scalar objective and two independent JVPs."""
    z, u = [torch.as_tensor(x, device=device) for x in traj]
    u = u.detach().requires_grad_()
    path = raw.graph(model, z[:, 0], u)
    check(torch.equal(path, z), "Nominal predictions disagree")
    residual = torch.as_tensor(error, device=device)
    objective = .5*((path[:, -1]-path[:, -1].detach())+residual).square().sum()
    derivative, = torch.autograd.grad(objective, u)
    g = derivative.detach().cpu().numpy()
    d = basis(traj, g, mode)
    def end(control):
        return raw.graph(model, z[:, 0], control)[:, -1]
    columns = []
    for axis in np.moveaxis(d, -1, 0):
        value, tangent = torch.autograd.functional.jvp(end, u, torch.as_tensor(axis, device=device))
        check(torch.equal(value, z[:, -1]), "JVP changed the nominal proposal")
        columns.append(tangent.cpu().numpy())
    return g, d, np.stack(columns, -1)


def gap(x: np.ndarray, y: np.ndarray, name: str, *, atol: float = 1.e-7, rtol: float = 1.e-4) -> float:
    check(x.shape == y.shape and x.dtype == y.dtype and np.isfinite(x).all() and np.isfinite(y).all(),
          "Invalid response field "+name)
    norm = lambda a: np.linalg.norm(a.astype(float).reshape(len(a), -1), axis=1)
    distance = norm(x-y)
    check((distance<=atol+rtol*norm(y)).all(), f"Different {name}, gap {distance.max()}")
    return float(distance.max())


def verify(model, traj: tuple, goal: np.ndarray, plan: dict, mode: str,
           context: tuple | None, device: str = "cuda") -> dict:
    """Check both a numerical replica and a reconstruction from the submitted derivatives."""
    expected = {"actions"} if mode == "direct" else FIELDS
    check(set(plan)==expected, "Unexpected plan tensors")
    if mode == "direct":
        check(np.array_equal(plan["actions"], traj[1]), "Direct proposal changed")
        return {}
    error, beta, factor = innovation(traj, goal, context)
    gaps = {k:gap(plan[k], x, k, atol=1.e-11, rtol=1.e-9) for k,x in
            (("beta", beta), ("factor", factor), ("error", error))}
    g, d, y = independent(model, traj, error, mode, device)
    gaps.update(gradient=gap(plan["gradient"], g, "gradient"),
                response=gap(plan["response"], y, "response"))
    complete = regress(traj, error, d, y, mode)
    for name, field in complete.items():
        gaps[name] = gap(plan[name], field, name)
    check(np.array_equal(plan["actions"], traj[1]+plan["step"]), "Deliveries disagree with increments")
    submitted = basis(traj, plan["gradient"], mode)
    replay = regress(traj, error, submitted, plan["response"], mode)
    for name in ("weights", "shrink", "displacement", "step"):
        gap(plan[name], replay[name], name+" conditioned on recorded response", atol=1.e-10, rtol=1.e-8)
    peak = np.linalg.norm(plan["step"].reshape(len(error), 25, -1), axis=2).max(1)
    before = np.linalg.norm(error.astype(float), axis=1)**2
    after = np.linalg.norm(error+plan["displacement"], axis=1)**2
    check(np.all(peak <= .200001) and np.all(np.abs(beta) <= .500000000001)
          and (mode == "drop" or np.all(after <= before+1.e-10)), "Unbounded or invalid local step")
    y0, y1 = np.moveaxis(plan["response"].astype(float), -1, 0)
    denominator = np.linalg.norm(y0, axis=1)*np.linalg.norm(y1, axis=1)
    cosine = np.divide((y0*y1).sum(1), denominator, out=np.zeros(len(y0)), where=denominator>0)
    step = plan["step"].astype(float)
    common = step.mean(1, keepdims=True)
    return dict(gaps=gaps, beta=beta.tolist(), clip=factor.tolist(), shrink=plan["shrink"].tolist(),
                common=(5.*(common**2).sum((1, 2))).tolist(),
                temporal=((step-common)**2).sum((1, 2)).tolist(),
                linear_gain=(before-after).tolist(), cosine=cosine.tolist(),
                both=(denominator>0).tolist(), changed=int((peak>0.).sum()))
