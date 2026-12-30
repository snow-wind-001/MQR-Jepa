"""Independent audit of the temporal metric and readout using explicit rotations."""
from __future__ import annotations

import numpy as np
import torch

from analysis import mqr_jepa_kernel_reference as prior
from analysis.mqr_jepa_intact_audit import check


def prefix_features(z: np.ndarray, u: np.ndarray, mode: str) -> np.ndarray:
    """Explicit trigonometric plane rotation for every prefix separately, including a delayed swap."""
    b, _, d = z.shape
    a = u.shape[-1] // 5
    v = np.diff(z.astype(float), axis=1)/np.sqrt(d*2.)
    m = u.astype(float).reshape(b, 5, 5, a).sum(2)/(5.*np.sqrt(a*2.))
    q = np.concatenate((v, m), -1)
    if mode == "none":
        return np.empty((b, 5, 0))
    if mode == "constant":
        return np.ones((b, 5, 1))
    keys = []
    for length in range(1, 6):
        if mode in ("ring", "swap"):
            order = list(range(length))
            if mode == "swap" and length >= 3:
                order[1], order[2] = 2, 1
            h = np.zeros((b, d+a))
            s = np.ones((b, 1))
            for j in order:
                vec = q[:, j]
                norm = np.linalg.norm(vec, axis=1, keepdims=True)
                theta = np.arctan(norm)
                axis = np.divide(vec, norm, out=np.zeros_like(vec), where=norm>0.)
                r = np.sum(h*axis, 1, keepdims=True)
                h = h + (r*np.cos(theta) + s*np.sin(theta) - r)*axis
                s = s*np.cos(theta) - r*np.sin(theta)
            key = np.concatenate((h, s), 1)
        else:
            if mode in ("full", "lag"):
                feature = np.zeros_like(q)
                prefix = q[:, :length]
                feature[:, :length] = prefix if mode == "full" else prefix[:, ::-1]
                h = feature.reshape(b, -1)
            elif mode == "instant":
                h = q[:, length-1]
            else:
                check(mode == "sum", "Unknown representation")
                h = q[:, :length].sum(1)
            key = np.column_stack((h, np.ones(b)))
            key /= np.linalg.norm(key, axis=1, keepdims=True)
        keys.append(key)
    return np.stack(keys, 1)


def readout(old: tuple, current: tuple, slots: list, goal: np.ndarray, mode: str, setting: str) -> tuple:
    old_z, old_u = old
    z, u = current
    if setting == "off":
        return np.zeros(len(u)), np.ones(len(u)), np.zeros_like(goal, dtype=float)
    support = prefix_features(old_z[slots], old_u[slots], mode)[:, -1, :-1]
    query = prefix_features(z, u, mode)[:, -1, :-1]
    if setting == "fixed":
        coeff = np.full(len(u), .25)
    else:
        check(setting in ("negative", "learn"), "Unknown readout")
        coeff = np.einsum("ij,ij->i", support, query) / (np.linalg.norm(support, axis=1)**2+1.)
        if setting == "negative":
            coeff *= -1.
    change = (z[:, 0].astype(float) - old_z[slots, -1])*coeff[:, None]
    size = np.linalg.norm(change, axis=1)
    radius = np.linalg.norm((z[:, -1]-goal).astype(float), axis=1)*.5
    factor = np.minimum(1., np.divide(radius, size, out=np.ones_like(size), where=size>0))
    return coeff, factor, factor[:, None]*change


def correction(gradient: np.ndarray, energy: np.ndarray, h: np.ndarray) -> tuple:
    """Evaluate as B + H(HᵀB) then compute the linear objective change from its definition."""
    b = len(gradient)
    raw = gradient.astype(float).reshape(b, 5, 5, -1)
    mean = np.sum(raw,axis=2)/5.
    d = mean + h @ (h.transpose(0, 2, 1) @ mean)
    unfolded = np.repeat(d[:, :, None], 5, axis=2)
    work = np.sum(unfolded*raw, axis=(1, 2, 3))
    limit = np.linalg.norm(d, axis=-1).max(1)
    result = np.zeros_like(unfolded)
    hits = np.zeros(len(d), bool)
    for i in range(b):
        if np.linalg.norm(mean[i])**2*5 <= 1.e-12 or energy[i] <= 0:
            continue
        check(work[i] > 0. and limit[i] > 0., "Not a descent direction")
        eta = energy[i]/(2.*work[i])
        hits[i] = eta*limit[i] >= .2
        result[i] = -unfolded[i]*min(eta, .2/limit[i])
    return result.reshape(gradient.shape).astype(gradient.dtype), work, hits


@torch.enable_grad()
def vjp(model, z: np.ndarray, u: np.ndarray, goal: np.ndarray, delta: np.ndarray,
        device: str) -> tuple:
    action = torch.as_tensor(u, device=device).requires_grad_()
    path = prior.graph(model, torch.as_tensor(z[:, 0], device=device), action)
    check(np.array_equal(path.detach().cpu().numpy(), z), "Different JEPA trajectory")
    error = (path[:, -1].detach()-torch.as_tensor(goal, device=device)
             + torch.as_tensor(delta, device=device, dtype=path.dtype))
    gradient, = torch.autograd.grad(path[:, -1], action, error)
    return gradient.cpu().numpy(), (.5*error.square().sum(1)).cpu().numpy()


def verify_step(plan: dict, z: np.ndarray, u: np.ndarray, mode: str, independent: tuple) -> dict:
    h = prefix_features(z, u, mode)
    observed, loss = plan["gradient"], plan["loss"]
    slope, objective = independent
    b = len(observed)
    norm = lambda x: np.linalg.norm(x.astype(float).reshape(b, -1), axis=1)
    diff = norm(observed-slope)
    check((diff <= 1.e-7 + 1.e-4*norm(slope)).all() and np.allclose(loss, objective, atol=1.e-7, rtol=1.e-6),
          "Different first derivative or objective")
    step, work, capped = correction(observed, loss, h)
    exact, _, _ = correction(slope, objective, h)
    actual = plan["step"]
    delivered = plan["actions"]
    gap = norm(actual-exact)
    check(np.allclose(plan["work"], work, rtol=1.e-11, atol=1.e-10) and np.array_equal(capped, plan["capped"])
          and np.allclose(actual, step, rtol=1.e-7, atol=1.e-9)
          and (gap <= 1.e-7 + 1.e-4*norm(actual)).all()
          and np.array_equal(delivered, u+actual)
          and np.allclose(np.linalg.norm(h, axis=2), 1. if h.shape[2] else 0., atol=2.e-13, rtol=0.)
          and np.linalg.norm(actual.reshape(b, 25, -1), axis=2).max() <= .20+1.e-6
          and (np.sum(observed.astype(float)*actual, axis=(1, 2)) <= 1.e-10).all(),
          "Wrong metric, cap or action")
    return dict(max_gradient=float(diff.max()), max_step=float(gap.max()), count=b,
                total_capped=int(capped.sum()), total_zero=int((norm(actual) == 0.).sum()),
                standardized_plan_changed=int((norm(delivered-u) > 0.).sum()))
