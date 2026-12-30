"""Float64 audit of arrival memories, separate from learned PyTorch modules."""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from analysis.mqr_jepa_intact_audit import check


def linear(x: np.ndarray, params: dict, name: str) -> np.ndarray:
    return x @ params[name+".weight"].astype(float).T+params.get(name+".bias", 0.)


def rotate(x: np.ndarray, q: np.ndarray, commuting: bool) -> np.ndarray:
    """Use complex multiplication on the two sets of adjacent circular pairs."""
    a, b = np.split(.5*q, 2, axis=1)
    result = np.empty_like(x)
    layers = (a+b,) if commuting else (a, b)
    for j, angle in enumerate(layers):
        first = np.arange(j, x.shape[1], 2)
        second = (first+1) % x.shape[1]
        phase = np.exp(1j*angle)
        y = (x[:, first]+1j*x[:, second])*phase
        result[:, first] = y.real
        result[:, second] = y.imag
        x = result
    return result


def recurrence(h: np.ndarray, q: np.ndarray, net: dict, mode: str) -> np.ndarray:
    if mode == "sum":
        return h+q
    if mode == "gru":
        a = q @ net["cell.weight_ih"].T+net["cell.bias_ih"]
        b = h @ net["cell.weight_hh"].T+net["cell.bias_hh"]
        ar, az, an = np.split(a, 3, -1)
        br, bz, bn = np.split(b, 3, -1)
        proposal = np.tanh(an + expit(ar+br)*bn)
        return proposal+expit(az+bz)*(h-proposal)
    return rotate(h, q, mode == "commuting")


def roll(start: np.ndarray, predicted: np.ndarray, prefix: np.ndarray,
         weights: dict, mode: str, method: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rebuild predictions at all physical times, including the intervention times."""
    z, r = np.split(start.astype(float), 2, axis=1)
    if mode == "z_only":
        r *= 0.
    delta = np.diff(np.concatenate([z[:, None], predicted.astype(float)], axis=1), axis=1)
    if mode == "commands":
        delta.fill(0)
    code = np.tanh(linear(np.concatenate((3*delta, prefix), axis=2), weights, "encoder"))
    origin = np.broadcast_to(weights["initial"].astype(float), code[:, 0].shape)
    states, memory = [], []
    for i in range(5):
        x = code[:, i]
        if mode == "fifo":
            factors = np.arange(i+1)+1.
            h = np.einsum("bth,t->bh", code[:, :i+1], factors/np.linalg.norm(factors))
        elif method == "swap" and i == 2:
            h = origin
            for t in (0, 2, 1):
                h = recurrence(h, code[:, t], weights, mode)
        else:
            before = origin if i == 0 or method == "reset" or mode == "last" else states[i-1]
            h = recurrence(before, x, weights, mode)
        states.append(h)
        memory.append(x if method == "current" else x+.5*(h-origin))
    representation = np.stack(memory, axis=1)
    update = linear(representation, weights, "observation")
    if mode == "z_only":
        update[:, :, z.shape[1]:] = 0.
    raw = np.concatenate((predicted, np.repeat(r[:, None], 5, axis=1)), 2)
    calibrated = raw+update
    return raw, calibrated, representation


def decide(current: np.ndarray, target: np.ndarray, last: np.ndarray, start: np.ndarray,
           physical: np.ndarray, params: dict, basis: dict, mode: str, method: str,
           forecast: tuple) -> dict:
    """Reproduce one post-measurement action. All plans are still in training units."""
    raw, estimated, memory = forecast
    vdim = current.shape[1]//2
    mapping = basis["joint"].astype(float)
    if mode == "z_only":
        mapping = np.concatenate([basis["z_only"], np.zeros_like(basis["z_only"])])
    estimate = (raw if mode == "raw_only" or method == "uncalibrated" else estimated)[:, -1].copy()
    if method == "no_r_prediction":
        estimate[:, vdim:] = raw[:, -1, vdim:]
    err = current-estimate
    query = target-current
    v = physical.astype(float).sum(1)/basis["std"] - (current-start) @ mapping
    b = memory[:, -1]
    if mode == "z_only":
        query[:, vdim:] = 0.
    if method == "no_r_error" or mode == "z_only":
        err[:, vdim:] = 0.
    if mode in ("instant", "neither") or method in ("no_error", "no_both"):
        err = np.zeros_like(err)
    if mode in ("instant", "neither", "forecast_only", "raw_only") or method in ("no_memory", "no_both"):
        b = np.zeros_like(b)
    if mode == "instant" or method == "no_past_error":
        v = np.zeros_like(v)
    x = np.column_stack([query, err, b, v/5., last])
    h = np.tanh(linear(x, params, "read"))
    added = 5.*np.tanh(linear(h, params, "output"))
    return dict(total=query @ mapping+added, increment=added, error=err, history=v)


def encode(z: np.ndarray, cls: np.ndarray, basis: dict) -> np.ndarray:
    centered = z.astype(float)-basis["center_z"]
    r = cls.astype(float)-basis["center_cls"]-centered @ basis["project"]
    return np.concatenate([centered/basis["scale_z"], r/basis["scale_r"]], axis=-1)


def inverse(basis: dict, start: np.ndarray, target: np.ndarray,
            current_cls: np.ndarray, target_cls: np.ndarray) -> dict:
    diff = target-start
    c = target_cls.astype(float)-current_cls
    return dict(fixed_joint=diff @ basis["joint"], fixed_z=diff[:, :c.shape[1]] @ basis["z_only"],
                fixed_cls=(c/basis["scale_cls"]) @ basis["cls_only"])


def physical(plan: np.ndarray, total: np.ndarray, basis: dict, limit: float) -> np.ndarray:
    """Check the sum-constraint ramp using explicit per-step displacements."""
    requested = total*basis["std"]-plan.astype(float).sum(1)
    direction = requested/np.maximum(np.linalg.norm(requested, axis=-1, keepdims=True), 1.e-24)
    size = np.linalg.norm(requested, axis=-1, keepdims=True)
    step = [np.minimum(size*i/325., limit)*direction for i in range(1, 26)]
    return plan.astype(float)+np.stack(step, axis=1)


def match(a: np.ndarray, b: np.ndarray, atol: float = 1.e-4) -> float:
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
          "Malformed comparison")
    delta = float(np.max(np.abs(a-b), initial=0.))
    check(delta <= atol, f"Independent observer mismatch {delta} > {atol}")
    return delta
