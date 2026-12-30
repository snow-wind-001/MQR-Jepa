"""Tensor reference for the calibrated JEPA trajectory and its derivatives.

This file deliberately does not import the tested model or its Givens routine.
Use CPU double precision for derivative checks on signed minibatches.
"""
from __future__ import annotations

import math

import torch


def rotate(h: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent pairs twice, using a rolled representation for the shifted layer."""
    for offset, angle in enumerate(angles.chunk(2, -1)):
        a, b = torch.roll(h, -offset, -1).reshape(*h.shape[:-1], -1, 2).unbind(-1)
        c, s = angle.cos(), angle.sin()
        together = torch.stack((a*c - b*s, a*s + b*c), dim=-1).flatten(-2)
        h = torch.roll(together, offset, -1)
    return h


def step(q: torch.Tensor, h: torch.Tensor, params: dict, kind: str, index: int) -> torch.Tensor:
    """One recurrent update, including an explicit reset-after GRU calculation."""
    init = params["origin"]
    context = q.square()
    if kind == "gru":
        context = h
    if kind == "closed":
        context = h - init
    results = []
    for name, x in (("ih", q), ("hh", context)):
        result = x @ params["cell.weight_"+name].T + params["cell.bias_"+name]
        results.append(result.chunk(3, dim=-1))
    (r, z, v), (a, b, c) = results
    cand = (v + (a+r).sigmoid()*c).tanh()
    keep = (z+b).sigmoid()
    if kind == "gru":
        return keep*h + (1.-keep)*cand
    angles = math.pi * (1.-keep)*cand
    if kind == "weighted":
        return h + angles * index / 3.
    if kind == "sum":
        return h + angles
    if kind == "instant":
        h = init.expand_as(h)
    if kind == "plane":
        x, y = angles.chunk(2, dim=-1)
        angles = torch.cat(((x+y)*math.sqrt(.5), torch.zeros_like(x)), -1)
    return rotate(h, angles)


def predict(z: torch.Tensor, p: torch.Tensor, u: torch.Tensor,
            params: dict, kind: str, mode: str = "keep") -> tuple:
    """Return predictions and states without cross-branch data sharing."""
    scale = params["scale"]
    h = params["origin"].expand(len(z), -1)
    states, outputs, codes = [], [], []
    previous = z
    for j, (forecast, action) in enumerate(zip(p.unbind(1), u.unbind(1), strict=True), 1):
        raw = torch.cat((z/scale[0], forecast/scale[1], (forecast-previous)/scale[2], action), dim=1)
        q = (raw @ params["input.weight"].T + params["input.bias"]).tanh()
        if mode == "reset":
            h = params["origin"].expand_as(h)
        if mode == "cut":
            h = h.detach()
        if mode == "swap" and j == 3:
            h = step(q, states[0], params, kind, 2)
            h = step(codes[-1], h, params, kind, 3)
        else:
            h = step(q, h, params, kind, j)
        states.append(h)
        codes.append(q)
        local = h - params["origin"]
        inp = torch.cat((q, local, local*q), dim=1)
        adj = (inp @ params["output.weight"].T)*scale[3]
        outputs.append(forecast if mode == "off" else forecast + adj)
        previous = forecast
    return torch.stack(outputs, 1), torch.stack(states, 1)


def energy(output: torch.Tensor, y: torch.Tensor, unit: torch.Tensor, paired: bool) -> tuple:
    """Compute ordinary error plus an optional Hadamard interaction term via four contrasts."""
    err = (output-y).reshape(-1, 4, 5, output.shape[-1])
    matrix = err.new_tensor([[1., 1., 1., 1.], [1., 1., -1., -1.],
                             [1., -1., 1., -1.], [1., -1., -1., 1.]])
    contrasts = torch.einsum("km,bmtd->bktd", matrix, err).square()
    mse = contrasts.sum(1).mean() / 16.
    order = contrasts[:, 3, 1:].mean()
    normalized = (mse + (order/4. if paired else 0.)) / (unit*unit)
    return normalized, mse, order
