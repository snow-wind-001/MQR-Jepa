"""Selective readout of camera calibration slots, with local feedback on abstention.

The two angles share an observed endpoint. Agreement is a consistency check,
not an independent second sensor. A negative slot means no old angle was used.
"""
from __future__ import annotations

import math

import torch

from . import camera_memory as cm

ROUTERS = ("bank", "consensus", "narrow", "wide", "predicted", "measured", "decoder")
ARMS = ("frozen", "neutral", "instant", "instant_measured", "instant_combined", "symmetric",
        *ROUTERS, "only_zero", "only_old", "clear", "replace", "clear_all")
REJECT = -1


def choose(angles: torch.Tensor, signals: torch.Tensor, ratio: float = 1./3.,
           cap: float = 5.) -> torch.Tensor:
    """Select a unique cone from [S] radians and [K,B,2] weighted evidence."""
    if (angles.ndim != 1 or not 1 <= len(angles) <= 4 or angles.dtype != torch.double
            or signals.ndim != 3 or not 1 <= len(signals) <= 2 or signals.shape[2] != 2
            or not signals.shape[1] or signals.device != angles.device or signals.dtype != angles.dtype
            or not 0. < ratio < .5 or not 0. < cap < 50.
            or not torch.isfinite(angles).all() or not torch.isfinite(signals).all()
            or angles[0] != 0 or torch.any(angles.abs() > cm.LIMIT)
            or angles.unique().numel() != len(angles)):
        raise ValueError("Invalid evidence or slot geometry")
    pair = (angles[:, None]-angles).abs()
    pair.fill_diagonal_(torch.inf)
    half = (ratio*pair.amin(dim=1)).clamp_max(math.radians(cap))
    phase = torch.atan2(signals[:, :, 1], signals[:, :, 0])
    good = (signals.norm(dim=2) >= .50) & (phase.abs() <= cm.LIMIT)
    within = (phase[:, :, None]-angles).abs() <= half
    ok = (within & good[:, :, None]).all(dim=0)
    accepted, slot = ok.long().max(1)
    return torch.where(accepted.bool(), slot, REJECT)


def routes(angles: torch.Tensor, active: int, signals: torch.Tensor, decoder: torch.Tensor,
           original: torch.Tensor, symmetric: torch.Tensor) -> dict:
    """Return angles and slot access. Every refusal has the same instantaneous fallback."""
    n = signals.shape[1]
    if (signals.shape != (2, n, 2) or not 0 <= active < len(angles)
            or decoder.shape != (n,) or not torch.isfinite(decoder).all() or (decoder < 0.).any()
            or symmetric.shape != (n,) or original.shape != (n,) or original.dtype != torch.long
            or (original < 0).any() or (original >= len(angles)).any()):
        raise ValueError("Unpaired camera feedback")
    p, valid_p = cm.valid(signals[0])
    q, valid_q = cm.valid(signals[1])
    combined = torch.where(valid_p & valid_q, torch.atan2(signals[:, :, 1].sum(0), signals[:, :, 0].sum(0)),
                           torch.where(valid_p, p, q))
    keys = dict(bank=original, consensus=choose(angles, signals),
                narrow=choose(angles, signals, .2, 3.), wide=choose(angles, signals, .45, 7.5),
                predicted=choose(angles, signals[:1]), measured=choose(angles, signals[1:]),
                decoder=torch.where(decoder <= .10, original, REJECT))

    def look(idx: torch.Tensor) -> torch.Tensor:
        return torch.where(idx == REJECT, p, angles[idx.clamp_min(0)])

    rotations = dict(neutral=torch.zeros_like(p), instant=p, instant_measured=q,
                     instant_combined=combined, symmetric=symmetric)
    rotations.update({k: look(v) for k, v in keys.items()})
    index = keys["consensus"]
    dormant = (index > 0) & (index != active)
    y = rotations["consensus"]
    rotations.update(only_zero=torch.where(index == 0, 0., p),
                     only_old=torch.where(index > 0, y, p),
                     clear=torch.where(dormant, 0., y), replace=torch.where(dormant, p, y),
                     clear_all=torch.where(index > 0, 0., y))
    if tuple(rotations) != ARMS[1:] or tuple(keys) != ROUTERS:
        raise RuntimeError("Missing comparison branch")
    return dict(radians=torch.stack(list(rotations.values())), slots=torch.stack(list(keys.values())))


@torch.no_grad()
def decide(row: cm.Feedback, w: torch.Tensor, bank: cm.CameraBank) -> dict:
    """Use only this row's first-plan measurements and previously confirmed settings."""
    raw = torch.stack((row.evidence(w), row.evidence(w, measured=True)))
    previous, info = bank.route(raw[0], row.initial)
    angles = raw.new_tensor([v.angle for v in bank.slots])
    a = row.first.double().sum(1)
    gap = a-(row.imagined.double()-row.start.double())@w
    error = gap.norm(dim=1)/a.norm(dim=1).clamp_min(5.*row.sigma)
    decisions = routes(angles, bank.active, raw, error, info[:, 0], previous["symmetric"])
    base = row.revised(w)
    physical = torch.stack((row.second, *(cm.turn(base, angle) for angle in decisions["radians"])))
    return dict(**decisions, physical=physical, decoder=error, evidence=raw)
