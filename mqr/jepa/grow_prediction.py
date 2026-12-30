"""Label-free, episode-balanced JEPA prediction checks for a candidate ring."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Sequence, Tuple

import torch

from .grow_online import OnlineWindowBatch
from .grow_world_model import MQRJEPAGrowWorldModel

HORIZONS = (1, 3, 5)


def episode_key(w: OnlineWindowBatch) -> bytes:
    """Identify a single observed trajectory independently of labels and right padding."""
    n = w.n_transitions
    if w.valid_mask is not None:
        idx = w.valid_mask[0].nonzero().flatten()
        n = int(idx[-1]) + 1 if len(idx) else 0
    key = hashlib.sha256()
    for x in (w.obs_seq[:, :n+1], w.act_seq[:, :n], w.proprio_seq):
        if x is not None:
            key.update(x[:, :n+1].detach().contiguous().cpu().numpy().tobytes())
    return key.digest()


def open_loop_errors(
    model: MQRJEPAGrowWorldModel, z: torch.Tensor, memory: torch.Tensor, dynamics: torch.Tensor,
    actions: torch.Tensor, mask: torch.Tensor, dynamics_slot: int,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Return per-episode MSE and valid start counts for [B,T+1,D] latents and [B,T] mask.

    Predict recursively from each valid origin. Only the recorded actions advance.
    Memory and dynamics context are fixed at the origin, without future observations.
    Rows with zero starts are unobserved and must not enter a mean.
    """
    bsz, steps = mask.shape
    batch, start = mask.bool().nonzero(as_tuple=True)
    pred = z[batch, start]
    mem = memory[batch, start]
    dyn = dynamics[batch, start]
    result = {}
    for horizon in range(1, max(HORIZONS) + 1):
        if horizon > 1:
            pos = start + horizon - 1
            keep = (pos < steps) & mask[batch, pos.clamp_max(steps - 1)].bool()
            batch, start, pred, mem, dyn = (x[keep] for x in (batch, start, pred, mem, dyn))
        if not start.numel():
            break
        pred = model.predict_next(pred, mem, actions[batch, start + horizon - 1],
                                  h_dyn=dyn, dynamics_slot=dynamics_slot)
        if horizon in HORIZONS:
            target = z[batch, start + horizon].detach()
            errors = (pred - target).square().mean(-1)
            counts = torch.bincount(batch, minlength=bsz)
            sums = errors.new_zeros(bsz).index_add(0, batch, errors)
            result[horizon] = (sums / counts.clamp_min(1), counts)
    return result


@torch.no_grad()
def audit_prediction_ring(
    model: MQRJEPAGrowWorldModel, windows: Sequence[OnlineWindowBatch], *,
    parent_ids: Sequence[int], candidate: int, dynamics_slot: int, min_reduction: float,
) -> Dict[str, Any]:
    """Pair ring off/on with resetting just its pre-control state, using separate unlabeled episodes."""
    if len(windows) < 2 or any(w.has_behavior_targets or w.batch_size != 1 for w in windows):
        raise ValueError("Expected separate unlabeled episodes")
    if candidate in parent_ids or not 0 < candidate < model.n_rings:
        raise ValueError("The candidate must be a new ring")
    ref = model.rings[0].h0
    w = OnlineWindowBatch.stack(windows).to(ref.device, ref.dtype, obs_mode=model.cfg.obs_mode)
    mask = torch.ones((w.batch_size, w.n_transitions), device=ref.device, dtype=torch.bool)
    for flags in (w.valid_mask, w.control_mask):
        if flags is not None:
            mask &= flags.bool()
    if not mask.any(1).all():
        return {"passed": False, "reason": "no_control"}
    starts = mask.long().argmax(1)
    scores = {}
    was_training = model.training
    model.eval()
    try:
        donor = None
        for mode in ("off", "on", "reset", "swapped"):
            active = [i in parent_ids or (mode != "off" and i == candidate) for i in range(model.n_rings)]
            roll = model.forward_sequence(
                w.obs_seq, w.act_seq, proprio_seq=w.proprio_seq, active_ring_mask=active,
                dynamics_slot=dynamics_slot,
                reset_ring_at=(candidate, starts, donor if mode == "swapped" else None)
                if mode in ("reset", "swapped") else None,
            )
            if mode == "on":
                # Exchange only the candidate's pre-control state. Never import a future observation.
                state = roll["h_rings_seq"][candidate]
                donor = state[torch.arange(w.batch_size, device=ref.device), (starts - 1).clamp_min(0)].roll(1, 0)
            scores[mode] = open_loop_errors(
                model, roll["z_seq"], roll["m_seq"], roll["h_dyn_seq"], w.act_seq, mask, dynamics_slot)
    finally:
        model.train(was_training)

    rows = {}
    failures = []
    if (starts == 0).any():
        failures.append("no_prefix")
    for h in HORIZONS:
        if h not in scores["off"] or not scores["off"][h][1].all():
            failures.append(f"insufficient_steps_h{h}")
            continue
        off, on, reset, swapped = (scores[key][h][0] for key in ("off", "on", "reset", "swapped"))
        if not torch.stack([off, on, reset, swapped]).isfinite().all():
            failures.append(f"nonfinite_h{h}")
            continue
        scale = off.mean().clamp_min(1e-8)
        gain = float((off.mean() - on.mean()) / scale)
        history = float((reset.mean() - on.mean()) / scale)
        rows[str(h)] = dict(off=off.tolist(), on=on.tolist(), reset=reset.tolist(), swapped=swapped.tolist(),
                            starts=scores["off"][h][1].tolist(), reduction=gain, history_gain=history)
        if h == 1 and (gain < min_reduction or not (on < off).all()):
            failures.append("one_step")
        if h > 1 and gain <= 0:
            failures.append(f"no_gain_h{h}")
    if len(rows) == len(HORIZONS):
        # Require repeatable use of history, beyond a constant calibration offset.
        for mode in ("reset", "swapped"):
            benefit = torch.stack([(scores[mode][h][0] - scores["on"][h][0]) /
                                   scores["off"][h][0].clamp_min(1e-8) for h in HORIZONS]).mean(0)
            if not (benefit > 0).all() or float(benefit.mean()) < 0.01:
                failures.append(mode)
    return dict(passed=not failures, failures=failures, horizons=rows, episodes=w.batch_size)
