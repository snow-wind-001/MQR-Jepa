"""Sensitivity of the last supervised action to the first write, without JEPA feedback."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import torch

from mqr.jepa.predictive_memory import MotionMemory


def response(model, net: MotionMemory, images: torch.Tensor, actions: torch.Tensor,
             reset: bool = False) -> dict:
    """Isolate the h1 -> h4 -> p4 -> NLL(u5) path on one fixed batch.

    images contains at least z0 through z5, actions at least u1 through u5.
    The original states are established before differentiating. The finite
    difference is on the memory itself using the frozen actor cotangent.
    """
    if (net.recurrent is None or model.training or net.training or images.ndim != 3
            or actions.ndim != 3 or not len(images) or len(images) != len(actions)
            or images.size(1) < 6 or actions.size(1) < 5 or net.width != images.size(-1)
            or net.action_dim != actions.size(-1) or images.device != actions.device
            or images.dtype != actions.dtype or torch.is_inference_mode_enabled()):
        raise ValueError("Require an evaluated recurrent adapter and a complete causal batch")
    u, z = actions[:, :5].detach(), images[:, :6].detach()
    mode = "reset" if reset else "keep"
    with torch.no_grad():
        state = net.initial_state(len(z))
        history = z[:, :1]
        pairs = []
        for j in range(4):
            nominal, _ = net.advance(model, history, u[:, :j+1], None, "off")
            current = history[:, -1]
            p, state = net.correct(current, u[:, j], nominal, state, mode)
            if not j:
                first = state
            else:
                pairs.append((current, u[:, j], nominal))
            history = torch.cat((history, p[:, None]), 1)
        expected = net.imagine(model, z[:, 0], u[:, :4], mode)[:, -1]
        if not torch.equal(p, expected):
            raise ValueError("Clamped path did not match the original prediction")

    def last(adapter: MotionMemory, h: torch.Tensor) -> torch.Tensor:
        state = replace(first, h=h)
        for current, command, nominal in pairs:
            end, state = adapter.correct(current.to(h), command.to(h), nominal.to(h), state, mode)
        return end

    with torch.enable_grad():
        h = first.h.detach().requires_grad_()
        end = last(net, h).requires_grad_()
        if not torch.equal(end, expected):
            raise ValueError("First-state replay changed the final forecast")
        target = model.goal_intent(end, z[:, 5], 1)
        loss = model.action_nll(end[:, None], target[:, None], u[:, 3:4], u[:, 4:5])["loss"]
        direct, recurrent = torch.autograd.grad(loss, (end, h), allow_unused=True)
    grad = torch.zeros_like(h) if recurrent is None else recurrent
    if (reset or net.kind == "instant") and grad.count_nonzero():
        raise ValueError("An isolated first write leaked to a memory-free control")
    with torch.no_grad():
        length = grad.double().norm()
        # Also test a deterministic nonzero direction on disconnected paths.
        vector = grad.double() if length else torch.ones_like(h, dtype=torch.float64)
        shift = 1.e-4 * vector / vector.norm()
        reference = deepcopy(net).double().requires_grad_(False)
        delta = last(reference, h.double()+shift) - last(reference, h.double()-shift)
        slope = (direct.double()*delta).sum() / 2.e-4
        if not torch.isfinite(direct).all() or not torch.isfinite(grad).all():
            raise ArithmeticError("Invalid sensitivity")
        torch.testing.assert_close(slope, length, rtol=2.e-5, atol=1.e-10)
    return dict(h1=float(length), p4=float(direct.double().norm()), finite=float(slope),
                rows=int(grad.norm(dim=-1).count_nonzero()), count=len(z))
