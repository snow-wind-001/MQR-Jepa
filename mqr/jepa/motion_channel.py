"""Keep a signed motion coordinate consistent while calibrating a visual JEPA rollout."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .arrival_memory import aligned


@dataclass(frozen=True)
class Channel:
    """W [D,A] decodes a row, L [A,D] transports an action difference back to the latent."""
    decoder: torch.Tensor
    lift: torch.Tensor

    @classmethod
    def fit(cls, decoder: torch.Tensor, gram: torch.Tensor | None = None) -> Channel:
        """Fit the minimum-metric transport, using all identifiable action directions."""
        if decoder.ndim != 2 or not decoder.shape[1] or decoder.shape[1] > decoder.shape[0]:
            raise ValueError("Expected a tall nonempty motion decoder")
        aligned(decoder)
        w = decoder.detach().double().clone()
        if gram is None:
            return cls(w, torch.linalg.pinv(w))
        aligned(gram)
        if (gram.device != w.device or gram.shape != (len(w), len(w))
                or not torch.allclose(gram, gram.T, rtol=1.e-9, atol=1.e-10)):
            raise ValueError("Expected a symmetric Gram on the decoder device")
        right = w.T@gram.double()
        action = right@w
        # Only the restriction of the covariance to decoded directions is inverted.
        # If identifiability is lost, return the least squares projection onto its range.
        action = .5*(action+action.T)
        eigen = torch.linalg.eigvalsh(action)
        if eigen[0] < -max(1., float(eigen.abs().max()))*1.e-12:
            raise ValueError("Negative motion energy")
        return cls(w, torch.linalg.pinv(action, hermitian=True)@right)

    def project(self, delta: torch.Tensor) -> torch.Tensor:
        """Return the component decoded and lifted to its visual coordinates."""
        if delta.shape[-1] != len(self.decoder) or delta.device != self.decoder.device:
            raise ValueError("Incompatible displacements")
        aligned(delta)
        return (delta.double()@self.decoder)@self.lift

    def revise(self, start: torch.Tensor, forecast: torch.Tensor, target: torch.Tensor,
               gain: float = 1.) -> torch.Tensor:
        """Correct [N,D] forecasts using a causal [N,A] target, with no episode state."""
        if (start.ndim != 2 or start.shape != forecast.shape or start.shape[1] != len(self.decoder)
                or target.shape != (len(start), self.decoder.shape[1])
                or target.device != start.device or self.decoder.device != start.device
                or not math.isfinite(gain)):
            raise ValueError("Incompatible readout inputs")
        aligned(start, forecast)
        aligned(target)
        current = (forecast.double()-start.double())@self.decoder
        return (forecast.double()+gain*((target.double()-current)@self.lift)).to(forecast)


@dataclass(frozen=True)
class Policy:
    """Renderer-independent choice of source readout, lift, signed target, and correction."""
    source: str
    channel: str = "covariance"
    gain: float = 1.
    raw_target: bool = False


POLICIES = {
    "frozen": Policy("frozen", gain=0.),
    "joint_ring": Policy("joint_ring", gain=0.),
    "channel_ring": Policy("joint_ring"),
    "channel_raw": Policy("frozen"),
    "minimum": Policy("joint_ring", channel="euclidean"),
    "preserve": Policy("joint_ring", raw_target=True),
    "half": Policy("joint_ring", gain=.5),
    "opposite": Policy("joint_ring", gain=-1.),
    "swap": Policy("joint_swap"),
    "sum": Policy("joint_sum"),
    "fifo": Policy("joint_fifo"),
    "scale": Policy("joint_scale"),
    "no_feedback": Policy("joint_no_feedback"),
    "random_sign": Policy("joint_ring", channel="random_sign"),
}


def correct(policy: Policy, channels: dict[str, Channel], start: torch.Tensor, raw: torch.Tensor,
            base: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    """Operate on one already-computed prefix. Original neural outputs remain untouched."""
    if not policy.gain:
        return base
    channel = channels[policy.channel]
    target = (raw.double()-start.double())@channel.decoder if policy.raw_target else command
    return channel.revise(start, base, target, policy.gain)
