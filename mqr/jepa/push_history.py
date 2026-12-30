"""Predictive readouts and dynamically allocated event memory for state-based PushCube.

The source readout probes the frozen JEPA response at matched actions. New
capacity is trained to recall observations, not task labels. The outcome critic
learns which of these memories predicts environmental success on later trials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .grow_world_model import GrowableOrthogonalRing, MQRJEPAGrowWorldModel
from .push_dynamics import SourcePush


@dataclass(frozen=True)
class PrefixTrace:
    """Frozen causal trace up to the decision frame. No navigation actions."""

    z: torch.Tensor
    innovation: torch.Tensor
    mem: torch.Tensor
    dyn: torch.Tensor
    actor: torch.Tensor
    prediction: torch.Tensor
    probes: torch.Tensor

    def features(self, mode: str) -> np.ndarray:
        """Extract one matched direction feature [batch, dim] per episode."""
        choices = {
            "jepa": self.prediction - self.z[:, -1],
            "probe": self.probes,
            "actor": self.actor,
            "memory": self.mem,
            "memory_poly": self.mem,
            "current": self.z[:, -1],
        }
        return choices[mode].detach().cpu().double().numpy()


@torch.no_grad()
def prefix_trace(model: MQRJEPAGrowWorldModel, obs: torch.Tensor, actions: torch.Tensor,
                 goals: torch.Tensor) -> PrefixTrace:
    """Encode [B,T+1,27], [B,T,2], [B,27] up to the neutral decision, keeping ring 0 fixed."""
    if model.training:
        raise ValueError("Use a frozen eval-mode backbone")
    if (obs.ndim != 3 or obs.shape[-1] != 27 or goals.shape != (len(obs), 27)
            or actions.shape != (len(obs), obs.shape[1] - 1, 2) or obs.shape[1] < 2):
        raise ValueError("Invalid prefix shapes")
    roll = model.forward_sequence(obs, actions, active_ring_mask=[i == 0 for i in range(model.n_rings)])
    z = roll["z_seq"]
    mem, dyn = roll["m_seq"][:, -1], roll["h_dyn_seq"][:, -1]
    intent = model.encode(goals, update_bn=False)[1]
    actor = model.act_direct(z[:, -1], mem, dyn, intent, actions[:, -1])
    future = model.predict_next(z[:, -1], mem, actor, h_dyn=dyn)
    # Probe the memory contribution with identical actions in both branches.
    # This auxiliary feature uses no proposal from the actor.
    commands = z.new_tensor([[0., 0.], [0., .6], [0., -.6], [.6, 0.], [-.6, 0.]])
    u = commands.repeat(len(z), 1)
    probe_z, probe_m, probe_dyn = (v.repeat_interleave(len(commands), dim=0) for v in (z[:, -1], mem, dyn))
    probes = (model.predict_next(probe_z, probe_m, u, h_dyn=probe_dyn)
              - model.predict_next(probe_z, torch.zeros_like(probe_m), u, h_dyn=probe_dyn))
    innovation = torch.zeros_like(z)
    innovation[:, 1:] = z[:, 1:] - roll["z_hat_seq"]
    return PrefixTrace(z, innovation, mem, dyn, actor, future, probes.view(len(z), -1))


@dataclass(frozen=True)
class DirectionReadout:
    """Ridge readout into the two observable source outcome clusters."""

    mode: str
    center: np.ndarray
    weights: np.ndarray
    bias: float
    anchors: np.ndarray | None = None
    scale: float = 1.

    @classmethod
    def fit(cls, trace: PrefixTrace, demos: Sequence[SourcePush], mode: str = "jepa") -> DirectionReadout:
        x = trace.features(mode)
        y = np.sign([d.observations[-1, 5] - d.goal_obs[1] for d in demos])
        if len(x) != len(y) or not np.any(y > 0) or not np.any(y < 0):
            raise ValueError("Need both nominal outcomes and one trace per demonstration")
        center = x.mean(0)
        x = x - center
        scale_sq = max(1e-8, float(np.square(x).sum() / len(x)))
        if mode == "memory_poly":
            kernel = np.square(1. + (x @ x.T) / scale_sq)
            weights = np.linalg.solve(kernel + np.eye(len(kernel)) * .1, y - y.mean())
            return cls(mode, center, weights, float(y.mean()), x, scale_sq)
        weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * (1e-4 * scale_sq), x.T @ y)
        return cls(mode, center, weights, float(y.mean()))

    def score(self, trace: PrefixTrace) -> np.ndarray:
        x = trace.features(self.mode) - self.center
        if self.anchors is not None:
            x = np.square(1. + x @ self.anchors.T / self.scale)
        return x @ self.weights + self.bias


def _address_targets(prefix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cluster the two *visible* address channels without predefining any quadrant.

    Only recurring, signed single-occurrence events are retained. The targets are
    derived from observations alone. The vocabulary is defined on the source.
    Only completed support episodes can supply more detector training targets.
    """
    keys = prefix[:, :-1, -3:-1].astype(np.float64)
    values = prefix[:, :-1, -4]
    points = keys.reshape(-1, 2)
    radius = 0.08 * np.linalg.norm(np.ptp(points, axis=0))
    if radius < 1e-5:
        raise ValueError("No varying address channels in source observations")
    centers = [points[0]]
    errors = np.linalg.norm(points - centers[0], axis=1)
    while errors.max() > radius and len(centers) < 32:
        centers.append(points[errors.argmax()])
        errors = np.minimum(errors, np.linalg.norm(points - centers[-1], axis=1))
    masks = []
    means = []
    for center in centers:
        hit = np.linalg.norm(keys - center, axis=-1) <= radius
        if (hit.sum(1) == 1).mean() < 0.95:
            continue
        pulse = values[hit]
        if min(np.mean(pulse > 0), np.mean(pulse < 0)) < 0.15:
            continue
        masks.extend((hit & (values > 0), hit & (values < 0)))
        means.append(keys[hit].mean(0))
    if not masks:
        raise ValueError("No recurring signed events in source observations")
    return np.stack(masks, -1), np.stack(means)


def _logistic_planes(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Regularized per-event logistic fits. Dynamic state is allocated only at a trial."""
    x = np.asarray(x, dtype=np.float64)
    center = x.mean(0)
    scale = np.sqrt(np.square(x - center).mean(0)).clip(min=1e-3)
    a = np.column_stack(((x - center) / scale, np.ones(len(x))))
    reg = np.eye(a.shape[1]) * 0.15
    weights = np.zeros((a.shape[1], y.shape[1]))
    for i, labels in enumerate(y.T):
        w = weights[:, i]
        for _ in range(16):
            p = 1. / (1. + np.exp(-np.clip(a @ w, -35, 35)))
            h = a.T @ (a * (p * (1. - p))[:, None]) + reg
            delta = np.linalg.solve(h, a.T @ (p - labels) + reg @ w)
            w -= delta
            if np.linalg.norm(delta) < 1e-6:
                break
    slope = weights[:-1] / scale[:, None]
    return slope.T, weights[-1] - center @ slope


@dataclass(frozen=True)
class EventTrainingSet:
    """Compact replay of unlabeled source prefix latents for a prospective ring."""

    features: np.ndarray
    targets: np.ndarray
    addresses: np.ndarray

    @classmethod
    def create(cls, obs: np.ndarray, trace: PrefixTrace) -> EventTrainingSet:
        labels, addresses = _address_targets(obs)
        # The query itself is a negative example for every write gate.
        labels = np.pad(labels, ((0, 0), (0, 1), (0, 0)))
        feats = torch.cat((trace.z, trace.innovation), dim=-1)
        return cls(feats.flatten(0, 1).cpu().numpy(), labels.reshape(-1, labels.shape[-1]), addresses)

    @property
    def n_planes(self) -> int:
        return int(self.targets.shape[1])

    def signs(self, batch: int) -> np.ndarray:
        hits = self.targets.reshape(batch, -1, self.n_planes).sum(1)
        return hits[:, ::2] - hits[:, 1::2]

    @torch.no_grad()
    def jitter_pusher(self, model: MQRJEPAGrowWorldModel, obs: np.ndarray, actions: np.ndarray,
                      goals: np.ndarray, seed: int) -> EventTrainingSet:
        """Perturb only visible lateral staging state. Never augment a scored trajectory."""
        rng = np.random.default_rng(seed)
        x = obs.copy()
        x[:, :, 1] += rng.normal(0., .05, size=x.shape[:2]).astype(x.dtype)
        x[:, :, 3] += rng.normal(0., .09, size=x.shape[:2]).astype(x.dtype)
        x[:, :, 20] = x[:, :, 5] - x[:, :, 1]
        perturbed = prefix_trace(model, torch.as_tensor(x), torch.as_tensor(actions), torch.as_tensor(goals))
        more = torch.cat((perturbed.z, perturbed.innovation), dim=-1).flatten(0, 1).cpu().numpy()
        return EventTrainingSet(np.vstack((self.features, more)), np.vstack((self.targets, self.targets)),
                                self.addresses)

    def include(self, prefix: np.ndarray, trace: PrefixTrace) -> EventTrainingSet:
        """Add support-prefix observations only, with the fixed source vocabulary."""
        key = prefix[:-1, -3:-1]
        distances = np.linalg.norm(key[:, None] - self.addresses, axis=-1)
        sep = np.linalg.norm(self.addresses[:, None] - self.addresses, axis=-1)
        radius = 0.15 * np.min(sep + np.eye(len(sep)) * 10.)
        hit = distances <= radius
        if not np.all(hit.sum(0) == 1):
            return self
        val = prefix[:-1, -4, None]
        target = np.stack((hit & (val > 0), hit & (val < 0)), axis=-1).reshape(len(val), -1)
        target = np.pad(target, ((0, 1), (0, 0)))
        features = torch.cat((trace.z, trace.innovation), dim=-1)[0].cpu().numpy()
        return EventTrainingSet(np.concatenate((self.features, features)), np.concatenate((self.targets, target)),
                                self.addresses)

    @torch.no_grad()
    def fit_ring(self, model: MQRJEPAGrowWorldModel, seed: int, *,
                 use_innovation: bool = True) -> GrowableOrthogonalRing:
        """Fit a pure rotation subfamily of the project's growable orthogonal ring.

        Each learned event detector controls one plane. The paired logits preserve
        their zero-crossings through layer norm. Closed gates have identity dynamics.
        No direct channel for an address or value is present at inference.
        """
        k = self.n_planes
        cfg = model.cfg
        if cfg.ring_hidden_dim < 2 * k or cfg.param_mode != "cyclic_givens" or cfg.non_orthogonal:
            raise ValueError("The source requires a sufficiently wide cyclic Givens ring")
        ref = model.rings[0].h0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            ring = GrowableOrthogonalRing(
                latent_dim=cfg.latent_dim, state_dim=2*k, ring_idx=model.n_rings,
                hidden_dim=cfg.ring_hidden_dim, action_dim=cfg.action_dim, deadzone=cfg.gate_deadzone,
                write_leak=cfg.write_leak, name="outcome_events",
            ).to(ref).eval()
        inputs = self.features if use_innovation else self.features[:, :cfg.latent_dim]
        w, b = _logistic_planes(inputs, self.targets)
        for p in ring.parameters():
            p.zero_()
        ring.h0[::2] = k ** -0.5
        ring.trunk_norm.weight.fill_(1.)
        ring.readout_norm.weight.fill_(1.)
        ring.surp_in_scale.fill_(float(np.arctanh(.5)))
        ring.in_gate.bias.fill_(1.)
        w[:, cfg.latent_dim:] *= 2.  # compensate tanh(surp_in_scale)
        ring.in_val.weight[:k, :w.shape[1]] = torch.as_tensor(w, device=ref.device, dtype=ref.dtype)
        ring.in_val.bias[:k] = torch.as_tensor(b, device=ref.device, dtype=ref.dtype)
        ring.in_val.weight[k:2*k] = -ring.in_val.weight[:k]
        ring.in_val.bias[k:2*k] = -ring.in_val.bias[:k]
        ring.wr_gate_head.bias.fill_(-12.)
        ring.rot_gate_head.bias.fill_(-12.)
        ring.rot_gate_head.bias[:k] = 0.
        ring.rot_gate_head.weight[:k, :k] = 12. * torch.eye(k, device=ref.device, dtype=ref.dtype)
        ring.base_rot[:k] = np.pi / 2
        return ring.requires_grad_(False)


@torch.no_grad()
def event_readout(ring: GrowableOrthogonalRing, trace: PrefixTrace) -> np.ndarray:
    """Replay [B,T,D] latent history with a candidate or admitted ring. Return [B,K] signed recalls."""
    h = ring.init_state(len(trace.z))
    for z, innovation in zip(trace.z.unbind(1), trace.innovation.unbind(1)):
        h, _ = ring.step(h, z, innovation)
    return ((h[:, 1::4] - h[:, 3::4]) * (ring.state_dim // 2) ** .5).cpu().numpy().clip(-1., 1.)


@torch.no_grad()
def summed_readout(detector: GrowableOrthogonalRing, trace: PrefixTrace) -> np.ndarray:
    """Ablate rotations by summing identical detector outputs across the prefix."""
    b, steps, _ = trace.z.shape
    feat = detector._encode_content(trace.z.flatten(0, 1), trace.innovation.flatten(0, 1))
    hidden = feat.new_zeros(len(feat), detector.state_dim)
    gates, _ = detector._hard_zero_gate(detector.rot_gate_head(torch.cat((feat, hidden), -1)))
    counts = gates[:, :detector.state_dim // 2].view(b, steps, -1).sum(1)
    return (counts[:, ::2] - counts[:, 1::2]).cpu().numpy().clip(-1., 1.)

