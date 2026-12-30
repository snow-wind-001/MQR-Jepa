"""Forward sensitivities for the frozen 48-coordinate PushT contact controller.

The nominal JEPA rollout is a stopped input. For one four-block motion change
the only derivatives needed are the eight columns of the terminal pose with
respect to the projected two-axis block commands. No model gradients are stored.
"""
from __future__ import annotations

import numpy as np
import torch

from . import contact_path as cp
from .contact_schedule import Plan


def rotate(state: np.ndarray, jac: np.ndarray, angles: np.ndarray,
           rates: np.ndarray, parity: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotate [N,D] and propagate [N,D,K] tangents, including each plane's angular velocity."""
    if (parity not in (0, 1) or state.ndim != 2 or state.shape[1] % 2 or jac.ndim != 3
            or jac.shape[:2] != state.shape or angles.shape != state[:, ::2].shape
            or rates.shape != jac[:, ::2].shape):
        raise ValueError("Mismatched plane angles or tangent coordinates")
    # Contiguous even pairs and one cyclic permutation of that same layout.
    x, v = (np.roll(a, -1, axis=1) for a in (state, jac)) if parity else (state, jac)
    c, s = np.cos(angles), np.sin(angles)
    y, dy = np.empty_like(x), np.empty_like(v)
    a, b = x[:, ::2], x[:, 1::2]
    y[:, ::2] = c*a - s*b
    y[:, 1::2] = s*a + c*b
    da, db = v[:, ::2], v[:, 1::2]
    dy[:, ::2] = c[..., None]*da - s[..., None]*db - y[:, 1::2, None]*rates
    dy[:, 1::2] = s[..., None]*da + c[..., None]*db + y[:, ::2, None]*rates
    if parity:
        return np.roll(y, 1, axis=1), np.roll(dy, 1, axis=1)
    return y, dy


def silu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return SiLU and its derivative for a real-valued array."""
    sigmoid = .5 + .5*np.tanh(.5*x)
    y = x*sigmoid
    return y, sigmoid + y*(1.-sigmoid)


class TangentPath:
    """A CPU copy of a frozen ring. Rebuild after changing weights or the pusher response."""

    def __init__(self, net: cp.od.ObjectDynamics, motion: cp.od.Motion):
        if (type(net) is not cp.od.ObjectDynamics or net.mode != "ring" or net.training
                or any(p.requires_grad for p in net.parameters())
                or any(t.dtype != torch.float64 for t in net.state_dict().values())):
            raise ValueError("Requires frozen float64 ObjectDynamics with interleaved planes")
        self.motion = motion
        self.arrays = {k: t.detach().double().cpu().numpy().copy() for k, t in net.state_dict().items()}
        for t in self.arrays.values():
            if not np.isfinite(t).all():
                raise ValueError("Invalid contact weights")
            t.setflags(write=False)
        # The center, previous command and goal only contribute constants.
        # Unit derivatives in world axes factor into cos(theta) and sin(theta).
        d = cp.project(torch.eye(8, dtype=torch.double))
        displacement = d.cumsum(1)*motion.slope - d*motion.boundary
        path = torch.cat((torch.zeros_like(d[:, :1]), displacement), dim=1)
        basis = cp.od.geometry(path).numpy()
        perpendicular = basis.reshape(8, 5, 11, 2)[..., ::-1] * np.array([1., -1.])
        weight = self.arrays["input.weight"][:, :22]
        self.axes = np.stack([weight @ m.transpose(1, 2, 0) for m in
                              (basis, perpendicular.reshape(basis.shape))])
        self.axes.setflags(write=False)

    def nbytes(self) -> int:
        return sum(v.nbytes for v in self.arrays.values()) + self.axes.nbytes

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self.arrays[name+".weight"].T + self.arrays[name+".bias"]

    @torch.inference_mode()
    def linearize(self, plan: Plan) -> cp.Linearization:
        """Compute [N,4] poses and [N,4,8] derivatives on already observed frame moments."""
        if plan.image.device.type != "cpu":
            raise ValueError("Use a host Plan after receiving the camera observations")
        image, goal = plan.image.double(), plan.goal.double()
        valid = cp.od.observed(image) & cp.od.observed(goal)
        desired = cp.od.target(image, goal[:, None])[0][:, 0]
        position = cp.od.trajectory(image, plan.previous[:, -1].double(), plan.nominal.double(), self.motion)
        geometry = cp.od.geometry(position).numpy()
        p = self.arrays
        dz = cp.od.increments(plan.initial, plan.path).double().numpy()
        features = np.tanh(self.linear("image", dz/p["rms"]))
        a = self.linear("input", np.concatenate((geometry, features), axis=2))
        hidden, derivative = silu(a)
        code = np.tanh(self.linear("angle", hidden))
        axis = image[:, 1, 4:6].numpy()
        da = (axis @ self.axes.reshape(2, -1)).reshape(len(axis), 5, 96, 8) * plan.limit
        dcode = (1.-code**2)[..., None] * (p["angle.weight"] @ (derivative[..., None]*da))
        start = np.broadcast_to(p["initial"], (len(axis), 48))
        h = start
        dh = np.zeros((len(h), 48, 8))
        for i in range(5):
            for j in range(2):
                k = slice(24*j, 24*j+24)
                h, dh = rotate(h, dh, .5*code[:, i, k], .5*dcode[:, i, k], j)
        final = self.linear("read", np.concatenate((code[:, -1], h-start), axis=1))
        value, slope = silu(final)
        pose = self.linear("output", value)
        pre = p["read.weight"] @ np.concatenate((dcode[:, -1], dh), axis=1)
        jac = p["output.weight"] @ (slope[..., None]*pre)
        valid = valid & torch.from_numpy(np.isfinite(pose).all(1) & np.isfinite(jac).all((1, 2)))
        return cp.Linearization(torch.where(valid[:, None], torch.from_numpy(pose), 0.),
                                torch.where(valid[:, None, None], torch.from_numpy(jac), 0.),
                                torch.where(valid[:, None], desired, 0.), valid)

    @torch.inference_mode()
    def decide(self, plan: Plan) -> torch.Tensor:
        """Keep the same damped solve, resource envelope and float32 action conversion."""
        info = self.linearize(plan)
        step = cp.adjust(info, plan.nominal, plan.actuator(self.motion), plan.limit)
        return cp.combine(plan.nominal, step.command)
