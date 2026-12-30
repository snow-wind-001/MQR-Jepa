"""Streaming affine motion models for a frozen image encoder.

For fixed commands u and frozen predictor increments p, each step of the
skew model is an affine isometry. Its linear part is Cayley(sum_i u_i S_i).
This does not constrain p(x), a learned readout or the image encoder.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

IDX = (0, 2, 4)
VARIANTS = ("ring", "swap", "pooled", "free", "free_midpoint", "translation")


def basis(frames: np.ndarray, rank: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and [D,K] orthonormal axes from completed [N,D] warmup."""
    if (frames.ndim != 2 or rank < 1 or rank > min(len(frames)-1, frames.shape[1])
            or not np.isfinite(frames).all()):
        raise ValueError("Invalid warmup")
    f = frames.astype(np.float64)
    center = f.mean(0)
    eigenvalues, axes = np.linalg.eigh((f-center).T @ (f-center))
    if eigenvalues[-rank] < 1e-12:
        raise ValueError("No independent directions in warmup")
    return center, axes[:, -rank:][:, ::-1].copy()


def solve_ridge(gram: np.ndarray, rhs: np.ndarray, penalty: float = .05) -> np.ndarray:
    """Solve batched normal equations with column-energy-scaled penalty."""
    if not penalty > 0 or gram.shape[-1] != gram.shape[-2] or rhs.shape[:-1] != gram.shape[:-1]:
        raise ValueError("Invalid ridge shape or penalty")
    g = gram.copy()
    k = np.arange(g.shape[-1])
    g[..., k, k] += penalty*np.maximum(1e-16, g[..., k, k])
    return np.linalg.solve(g, rhs)


def skew_fit(gram: np.ndarray, rhs: np.ndarray, penalty: float = .05) -> np.ndarray:
    """Solve ridge with the first two K×K coefficient blocks skew-symmetric.

    The other rows are unrestricted. Build only the restricted Hessian,
    without expanding the design matrix to a row per output coordinate.
    """
    m, k = rhs.shape
    if m < 2*k or gram.shape != (m, m) or penalty <= 0:
        raise ValueError("Expected two matrix blocks and optional extra inputs")
    # Each unknown contributes a +1 to one position and optionally a -1
    # to a second. For vec(C) in row-major order, H = (Gram ⊗ I).
    i, j = np.triu_indices(k, 1)
    pos = np.r_[i*k+j, k*k+i*k+j, np.arange(2*k*k, m*k)]
    neg = np.r_[j*k+i, k*k+j*k+i, np.arange(2*k*k, m*k)]
    mask = (pos != neg).astype(float)
    g = gram.copy()
    a = np.arange(m)
    g[a,a] += penalty*np.maximum(1e-16, g[a,a])

    def block(p, q):
        return g[p[:, None]//k, q[None, :]//k]*(p[:, None]%k == q[None, :]%k)

    cross = block(pos, neg)*mask[None, :]
    h = block(pos, pos)-cross-cross.T+block(neg, neg)*mask[:, None]*mask[None, :]
    b = rhs.ravel()[pos]-mask*rhs.ravel()[neg]
    x = np.linalg.solve(h, b)
    coeff = np.zeros(m*k)
    coeff[pos] = x
    coeff[neg] -= mask*x
    return coeff.reshape(m, k)


def cayley_step(x: np.ndarray, skew: np.ndarray, forcing: np.ndarray) -> np.ndarray:
    """Implicit midpoint for row vectors [B,K], skew matrices [B,K,K]."""
    if (x.ndim != 2 or forcing.shape != x.shape or skew.shape != (*x.shape, x.shape[-1])
            or not all(np.isfinite(a).all() for a in (skew, x, forcing))
            or not np.allclose(skew + skew.swapaxes(-1,-2), 0., atol=1e-10, rtol=0)):
        raise ValueError("Expected aligned finite inputs and skew generators")
    lhs = np.eye(x.shape[-1]) - .5*skew.swapaxes(-1, -2)
    # (x' - x)(I-S/2) = xS + forcing
    rhs = (x[:, None] @ skew)[:, 0] + forcing
    return x + np.linalg.solve(lhs, rhs[..., None])[..., 0]


@dataclass(frozen=True)
class MotionInputs:
    """A real current latent [B,D], five block sums [B,5,2] and forecasts [B,5,D]."""
    current: np.ndarray
    commands: np.ndarray
    rollout: np.ndarray | None


class OnlineMotion:
    """Sufficient-statistic learner for paired motion ablations in a fixed subspace."""

    def __init__(self, center: np.ndarray, axes: np.ndarray, *, use_predictor: bool):
        self.k = k = axes.shape[-1]
        if (center.ndim != 1 or axes.shape != (len(center), k) or k < 1
                or not np.isfinite(center).all() or not np.allclose(axes.T@axes, np.eye(k), atol=1e-9)):
            raise ValueError("Need a finite origin and an orthonormal basis")
        self.center = center.astype(np.float64).copy()
        self.axes = axes.astype(np.float64).copy()
        self.use_predictor = use_predictor
        m = 2*k+2+int(use_predictor)*k
        self.gram = np.zeros((2, m, m))
        self.rhs = np.zeros((2, m, k))
        self.count = 0
        self._pending = None
        self._frozen = False
        self._weights = None

    def coefficients(self) -> dict[str, np.ndarray]:
        """Return row-oriented coefficients, fitting all controls independently."""
        if self._weights is None:
            cut = 2*self.k
            translation = np.zeros_like(self.rhs[0])
            translation[cut:] = solve_ridge(self.gram[0, cut:, cut:], self.rhs[0, cut:])
            self._weights = {"ring":skew_fit(self.gram[0], self.rhs[0]),
                             "free_midpoint":solve_ridge(self.gram[0], self.rhs[0]),
                             "free":solve_ridge(self.gram[1], self.rhs[1]),
                             "translation":translation}
        return {k:v.copy() for k,v in self._weights.items()}

    def _features(self, inputs: MotionInputs) -> tuple[np.ndarray, np.ndarray]:
        z, u, p = inputs.current, inputs.commands, inputs.rollout
        if (z.ndim != 2 or z.shape[1:] != self.center.shape or not len(z)
                or u.shape != (len(z), 5, 2) or not np.isfinite(z).all() or not np.isfinite(u).all()
                or self.use_predictor != (p is not None)):
            raise ValueError("Bad current features, command blocks or predictor mode")
        x = (z-self.center) @ self.axes
        if p is None:
            return x, u.astype(np.float64)
        if p.shape != (len(z), 5, z.shape[1]) or not np.isfinite(p).all():
            raise ValueError("Bad predictor output")
        delta = np.diff(np.concatenate((z[:, None], p), 1), axis=1)
        return x, np.concatenate((u, delta@self.axes), 2)

    def predict(self, inputs: MotionInputs) -> dict[str, np.ndarray]:
        """Forecast [B,3,D] before observing any of this batch's outcomes."""
        if self._pending is not None:
            raise RuntimeError("Complete the pending batch")
        x, cmd = self._features(inputs)
        weights = self.coefficients()
        predictions = {}
        for name in VARIANTS:
            w = weights.get(name, weights["ring"])
            generators = w[:2*self.k].reshape(2, self.k, self.k)
            state, path = x, []
            for t in range(5):
                if name == "pooled":
                    if t not in IDX:
                        continue
                    state, feat = x, cmd[:, :t+1].sum(1)
                else:
                    # Only endpoints 1, 3, 5 are exposed. No query uses
                    # information beyond the endpoint it is scored on.
                    i = (0,2,1,3,4)[t] if name == "swap" else t
                    feat = cmd[:, i]
                skew = np.einsum("bi,ijk->bjk", feat[:, :2], generators)
                forcing = feat @ w[2*self.k:]
                if name == "free":
                    state = state + (state[:,None] @ skew)[:, 0] + forcing
                elif name == "free_midpoint":
                    rhs = (state[:, None] @ skew)[:, 0] + forcing
                    lhs = np.eye(self.k) - .5*skew.swapaxes(-1, -2)
                    state = state + np.linalg.solve(lhs, rhs[..., None])[..., 0]
                else:
                    state = cayley_step(state, skew, forcing)
                if t in IDX:
                    path.append(inputs.current+(state-x) @ self.axes.T)
            predictions[name] = np.stack(path, 1)
        if not self._frozen:
            self._pending = (x, cmd)
        return predictions

    def observe(self, actual: np.ndarray) -> None:
        """Update after receiving all five future encodings [B,5,D]."""
        if self._pending is None or self._frozen:
            raise RuntimeError("No eligible prediction")
        x, cmd = self._pending
        if actual.shape != (len(x), 5, len(self.center)) or not np.isfinite(actual).all():
            raise ValueError("Invalid visual targets")
        seq = np.concatenate((x[:, None], (actual-self.center) @ self.axes), 1)
        y = np.diff(seq, axis=1).reshape(-1, self.k)
        for i, point in enumerate((.5*(seq[:, :-1]+seq[:, 1:]), seq[:, :-1])):
            cross = cmd[..., :2, None]*point[..., None, :]
            design = np.concatenate((cross.reshape(len(x), 5, -1), cmd), 2).reshape(len(y), -1)
            self.gram[i] += design.T @ design
            self.rhs[i] += design.T @ y
        self.count += len(x)
        self._pending, self._weights = None, None

    def freeze(self) -> None:
        if self._pending is not None:
            raise RuntimeError("Incomplete update")
        self._frozen = True
