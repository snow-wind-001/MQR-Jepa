"""Cross-batch Reacher adaptation from a camera proxy, never from task labels."""
from __future__ import annotations

from copy import copy

import numpy as np
import torch

from .coast_observer import extent, propagate
from .coast import cancel_impulse
from .interaction_ring import HistoryRing
from .stream_admission import StreamAdmission


class BendReadout:
    """Online ridge fit on completed parallel batches. Store no camera images."""
    def __init__(self, width: int):
        self.gram = np.eye(width, dtype=np.float64)
        self.rhs = np.zeros(width, dtype=np.float64)
        self.count = 0

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x @ np.linalg.solve(self.gram, self.rhs), -1., 1.)

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        if (x.shape != (len(y), len(self.rhs)) or y.ndim != 1
                or not (np.isfinite(x).all() and np.isfinite(y).all())):
            raise ValueError("Invalid completed batch")
        self.gram += x.T @ x
        self.rhs += x.T @ y
        self.count += len(y)


class ProxyAdmission:
    """One frozen menu per region, fitted on completed, valid RGB proxies.

    Proposals share the old policy's pre-update residuals. Only the grow
    alternative adds a second, independently seeded 16-D orthogonal state.
    """
    def __init__(self):
        self.gate = StreamAdmission()
        self.candidates, self.dynamic, self.limited = {}, {}, {}
        self.pending = None
        self.events = []

    @staticmethod
    @torch.inference_mode()
    def _features(x: np.ndarray, tokens: np.ndarray, ring: HistoryRing | None) -> np.ndarray:
        if ring is None:
            return x
        state = ring(torch.as_tensor(tokens, dtype=torch.float32)).numpy()
        return np.column_stack((x, state))

    def train(self, i: int, rows: list) -> None:
        x, tokens, base, target = (np.stack(f) for f in zip(*rows, strict=True))
        new = HistoryRing(202, 16, seed=8117+i).requires_grad_(False).eval()
        fitted = {}
        for kind, ring in (("readout", None), ("grow", new)):
            design = self._features(x, tokens, ring)
            # Unit ridge in dual form. No retention of training rows.
            coef = design.T @ np.linalg.solve(design @ design.T + np.eye(len(x)), target-base)
            fitted[kind] = ring, coef
        self.candidates[i] = fitted

    def correct(self, x: np.ndarray, tokens: np.ndarray, base: np.ndarray, branch: tuple) -> np.ndarray:
        ring, coef = branch
        return np.clip(base + self._features(x, tokens, ring) @ coef, -1., 1.)

    def validate(self, i: int, rows: list) -> dict:
        x, tokens, base, target = (np.stack(f) for f in zip(*rows, strict=True))
        predictions = {"keep": base}
        for method, branch in self.candidates[i].items():
            predictions[method] = self.correct(x, tokens, base, branch)
        scores = {}
        for name, prediction in predictions.items():
            mse = float(np.square(target-prediction).mean())
            # This interface needs a [0,1] guard. A bounded continuous
            # proxy has squared range four. No outcome label is observed.
            scores[name] = {"objective": mse, "brier": mse/4.}
        return scores

    def plan(self, x: np.ndarray, tokens: np.ndarray, base: np.ndarray) -> tuple[dict, dict]:
        if self.pending is not None:
            raise RuntimeError("Unsettled local batch")
        # A shadow begin reads existing prototypes only. Missing proxies are
        # unknown at issue time. Commit only observed rows when settling.
        routes, revisit = copy(self.gate).begin(x[:, -16:])
        self.pending = x.copy(), tokens.copy(), base.copy(), routes
        result, stats = {}, {"unmatched": int((routes < 0).sum())}
        for name, bank in (("dynamic", self.dynamic), ("readout_only", self.limited)):
            out = base.copy()
            active, grown = np.zeros((2, len(x)), bool)
            for i, branch in bank.items():
                use = routes == i
                if use.any():
                    out[use] = self.correct(x[use], tokens[use], base[use], branch)
                    active |= use
                    if branch[0] is not None:
                        grown |= use
            result[name] = out
            stats[name] = dict(applied=int(active.sum()), grown=int(grown.sum()),
                               revisit=int((active & revisit).sum()))
        return result, stats

    def settle(self, target: np.ndarray, valid: np.ndarray) -> None:
        if self.pending is None:
            raise RuntimeError("No pending admission")
        x, tokens, base, original = self.pending
        if (valid.dtype != bool or valid.shape != (len(base),) or target.shape != valid.shape
                or not np.isfinite(target[valid]).all() or np.any(np.abs(target[valid]) > 1)):
            raise ValueError("Invalid camera proxies or mask")
        if valid.any():
            routes, _ = self.gate.begin(x[valid, -16:])
            if not np.array_equal(routes, original[valid]):
                raise RuntimeError("Prototypes changed before visual feedback")
            rows = [(x[j].copy(), tokens[j].copy(), base[j], target[j]) for j in np.flatnonzero(valid)]
            decisions = self.gate.finish(rows, self.train, self.validate)
            for event in decisions:
                if event["event"] == "trial":
                    continue
                i = event["region"]
                menu = self.candidates.pop(i)
                for bank, key in ((self.dynamic, "event"), (self.limited, "limited")):
                    if event[key] != "keep":
                        bank[i] = menu[event[key]]
            self.events.extend(decisions)
        self.pending = None


class CameraTransfer:
    """Endpoint appearance + interaction memory to predict bend from past proxy labels.

    An entire 50-environment World is one time step for the persistent learner.
    The ongoing batch never fits the readout that issued its own commands.
    """
    def __init__(self):
        self.ring = HistoryRing(202, 16, seed=7033).eval().requires_grad_(False)
        self.learners = {"ring": BendReadout(209), "endpoint": BendReadout(193)}
        self.local = ProxyAdmission()
        self.pending = None

    @staticmethod
    def tokens(path: np.ndarray, issued: np.ndarray) -> np.ndarray:
        delta = np.diff(path, axis=1)
        blocks = issued.clip(-1., 1.).reshape(len(path), 5, 10)
        return np.concatenate((delta, blocks*4.), axis=2)

    @torch.inference_mode()
    def features(self, path: np.ndarray, measured: np.ndarray, issued: np.ndarray) -> dict:
        """Use [B,6,192] initial+predictions, [B,192] observed, [B,25,2] sent."""
        n = len(path)
        if (path.shape != (n, 6, 192) or measured.shape != (n, 192)
                or issued.shape != (n, 25, 2) or not n
                or any(not np.isfinite(v).all() for v in (path, measured, issued))):
            raise ValueError("Expected finite first-stage traces")
        # All five visual forecasts are available from the first CEM solve.
        tokens = self.tokens(path, issued)
        h = self.ring(torch.tensor(tokens, dtype=torch.float32)).numpy().astype(float)
        x = np.column_stack((measured/np.sqrt(192.), np.ones(n)))
        return {"ring": np.column_stack((x, h)), "endpoint": x}

    def plan(self, path: np.ndarray, measured: np.ndarray, issued: np.ndarray,
             queue: np.ndarray) -> dict:
        """Lock every learned policy before accepting the camera-proxy targets."""
        if self.pending is not None:
            raise RuntimeError("Previous batch has not settled")
        feat = self.features(path, measured, issued)
        bends = {k: learner.predict(feat[k]) for k, learner in self.learners.items()}
        bends["frozen"] = np.zeros(len(issued))
        local, self.usage = self.local.plan(feat["ring"], self.tokens(path, issued), bends["ring"])
        bends.update(local)
        plans = {k: compensate(issued, queue, bend) for k, bend in bends.items()}
        self.pending = feat, bends
        return plans

    def observe(self, image: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
        """Evaluate the visual proxy after commitment. Does not update any learner."""
        if self.pending is None or len(image) != len(self.pending[0]["ring"]):
            raise RuntimeError("Expected a matching committed batch")
        target, ok = extent(image)
        _, bends = self.pending
        errors = {k: float(np.square(v[ok]-target[ok]).sum()) for k, v in bends.items()}
        return errors, target, ok

    def settle(self, image: np.ndarray) -> None:
        """Apply feedback once after execution, synchronously across live rows."""
        _, target, ok = self.observe(image)
        self.local.settle(target, ok)
        for k, learner in self.learners.items():
            learner.update(self.pending[0][k][ok], target[ok])
        self.pending = None


def compensate(issued: np.ndarray, queue: np.ndarray, bend: np.ndarray) -> np.ndarray:
    """All non-native arms share the prior two-link model and 0.12 norm bound."""
    n = len(issued)
    knots = torch.as_tensor(bend, dtype=torch.float64)[:, None].expand(n, 6)
    state = propagate(knots, torch.zeros(n, 5, 2), torch.as_tensor(issued), "end")
    return cancel_impulse(queue, state.full.numpy())
