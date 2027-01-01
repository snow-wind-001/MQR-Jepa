"""Batch-causal response calibration of an already-computed INTACT plan."""
from __future__ import annotations

import numpy as np
import torch

from mqr.jepa.interaction_ring import HistoryRing

ARMS = ("direct", "frozen", "ring", "mean", "swap")


def _tokens(seen: np.ndarray, commands: np.ndarray) -> np.ndarray:
    """[N,7,192] current/goal/predictions, [N,5,10] five control blocks."""
    if (seen.shape != (len(seen), 7, 192) or commands.shape != (len(seen), 5, 10)
            or not len(seen) or not np.isfinite(seen).all() or not np.isfinite(commands).all()):
        raise ValueError("Invalid INTACT trajectories")
    z = seen[:, [0, 2, 3, 4, 5, 6]].astype(float)
    direction = z[:, -1] - z[:, 0]
    size = np.linalg.norm(direction, axis=1, keepdims=True).clip(min=1.e-6)
    changes = np.diff(z, axis=1)
    progress = np.sum(changes*direction[:, None], axis=2) / (size*size)
    speed = np.linalg.norm(changes, axis=2) / size
    return np.concatenate((commands, progress[..., None], speed[..., None]), 2)


def response(seen: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Bounded error along the predicted displacement, measured at replanning."""
    if (measured.shape != (len(seen), 192) or not np.isfinite(measured).all()
            or seen.shape != (len(seen), 7, 192) or not np.isfinite(seen).all()):
        raise ValueError("Invalid endpoint")
    motion = seen[:, -1].astype(float)-seen[:, 0]
    error = measured.astype(float)-seen[:, -1]
    ratio = (error*motion).sum(1) / (motion*motion).sum(1).clip(min=1.e-6)
    return np.clip(ratio, -.5, .5)


class Calibration:
    """One readout per checkpoint and method. No state crosses checkpoints.

    The five-token keys combine commands and nominal progress. A ridge readout
    predicts signed response error. Only the completed first segments of a
    previous synchronous batch may contribute to current weights.
    """

    def __init__(self) -> None:
        self.ring = HistoryRing(12, width=16, seed=7).double().eval().requires_grad_(False)
        self.gram = {k: np.eye(17) for k in ("ring", "mean", "swap")}
        self.rhs = {k: np.zeros(17) for k in self.gram}
        self.count = 0
        self._pending = None

    @torch.no_grad()
    def keys(self, seen: np.ndarray, commands: np.ndarray) -> dict:
        x = _tokens(seen, commands)
        means = x.mean(1)
        # All three memories include a constant intercept and have at most 17 entries.
        means /= np.maximum(1., np.linalg.norm(means, axis=1, keepdims=True))
        values = dict(ring=self.ring(torch.as_tensor(x)).numpy(),
                      mean=np.pad(means, ((0, 0), (0, 4))),
                      swap=self.ring(torch.as_tensor(x[:, ::-1].copy())).numpy())
        return {k: np.column_stack((v, np.ones(len(x)))) for k, v in values.items()}

    def propose(self, first: dict, second: dict) -> tuple[dict, dict]:
        """Return second-block plans [N,5,10] before updating any row in this batch."""
        if self._pending is not None:
            raise RuntimeError("Previous batch not committed")
        first_keys = self.keys(first["seen"], first["nominal"])
        next_keys = self.keys(second["seen"], second["nominal"])
        target = response(first["seen"], second["seen"][:, 0])
        if len(target) != len(second["nominal"]):
            raise ValueError("Inconsistent live slots")
        u = second["nominal"]
        # Scale standardized action deviations by at most 10%. No new JEPA calls.
        plans = {"direct": u.copy()}
        plans["frozen"] = (u * (1.-.1*target[:, None, None])).astype(np.float32)
        errors = {"frozen": float(target @ target)}
        for name in self.gram:
            weight = np.linalg.solve(self.gram[name], self.rhs[name])
            estimate = np.clip(next_keys[name] @ weight, -.5, .5)
            plans[name] = (u * (1.-.1*(target + estimate)[:, None, None])).astype(np.float32)
            residual = target - np.clip(first_keys[name] @ weight, -.5, .5)
            errors[name] = float(residual @ residual)
        self._pending = first_keys, target
        return plans, errors

    def commit(self) -> None:
        """Publish the delayed update. No simulator state or success argument exists."""
        if self._pending is None:
            raise RuntimeError("No pending observations")
        keys, y = self._pending
        for name, x in keys.items():
            self.gram[name] += x.T@x
            self.rhs[name] += x.T@y
        self.count += len(y)
        self._pending = None


class RegionalCalibration:
    """A delayed comparison of local readout vs local readout plus a new ring.

    Discovery sees the original five-block nominal history state. Support and
    validation use measured first segments. Actual second-plan routes query a
    frozen copy of the bank using *second* plan histories.
    """
    arms = ("regional", "limited")

    def __init__(self) -> None:
        from mqr.jepa.stream_admission import StreamAdmission
        self.discovery = StreamAdmission()
        self.query = Calibration()
        self.trials = {}
        self.choices = {arm: {} for arm in self.arms}
        self._pending = None

    def _train(self, index: int, samples: list) -> None:
        x, tokens, y = (np.stack(q) for q in zip(*samples, strict=True))
        extra = HistoryRing(12, width=16, seed=8+index).double().eval().requires_grad_(False)
        extended = np.column_stack((x, extra(torch.as_tensor(tokens)).numpy()))

        def fit(features):
            return np.linalg.solve(np.eye(features.shape[1]) + features.T@features, features.T@y)
        self.trials[index] = extra, fit(x), fit(extended)

    def _predict(self, index: int, method: str, x: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        if method == "keep":
            return np.zeros(len(x))
        extra, small, large = self.trials[index]
        if method == "grow":
            design = np.column_stack((x, extra(torch.as_tensor(tokens)).numpy()))
            return np.clip(design @ large, -.5, .5)
        if method != "readout":
            raise ValueError("Unknown local rule")
        return np.clip(x @ small, -.5, .5)

    def _validate(self, index: int, samples: list) -> dict:
        x, tokens, y = (np.stack(q) for q in zip(*samples, strict=True))
        scores = {}
        for name in ("keep", "readout", "grow"):
            estimate = self._predict(index, name, x, tokens)
            # A binary direction-of-innovation guard. Never use a success label.
            scores[name] = dict(objective=float(np.mean((y-estimate)**2)),
                                brier=float(np.mean(((y > 0)-(.5+estimate))**2)))
        return scores

    def propose(self, first: dict, second: dict) -> dict:
        """Lock all plans before opening the first-segment packet for learning."""
        from copy import deepcopy
        if self._pending is not None:
            raise RuntimeError("Previous regional batch outstanding")
        a, b = [self.query.keys(q["seen"], q["nominal"])["ring"] for q in (first, second)]
        s, t = [_tokens(q["seen"], q["nominal"]) for q in (first, second)]
        actual = response(first["seen"], second["seen"][:, 0])
        if len(a) != len(b):
            raise ValueError("Unpaired plans")
        second_route, _ = deepcopy(self.discovery).begin(b[:, :-1])
        first_route, _ = self.discovery.begin(a[:, :-1])
        diag = dict(regions_before=len(self.discovery.regions),
                    first_matched=int((first_route >= 0).sum()),
                    second_matched=int((second_route >= 0).sum()), used={})
        outputs = {}
        for arm in self.arms:
            prediction = np.zeros(len(a))
            counts = dict(keep=0, readout=0, grow=0)
            for region in np.unique(second_route):
                pick = self.choices[arm].get(int(region), "keep")
                mask = second_route == region
                counts[pick] += int(mask.sum())
                prediction[mask] = self._predict(int(region), pick, b[mask], t[mask])
            diag["used"][arm] = counts
            factor = 1. - .1 * (actual + prediction)
            outputs[arm] = (second["nominal"]*factor[:, None, None]).astype(np.float32)
        self._pending = list(zip(a, s, actual, strict=True)), diag
        return outputs

    def commit(self) -> dict:
        if self._pending is None:
            raise RuntimeError("No pending regional observations")
        rows, diag = self._pending
        events = self.discovery.finish(rows, self._train, self._validate)
        for event in events:
            if event["event"] != "trial":
                self.choices["regional"][event["region"]] = event["event"]
                self.choices["limited"][event["region"]] = event["limited"]
        self._pending = None
        return dict(**diag, events=events, seen=[r.seen for r in self.discovery.regions],
                    statuses=[r.status for r in self.discovery.regions])
