"""Prequential control from two JEPA Direct rollouts and one chosen outcome per active slot.

A caller supplies only the normal camera solution and execution history. This
module has no dependency on simulation branches, privileged states or data files.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from typing import NamedTuple, Sequence
from uuid import uuid4

import numpy as np
import torch

from . import frame_growth as frame
from . import return_memory as value


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).double()


def _receipt(label: str, *fields: np.ndarray) -> str:
    """Bind an in-flight request to one attempt. Never enter a predictor or a checkpoint."""
    stamp = sha256(label.encode())
    for x in fields:
        stamp.update(f"{x.dtype.str}:{x.shape}:".encode())
        stamp.update(x.tobytes())
    return stamp.hexdigest()


def _checksum(identity: tuple, rule: dict, matrices: dict) -> str:
    head = json.dumps((identity, rule), sort_keys=True, allow_nan=False)
    fields = sorted(matrices)
    return _receipt(head+repr(fields), *(matrices[k].detach().cpu().numpy() for k in fields))


@dataclass(frozen=True)
class DirectPlan:
    """One nominal JEPA rollout, with encoded observations and pending actions only.

    All arrays are FP32. History is in physical request units, not normalized
    model units or internally clipped torques. Each action block spans five steps.
    """
    start: np.ndarray        # [N,192]
    goal: np.ndarray         # [N,192]
    path: np.ndarray         # [N,5,192]
    blocks: np.ndarray       # [N,5,5D] standardized
    history: np.ndarray      # [N,5,D] physical

    def validate(self, n: int, d: int) -> None:
        for x, shape in ((self.start, (n, 192)), (self.goal, (n, 192)), (self.path, (n, 5, 192)),
                         (self.blocks, (n, 5, 5*d)), (self.history, (n, 5, d))):
            _require(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.shape == shape
                     and np.isfinite(x).all(), f"Expected finite FP32 plan input {shape}")

    def features(self, scale: np.ndarray, requests: np.ndarray) -> value.Events:
        previous = self.history.copy()
        previous -= scale[0]
        previous /= scale[1]
        return value.events(_tensor(self.start), _tensor(self.goal), _tensor(self.path),
                            _tensor(previous), _tensor(requests))


def alternatives(blocks: np.ndarray) -> np.ndarray:
    """[N,5,5D] to five normalized requests, using symmetric mean and zero-sum changes."""
    _require(isinstance(blocks, np.ndarray) and blocks.dtype == np.float32 and blocks.ndim == 3
             and blocks.shape[1:] in ((5, 10), (5, 25)) and np.isfinite(blocks).all(),
             "Expected a nominal five-block Direct plan")
    n, _, width = blocks.shape
    u = blocks.astype(np.float64).reshape(n, 25, width//5)
    mean = u.mean(axis=1, keepdims=True)
    requests = [blocks]
    for direction in (np.broadcast_to(mean, u.shape), u-mean):
        size = np.linalg.norm(direction, axis=2).max(axis=1)
        step = np.minimum(.2, .12/np.maximum(1.e-12, size))[:, None, None]
        for sign in (1, -1):
            requests.append((u+sign*(step*direction)).astype(np.float32).reshape(blocks.shape))
    return np.stack(requests, axis=1)


class First(NamedTuple):
    commands: np.ndarray
    prediction: frame.Forecast
    receipt: str


class Decision(NamedTuple):
    commands: np.ndarray
    plans: frame.Plans
    receipt: str


class _Issued(NamedTuple):
    nominal: torch.Tensor
    terminal: torch.Tensor
    history: np.ndarray
    innovation: torch.Tensor


class FrameController:
    """One online stream for a fixed JEPA model and three frozen value writers.

    Call issue, replan, feedback once per batch, including empty survivor sets.
    The caller stops individual plans on success. A new instance starts with no
    observations. Checkpoints are allowed only at completed batch boundaries.
    """

    def __init__(self, models: Sequence[value.ReturnMemory], scale: np.ndarray, source: str, *,
                 mode: str = "grow", device: str | torch.device = "cuda:0", fallback: bool = False):
        unit = np.asarray(scale, dtype=np.float64)
        _require(unit.shape in ((2, 2), (2, 5)) and np.isfinite(unit).all() and (unit[1] > 0.).all()
                 and isinstance(source, str) and source.strip() and type(fallback) is bool,
                 "Supply the deployment identity and positive command scales")
        self._scale = unit.copy()
        self._d = unit.shape[1]
        _require(len(models) == 3 and all(isinstance(m, value.ReturnMemory) and m.kind == "ring"
                 and m.d == self._d and not m.training for m in models), "Three matching ring writers required")
        self._models = tuple(deepcopy(m).cpu().double().requires_grad_(False) for m in models)
        signature = sha256(self._scale.tobytes())
        for net in self._models:
            for name, parameter in net.state_dict().items():
                _require(torch.isfinite(parameter).all().item() and (name != "scale" or (parameter > 0.).all()),
                         "Invalid writer parameters")
                signature.update(name.encode())
                signature.update(parameter.numpy().tobytes())
        self._identity = ("online-frame-v1", source, signature.hexdigest(), mode, fallback)
        self._receipt: str | None = None
        self._prototype = torch.empty(0, dtype=torch.float64, device=device)
        self._bank = frame.FrameBank(mode, self._prototype)
        self._first: _Issued | None = None
        self._target: torch.Tensor | None = None
        self._slots: np.ndarray | None = None

    @property
    def capacity(self) -> tuple[int, int]:
        """Number of active and allocated online columns, including any shadow column."""
        return self._bank.rule.depth, self._bank.rule.allocated

    @property
    def storage(self) -> dict[str, int]:
        """Numerical payloads in bytes, excluding caller-owned outputs and framework overhead."""
        def size(t):
            return t.nbytes if isinstance(t, np.ndarray) else t.numel()*t.element_size()
        aux = list(self._first or ()) + [self._target, self._slots]
        return dict(statistics=self._bank.nbytes,
                    pending=self._bank.pending_bytes + sum(size(x) for x in aux if x is not None),
                    frozen=sum(size(x) for m in self._models for x in m.state_dict().values()),
                    scale=self._scale.nbytes)

    @property
    def batch(self) -> int:
        return self._bank.rule.batches

    def _physical(self, blocks: np.ndarray) -> np.ndarray:
        commands = blocks.reshape(len(blocks), 25, self._d).copy()
        commands *= self._scale[1]
        commands += self._scale[0]
        _require(np.isfinite(commands).all(), "Invalid converted request")
        return commands

    @torch.no_grad()
    def issue(self, batch: int, nominal: DirectPlan) -> First:
        """Commit nominal requests and predicted z25 errors before any achieved image is accepted."""
        _require(self._first is self._target is None and type(batch) is int
                 and batch == self.batch and len(nominal.start) > 0, "Missing or out-of-order start")
        nominal.validate(len(nominal.start), self._d)
        commands = self._physical(nominal.blocks)
        x = nominal.features(self._scale, nominal.blocks[:, None])
        support = frame.features(self._models[0], x, self.capacity[1], self._bank.style)[:, 0]
        forecast = self._bank.issue(support.to(self._prototype.device))
        self._first = _Issued(x.base, _tensor(nominal.path[:, -1]), commands[:, -5:].copy(),
                              forecast.innovation.cpu().clone())
        self._receipt = _receipt(f"first/{batch}/{uuid4().hex}", commands)
        return First(commands, forecast, self._receipt)

    @torch.no_grad()
    def replan(self, batch: int, slots: np.ndarray, nominal: DirectPlan | None, *, receipt: str) -> Decision:
        """Accept only sorted surviving rows and their actual second Direct rollout."""
        first = self._first
        _require(first is not None and type(batch) is int and batch == self.batch
                 and isinstance(receipt, str) and receipt == self._receipt, "Missing or stale first plan")
        n = len(first.history)
        _require(isinstance(slots, np.ndarray) and slots.dtype == np.int64 and slots.ndim == 1
                 and (slots[1:] > slots[:-1]).all() and ((0 <= slots) & (slots < n)).all(),
                 "Require sorted, distinct, active slot numbers")
        count, allocated = len(slots), self.capacity[1]
        device = self._prototype.device
        live = torch.zeros(n, dtype=torch.bool)
        live[slots] = True
        if count:
            _require(nominal is not None, "Missing an active plan")
            nominal.validate(count, self._d)
            _require(np.array_equal(nominal.history, first.history[slots]), "Different execution history")
            options = alternatives(nominal.blocks)
            events = nominal.features(self._scale, options)
            query = frame.features(self._models[0], events, allocated, self._bank.style)
            observed, goal, path = map(_tensor, (nominal.start, nominal.goal, nominal.path))
            end, base = first.terminal[live], first.nominal[live]
            target = observed-end
            estimates = []
            for innovation in first.innovation[live].unbind(1):
                measured = value.evidence(end+innovation, observed, goal, path)
                support = value.Support(base, measured)
                estimates.append(torch.stack([m(events, support).probability for m in self._models]))
            probabilities = torch.stack(estimates)
            # Validate the entire command range before committing a decision.
            proposed = self._physical(options.reshape(count*5, 5, 5*self._d)).reshape(count, 5, 25, self._d)
        else:
            _require(nominal is None, "No observation is allowed after all slots stop")
            query = self._prototype.new_empty(0, 5, allocated, frame.WIDTH)
            target = self._prototype.new_empty(0, 192)
            probabilities = self._prototype.new_empty(allocated, 3, 0, 5)
            proposed = np.empty((0, 5, 25, self._d), dtype=np.float32)
        plans = self._bank.choose(live.to(device), query.to(device), probabilities.to(device), self._identity[-1])
        commands = proposed[np.arange(count), plans.action.cpu().numpy()]
        self._first = None
        self._target, self._slots = target.to(device), slots.copy()
        self._receipt = _receipt("second/"+receipt, slots, plans.action.cpu().numpy(), commands)
        return Decision(commands, plans, self._receipt)

    def feedback(self, batch: int, slots: np.ndarray, success: np.ndarray, *, receipt: str) -> dict:
        """Commit one observed success bit per chosen continuation, in issued order."""
        _require(type(batch) is int and batch == self.batch and self._target is not None
                 and isinstance(receipt, str) and receipt == self._receipt
                 and isinstance(slots, np.ndarray) and slots.dtype == np.int64 and np.array_equal(slots, self._slots)
                 and isinstance(success, np.ndarray) and success.dtype == np.bool_ and success.shape == slots.shape,
                 "Expected one actual outcome per live slot, in order")
        event = self._bank.commit(self._target, torch.from_numpy(success.copy()).to(self._prototype.device))
        self._target = self._slots = self._receipt = None
        return event

    def abort(self, *, receipt: str) -> None:
        """Discard a pending batch without using a fabricated label. The batch number stays open."""
        _require(isinstance(receipt, str) and receipt == self._receipt, "No matching batch")
        clean = frame.FrameBank(self._identity[-2], self._prototype)
        clean.rule, clean.vision, clean.value = self._bank.rule, self._bank.vision, self._bank.value
        self._bank = clean
        self._first = self._target = self._slots = self._receipt = None

    def state_dict(self) -> dict:
        """Snapshot the learning state on CPU. No frames, actions or unobserved labels are stored."""
        _require(self._first is self._target is None, "Cannot checkpoint a partial batch")
        matrices = {f"{kind}.{i}.{key}": getattr(r, key).cpu().clone()
                    for kind in ("vision", "value") for i, r in enumerate(getattr(self._bank, kind))
                    for key in ("gram", "rhs")}
        rule = asdict(self._bank.rule)
        return dict(identity=self._identity, rule=rule, matrices=matrices,
                    checksum=_checksum(self._identity, rule, matrices))

    def load_state_dict(self, data: dict) -> None:
        """Check dimensions, capacity and writer binding before atomically restoring an idle controller."""
        _require(self._first is self._target is None and isinstance(data, dict)
                 and set(data) == {"identity", "rule", "matrices", "checksum"} and data["identity"] == self._identity,
                 "Incompatible controller identity or outstanding batch")
        state = data["rule"]
        initial = frame.Admission.build(self._identity[-2])
        _require(isinstance(state, dict) and set(state) == set(asdict(initial))
                 and all(type(x) is type(getattr(initial, name)) for name, x in state.items()),
                 "Invalid admission metadata")
        rule = frame.Admission(**state)
        _require(rule.mode == initial.mode and 1 <= rule.depth <= rule.allocated <= frame.LIMIT
                 and rule.batches >= rule.windows >= 0 and rule.total >= rule.rows >= rule.windows
                 and isfinite(rule.visual) and isfinite(rule.brier)
                 and not (rule.windows >= 4 and rule.rows >= 8)
                 and (rule.shadow or not rule.trained) and (rule.trained or not rule.windows)
                 and (rule.windows or (not rule.rows and rule.visual == rule.brier == 0.)),
                 "Invalid admission state")
        if rule.mode in ("grow", "reserve") and (rule.depth > 1 or rule.trained):
            _require(rule.batches >= 2 + 5*(rule.depth-1) + int(rule.trained) + rule.windows
                     and rule.total >= 8 + 9*(rule.depth-1) + int(rule.trained) + rule.rows,
                     "Insufficient past evidence for recorded capacity")
        if rule.mode == "grow":
            columns = min(frame.LIMIT, rule.depth + int(rule.batches >= 2 and rule.total >= 8))
            _require(rule.allocated == columns, "Invalid growing capacity")
        else:
            _require(rule.allocated == initial.allocated and (rule.mode == "reserve" or rule.depth == initial.depth),
                     "Invalid fixed capacity")
        restored = frame.FrameBank(rule.mode, self._prototype)
        restored.rule = rule
        restored._grow()
        saved = data["matrices"]
        _require(isinstance(saved, dict) and len(saved) == 4*rule.allocated, "Incomplete statistics")
        for kind in ("vision", "value"):
            for i, row in enumerate(getattr(restored, kind)):
                for key in ("gram", "rhs"):
                    x = saved.get(f"{kind}.{i}.{key}")
                    _require(isinstance(x, torch.Tensor) and x.shape == getattr(row, key).shape
                             and x.dtype == torch.float64 and x.layout == torch.strided
                             and torch.isfinite(x).all(), "Invalid online statistics")
                    if key == "gram":
                        # x.T @ x may round opposite triangles differently. Check
                        # the bound on a copy and restore the original bits.
                        tol = 8*torch.finfo(x.dtype).eps * (rule.total+frame.WIDTH) * x.abs().max().item()
                        _require((x-x.T).abs().max().item() <= tol
                                 and torch.linalg.cholesky_ex(x).info.item() == 0
                                 and torch.linalg.eigvalsh((x+x.T)/2.)[0].item() >= frame.RIDGE-tol,
                                 "Invalid regularized normal matrix")
                    if rule.total == 0 or (rule.mode == "grow" and i >= rule.depth and not rule.trained):
                        _require(torch.equal(x.cpu(), getattr(row, key).cpu()), "Untrained column carries data")
                    setattr(row, key, x.detach().to(device=self._prototype.device, copy=True))
        _require(data["checksum"] == _checksum(self._identity, state, saved), "Checkpoint checksum mismatch")
        self._bank = restored
