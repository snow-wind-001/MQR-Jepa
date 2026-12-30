"""Online identification with causal, expandable orthogonal filters for two-axis commands.

Each retained response has a fixed prefix of the lattice. Appending poles
cannot change its forecast or its inverse. A new fit is provisional until
an independent subsequent batch confirms its predictive improvement.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod, sqrt

import torch

from .motor_memory import FLOAT, HORIZON, _path, _ridge, _valid
from .motor_online import BOUNDARY, improves


METHODS = ("lattice", "static", "one", "fixed", "ema", "exact", "cache", "parallel", "slow", "recent",
           "last_grid", "history")
CONTROLS = ("limited", "cleared", "last", "first_level", "drop_level", "swapped")
SEED_POLE = 1. / sqrt(2.)
GRID = tuple(i/40 for i in range(39))
GROW = ("lattice", "parallel", "slow", "recent")


def twist(h: torch.Tensor, x: torch.Tensor, pole: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate a state and input of common shape [...,2], preserving their joint norm."""
    if not 0. <= pole < 1. or h.shape != x.shape or not h.ndim or h.size(-1) != 2:
        raise ValueError("Invalid two-axis port or unstable pole")
    s = sqrt(1.-pole*pole)
    return pole*h + s*x, pole*x - s*h


def remainder(poles: tuple[float, ...], a: float) -> float:
    """Relative squared impulse energy missing after projecting onto the current basis."""
    if not all(0. <= v < 1. for v in (*poles, a)):
        raise ValueError("Poles must be stable")
    return (a*prod((p-a)/(1.-p*a) for p in poles))**2


@dataclass(frozen=True)
class State:
    """Total [B,2], last [B,2], and only the retained ports [B,k,2]."""
    total: torch.Tensor
    last: torch.Tensor
    ports: torch.Tensor

    def take(self, indices: torch.Tensor) -> State:
        return State(self.total[indices], self.last[indices], self.ports[indices])

    @property
    def nbytes(self) -> int:
        return sum(v.untyped_storage().nbytes() for v in (self.total, self.last, self.ports))


@dataclass(frozen=True)
class Model:
    """An immutable slot. Index is the grid ID, not a physical regime label."""
    index: int
    depth: int
    gain: torch.Tensor

    @property
    def a(self) -> float:
        return GRID[self.index]

    def record(self) -> list:
        return [self.index, self.depth, self.gain.tolist()]


class Filter:
    """The exact bank stores each leaky sum. Other banks only store the chosen prefix."""

    def __init__(self, name: str, device: str | torch.device):
        if name not in METHODS:
            raise ValueError("Unknown actuator study")
        self.name = name
        self.poles = {"one": (SEED_POLE,), "fixed": (SEED_POLE,)*3, "ema": (.25, .5, .875),
                      "cache": (0.,)*3, "history": (0.,)*(HORIZON-1), "exact": GRID[1:]}.get(name, ())
        self.grid = torch.tensor(GRID, dtype=FLOAT, device=device)
        self.device = self.grid.device
        self._rebuild()

    def _rebuild(self) -> None:
        p = self.grid.new_tensor(self.poles)
        self._p = p[:, None]
        # X_0 is always the last command. Static identification is intentionally restricted to a=0.
        a = self.grid if self.poles or self.name == "last_grid" else self.grid[:1]
        self._weights = {}
        if self.name == "exact":
            self._weights[len(p)] = torch.eye(len(a), device=self.device, dtype=FLOAT)
            return
        if self.name == "history":
            self._weights[len(p)] = a[:, None].pow(torch.arange(HORIZON, device=self.device))
            return
        one = torch.ones_like(a)
        terms = [one]
        factor = -a
        self._weights[0] = one[:, None]
        for j, pole in enumerate(self.poles, 1):
            if self.name in ("parallel", "ema"):
                q = p[:j]
                gram = 1./(1.-q[:, None]*q[None, :])
                cross = a[None, :]/(1.-q[:, None]*a[None, :])
                extra = torch.linalg.solve(gram, cross).T
                self._weights[j] = torch.cat((one[:, None], extra), dim=1)
            else:
                if self.name == "cache":
                    terms.append(a.pow(j))
                else:
                    terms.append(factor*sqrt(1.-pole*pole)/(1.-pole*a))
                    factor = factor*(pole-a)/(1.-pole*a)
                self._weights[j] = torch.stack(terms, dim=1)

    @property
    def table_bytes(self) -> int:
        return sum(v.untyped_storage().nbytes() for v in (self._p, self.grid, *self._weights.values()))

    def grow(self, a: float) -> bool:
        """Append at most one pole after evidence, never re-encoding the completed prefix."""
        if self.name not in GROW or len(self.poles) >= 3:
            return False
        if self.poles and remainder(self.poles, a) <= .01:
            return False
        self.poles += (a if self.poles else SEED_POLE,)
        self._rebuild()
        return True

    def stream(self, commands: torch.Tensor) -> State:
        _valid(commands, (len(commands), HORIZON, 2), self.device)
        total = commands.new_zeros(len(commands), 2)
        last = total.clone()
        h = commands.new_zeros(len(commands), len(self.poles), 2)
        for u in commands.unbind(1):
            total = total + u
            if self.poles:
                if self.name in ("cache", "history"):
                    h = torch.cat((last[:, None], h[:, :-1]), dim=1)
                elif self.name in ("parallel", "ema"):
                    h = self._p*h + last[:, None]
                elif self.name == "exact":
                    h = self._p*h + u[:, None]
                else:
                    rows, v = [], -last
                    for x, p in zip(h.unbind(1), self.poles, strict=True):
                        state, v = twist(x, v, p)
                        rows.append(state)
                    h = torch.stack(rows, dim=1)
            last = u
        return State(total, last.clone(), h)

    def estimate(self, state: State, depth: int, index: int | None = None) -> torch.Tensor:
        """Known pole -> [B,2]. Candidate grid -> [number of poles,B,2]."""
        if depth not in self._weights or depth > state.ports.shape[1]:
            raise ValueError("Unavailable memory")
        w = self._weights[depth]
        if index is not None and not 0 <= index < len(w):
            raise ValueError("Unknown coefficient")
        x = torch.cat((state.last[:, None], state.ports[:, :depth]), dim=1)
        if index is not None:
            return (w[index, :, None]*x).sum(1)
        return torch.einsum("ak,bkd->abd", w, x)

    def fit(self, state: State, target: torch.Tensor) -> Model:
        depth = len(self.poles)
        _valid(target, (len(state.total), 2), self.device)
        check_size = len(state.total) > 0 and state.ports.shape[1] == depth
        if not check_size:
            raise ValueError("Need a non-empty batch of current observations")
        past = self.estimate(state, depth)
        a = self.grid[:len(past)]
        g = a + (1.-a)*BOUNDARY
        x = state.total[None] - g[:, None, None]*past
        delta = _ridge(x, target[None] - x)
        loss = (x + x@delta - target[None]).square().sum((1, 2)) + delta.square().sum((1, 2))
        i = int(loss.argmin())
        return Model(i, depth, delta[i] + torch.eye(2, dtype=FLOAT, device=self.device))

    def predict(self, state: State, model: Model | None) -> torch.Tensor:
        if model is None:
            return state.total - BOUNDARY*state.last
        past = self.estimate(state, model.depth, model.index)
        g = model.a + (1.-model.a)*BOUNDARY
        return (state.total-g*past) @ model.gain

    def solve(self, state: State, model: Model, plan: torch.Tensor, mode: str = "keep") -> torch.Tensor:
        """Correct [B,25,2] nominal requests with a constrained inverse of a causal response."""
        _valid(plan, (len(state.total), HORIZON, 2), self.device)
        if mode not in ("keep", *CONTROLS):
            raise ValueError("Unknown intervention")
        if mode == "cleared":
            past = torch.zeros_like(state.last)
        elif mode == "last":
            past = state.last
        else:
            count = min(1, model.depth) if mode == "first_level" else model.depth
            if mode == "drop_level":
                count = max(0, model.depth-1)
            past = self.estimate(state, count, model.index)
        a = model.a
        g = a + (1.-a)*BOUNDARY
        decay = plan.new_tensor([a**t for t in range(HORIZON+1)])
        offset = (past @ model.gain)[:, None] * (g*(1.-decay[1:]))[:, None]
        kernel = (1.-g*decay[:-1])[:, None, None]*model.gain[None]
        matrix = _path(kernel)
        target = plan.cumsum(1) - BOUNDARY*(plan - state.last[:, None])
        error = (target-offset).flatten(1) - plan.flatten(1) @ matrix
        delta = _ridge(matrix.T, error.T).T.reshape_as(plan)
        return plan + delta / delta.norm(dim=2).amax(1).clamp_min(1.)[:, None, None]


class ResponseBank:
    """Predict, reveal and dispatch, then update. Each call is specific to one stream."""

    def __init__(self, name: str, device: str | torch.device, *, interventions: bool = False):
        if interventions and name != "lattice":
            raise ValueError("Interventions require the primary bank")
        self.name = name
        self.basis = Filter(name, device)
        self.controls = interventions
        self.stable: dict[int, Model] = {}
        self.pending: dict[int, Model] = {}
        self.active = self.serial = 0
        self._stage = "ready"

    @torch.no_grad()
    def begin(self, commands: torch.Tensor) -> torch.Tensor:
        if self._stage != "ready" or not len(commands):
            raise RuntimeError("Unclosed batch or no commands")
        self._observed = self.basis.stream(commands)
        self._heads = {0: None, **self.stable}
        if self.name != "slow":
            self._heads.update(self.pending)
        self._ordered = list(self._heads)
        self._pre = torch.stack([self.basis.predict(self._observed, m) for m in self._heads.values()], 1)
        if self.controls:
            other = torch.cat((commands[:, :5], commands[:, 10:15], commands[:, 5:10], commands[:, 15:]), 1)
            self._other = self.basis.stream(other)
        self._stage = "committed"
        return self._pre[:, self._ordered.index(self.active)].clone()

    def _adjust(self, selected: torch.Tensor, nominal: torch.Tensor, mode: str) -> torch.Tensor:
        result = nominal.clone()
        for version, model in self._heads.items():
            if not version:
                continue
            take = torch.where(selected == version)[0]
            if len(take):
                source = self._other if mode == "swapped" else self._observed
                state = source.take(self._live[take])
                result[take] = self.basis.solve(state, model, nominal[take], mode)
        return result

    @torch.no_grad()
    def issue(self, live: torch.Tensor, revealed: torch.Tensor, valid: torch.Tensor,
              nominal: torch.Tensor) -> tuple[dict, dict]:
        """Each row sees its own measured displacement only. No updates happen here."""
        if self._stage != "committed":
            raise RuntimeError("Missing predictions")
        n = len(live)
        device = self.basis.device
        if (live.shape != (n,) or live.device != device or live.dtype != torch.long or
                (n and (live[0] < 0 or live[-1] >= len(self._pre) or (live[1:] <= live[:-1]).any())) or
                valid.shape != (n,) or valid.device != device or valid.dtype != torch.bool):
            raise ValueError("Unknown or duplicate survivor")
        _valid(revealed, (n, 2), device)
        _valid(nominal, (n, HORIZON, 2), device)
        ids = torch.tensor(self._ordered, dtype=torch.long, device=device)
        loss = (self._pre[live]-revealed[:, None]).square().sum(-1)
        score = loss + .25*(ids != self.active).to(FLOAT)
        chosen = torch.where(valid, ids[score.argmin(1)], self.active)
        self._live = live.clone()
        self._support = self._observed.take(live[valid])
        self._target = revealed[valid].clone()
        self._loss = loss[valid, :1+len(self.stable)]
        plans = {self.name: self._adjust(chosen, nominal, "keep")}
        routes = {self.name: chosen}
        if self.controls:
            kept = score.masked_fill((ids != 0) & (ids != self.active), torch.inf)
            routes["limited"] = torch.where(valid, ids[kept.argmin(1)], self.active)
            for key in CONTROLS:
                plans[key] = self._adjust(routes.get(key, chosen), nominal, key)
        self._stage = "issued"
        return plans, routes

    def _score(self, m: Model) -> float:
        pred = self.basis.predict(self._support, m)
        return float((pred-self._target).square().sum(-1).clamp_max(25.).mean())

    def _learn(self, log: dict) -> None:
        values = self._loss.clamp_max(25.).mean(0).tolist()
        if not all(isfinite(v) for v in values):
            raise FloatingPointError("Invalid response error")
        best = min(values)
        self.active = [0, *self.stable][values.index(best)]
        log["existing"] = values
        if self.pending and self.name != "recent":
            (number, prior), = self.pending.items()
            score = self._score(prior)
            log["validation"] = score
            if best > .25 and improves(score, best):
                if len(self.stable) == 3:
                    first = next(iter(self.stable))
                    del self.stable[first]
                    log["evict"] = first
                self.stable[number] = prior
                best = score
                self.active = number
                log["admit"] = number
        self.pending.clear()
        head = self.basis.fit(self._support, self._target)
        loss = self._score(head)
        log["fit"] = head.record()
        log["loss"] = loss
        useful = best > .25 and improves(loss, best)
        if useful or self.name == "recent":
            self.serial += 1
            self.pending[self.serial] = head
            if self.name != "slow":
                self.active = self.serial
        if useful and self.basis.grow(head.a):
            log["appended"] = self.basis.poles[-1]

    @torch.no_grad()
    def finish(self) -> dict:
        """Commit new readouts and coordinates only for use by subsequent batches."""
        if self._stage != "issued":
            raise RuntimeError("All requests must precede learning")
        log = dict(poles=list(self.basis.poles), active=self.active, stable=list(self.stable),
                   pending=list(self.pending), support=len(self._target),
                   history_bytes=self._observed.nbytes, table_bytes=self.basis.table_bytes)
        if len(self._target) >= 6:
            self._learn(log)
        log.update(next=self.active, temporary=list(self.pending), versions=list(self.stable))
        for field in ("_live", "_target", "_support", "_pre", "_observed", "_loss", "_ordered", "_heads"):
            delattr(self, field)
        if self.controls:
            del self._other
        self._stage = "ready"
        return log
