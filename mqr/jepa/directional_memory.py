"""Compress a five-block JEPA plan and predict visual effects of small command changes.

The learned model sees the nominal rollout only. One signed accumulator per
temporal pattern makes changing the sign of a proposed direction exact. It is
shared by all memory controls, including the ablation without a recurrent state.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn

from .zero_fusion import apply_cyclic_givens

TIMES = (5, 15, 20, 25)
BLOCKS = (0, 2, 3, 4)
AMPLITUDE = .12
SHAPES = ((1, 1, 1, 1, 1), (1, 1, -1, -1, 0), (1, -1, 1, -1, 0), (1, -1, -1, 1, 0))
KINDS = ("ring", "plane", "sum", "last", "fifo", "gru", "commands", "total", "signed")
STATE = 24
VISUAL = 12
TIME_WEIGHTS = (0., .4, .35, .25)
MARGIN = .02


def _check(x: torch.Tensor, shape: tuple, like: torch.Tensor) -> None:
    if (x.shape != shape or not x.is_floating_point() or x.device != like.device
            or x.dtype != like.dtype or not torch.isfinite(x).all()):
        raise ValueError("Expected finite, aligned floating point inputs")


def features(start: torch.Tensor, goal: torch.Tensor, path: torch.Tensor,
             requests: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """Map [N,5,Z] predictions and standardized commands to [N,5,4D+12].

    All Z operations are differences and scalar products within one model.
    Neither a coordinate basis nor a weight ID is shared between releases.
    The preceding action block has shape [N,5,D] in the same command units.
    """
    if start.ndim != 2 or not len(start) or start.size(1) == 0 or history.ndim != 3:
        raise ValueError("Expected [N,Z] and [N,5,D]")
    n, z = start.shape
    d = history.size(2)
    if d not in (2, 5):
        raise ValueError("Expected planar or five-dimensional commands")
    for v, shape in ((start, (n, z)), (goal, (n, z)), (path, (n, 5, z)),
                     (requests, (n, 5, 5*d)), (history, (n, 5, d))):
        _check(v, shape, start)
    u = requests.reshape(n, 5, 5, d)
    previous = torch.cat((history[:, None], u[:, :-1]), dim=1)
    command = torch.cat((u.mean(2), u[:, :, -1]-u[:, :, 0],
                         previous.mean(2), u[:, :, 0]-previous[:, :, -1]), -1)
    left = torch.cat((start[:, None], path[:, :-1]), 1)
    delta = path-left
    prev = torch.cat((torch.zeros_like(delta[:, :1]), delta[:, :-1]), 1)
    direction = (goal-start)[:, None].expand_as(path)
    before, after = goal[:, None]-left, goal[:, None]-path
    taken = path-start[:, None]

    def dot(a, b):
        return (a*b).mean(-1)

    def cosine(a, b):
        return dot(a, b)/((dot(a, a)+1.e-6)*(dot(b, b)+1.e-6)).sqrt()

    scale = dot(direction, direction)+.01
    terms = [torch.log1p(dot(v, v)) for v in (direction, before, after, delta, taken)]
    terms += [cosine(delta, v) for v in (direction, before, prev)]
    terms += [cosine(taken, direction), dot(delta, direction)/scale,
              dot(taken, direction)/scale, (dot(before, before)-dot(after, after))/scale]
    return torch.cat((command, torch.stack(terms, -1)), -1)


def progress(start: torch.Tensor, goal: torch.Tensor, actual: torch.Tensor, floor: float) -> torch.Tensor:
    """Log decrease in squared distance for aligned inputs [...,Z]. Larger is better."""
    if floor <= 0. or not math.isfinite(floor):
        raise ValueError("Positive distance floor required")
    return ((start-goal).square().mean(-1)+floor).log()-((actual-goal).square().mean(-1)+floor).log()


class Labels(NamedTuple):
    base: torch.Tensor             # [N,4]
    odd: torch.Tensor              # [N,4,2] for the two tested patterns
    even: torch.Tensor
    single: torch.Tensor           # base available
    pair: torch.Tensor             # both signs available
    triple: torch.Tensor           # both signs and nominal available


def contrasts(advances: torch.Tensor, present: torch.Tensor) -> Labels:
    """Use no imputations for a missing arm and count the identical t5 prefix once."""
    if (advances.ndim != 3 or advances.shape[1:] != (5, 4) or present.shape != advances.shape
            or not len(advances) or present.dtype != torch.bool or not advances.is_floating_point()
            or present.device != advances.device or not torch.isfinite(advances[present]).all()
            or (present[..., 1:] & ~present[..., :-1]).any()
            or not torch.equal(present[:, 1:3, 0], present[:, 3:, 0])):
        raise ValueError("Invalid native response mask or measurements")
    v = advances.masked_fill(~present, 0.).transpose(1, 2)
    if not torch.equal(v[:, 0, 1:3], v[:, 0, 3:]):
        raise ValueError("Two outcomes for the same prefix")
    visible = present.transpose(1, 2)
    pair = visible[:, :, 1::2] & visible[:, :, 2::2]
    pair[:, 0, 1] = False
    triple = pair & visible[:, :, :1]
    base = v[:, :, 0]
    odd = .5*(v[:, :, 1::2]-v[:, :, 2::2])
    even = .5*(v[:, :, 1::2]+v[:, :, 2::2])-base.unsqueeze(-1)
    return Labels(base, odd.masked_fill(~pair, 0.), even.masked_fill(~triple, 0.),
                  visible[:, :, 0], pair, triple)


def targets(start_z: torch.Tensor, goal_z: torch.Tensor, seen_z: torch.Tensor,
            start_h: torch.Tensor, goal_h: torch.Tensor, seen_h: torch.Tensor, present: torch.Tensor) -> Labels:
    """Two equally weighted visual measurements, never using simulator state or success labels."""
    n = len(present)
    if (present.shape != (n, 5, 4) or present.dtype != torch.bool or present.device != start_z.device
            or seen_z.ndim != 4 or seen_z.shape[:3] != (n, 5, 4) or seen_z.size(-1) == 0):
        raise ValueError("Invalid camera response dimensions")
    y = []
    for origin, goal, seen, floor in ((start_z, goal_z, seen_z, .01), (start_h, goal_h, seen_h, .001)):
        _check(origin, (n, seen_z.size(-1)), start_z)
        _check(goal, origin.shape, start_z)
        if seen.shape != seen_z.shape or seen.dtype != start_z.dtype or seen.device != start_z.device:
            raise ValueError("Wrong observed image shape")
        y.append(progress(origin[:, None, None], goal[:, None, None], seen, floor))
    return contrasts((y[0]+y[1])*.5, present)


def patterns(like: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
    """Return [N,R,5] with all four or the registered two directions per example."""
    q = like.new_tensor(SHAPES)
    if index is None:
        return q.expand(len(like), -1, -1)
    if (index.shape != (len(like),) or index.dtype != torch.long or index.device != like.device
            or (index < 1).any() or (index > 3).any()):
        raise ValueError("Expected the assigned zero-sum index")
    return torch.stack((q[0].expand(len(like), -1), q[index]), 1)


class Response(NamedTuple):
    base: torch.Tensor             # [N,T] nominal visual progress
    slope: torch.Tensor            # [N,T,R,D] response to a unit direction at amplitude .12
    even: torch.Tensor             # [N,T,R] symmetric term, averaged over spatial directions
    state: torch.Tensor            # [N,5,H] nominal compressed prefix

    def project(self, direction: torch.Tensor) -> torch.Tensor:
        """Predict the odd response for each mode on the same [N,D] axis."""
        if direction.shape != (len(self.slope), self.slope.size(3)):
            raise ValueError("One spatial axis per source is required")
        return (self.slope*direction[:, None, None]).sum(-1)


def initial(like: torch.Tensor) -> torch.Tensor:
    """A fixed position on the sphere of squared radius H."""
    h = torch.zeros_like(like[:, 0])
    h[:, ::2] = math.sqrt(2.)
    return h


def prefix(x: torch.Tensor) -> torch.Tensor:
    """Five causal prefix sums on dimension one, also in deterministic CUDA mode."""
    a, b, c, d, e = x.unbind(1)
    second = a+b
    third = second+c
    fourth = third+d
    return torch.stack((a, second, third, fourth, fourth+e), 1)


def rotate(code: torch.Tensor, plane: bool) -> torch.Tensor:
    """Return all prefix states [N,T,H]. Independent planes commute, staggered ones need not."""
    h = initial(code)
    path = []
    for value in code.unbind(1):
        a, b = value.chunk(2, dim=-1)
        if plane:
            # Two learned angle banks, same initial sphere, commuting layer pairs.
            a, b = (a+b)/math.sqrt(2.), torch.zeros_like(b)
        h = apply_cyclic_givens(h, a, b)
        path.append(h)
    return torch.stack(path, 1)


class DirectionalMemory(nn.Module):
    """Predict a local odd vector and even coefficient without re-running JEPA.

    The signed command summary is shared. Only the context branch changes
    between ring, plane, sum, last, FIFO and GRU. The 'total' arm removes
    the timing of the proposed change while retaining nominal ring context.
    """

    def __init__(self, action_dim: int, kind: str = "ring"):
        super().__init__()
        if action_dim not in (2, 5) or kind not in KINDS:
            raise ValueError("Unknown response model")
        self.kind, self.action_dim = kind, action_dim
        f = 4*action_dim+VISUAL
        self.register_buffer("center", torch.zeros(f))
        self.register_buffer("scale", torch.ones(f))
        self.code = nn.Linear(f, STATE)
        self.modulation = nn.Linear(STATE, STATE) if kind != "signed" else None
        self.odd = nn.Linear(STATE, action_dim, bias=False)
        self.even = nn.Linear(STATE, 2)
        self.base = nn.Linear(STATE, 1)
        # The same nominal projections are initialized before these optional layers.
        if kind == "gru":
            self.cell = nn.GRUCell(STATE, STATE)
        if kind == "fifo":
            self.mix = nn.Linear(5*STATE, STATE)

    @torch.no_grad()
    def normalize_from(self, x: torch.Tensor) -> None:
        """Use only training examples to set the fixed feature normalization."""
        if (not self.training or x.shape != (len(x), 5, len(self.center)) or not len(x)
                or not torch.isfinite(x).all() or x.dtype != self.center.dtype or x.device != self.center.device):
            raise ValueError("Malformed fit descriptors")
        self.center.copy_(x.mean((0, 1)))
        self.scale.copy_(x.std((0, 1), unbiased=False).clamp_min(.025))

    def memory(self, code: torch.Tensor, change: str) -> torch.Tensor:
        if change not in ("keep", "swap", "reset") or (change != "keep" and self.kind != "ring"):
            raise ValueError("Unexpected write intervention")
        if self.kind in ("ring", "plane", "commands", "total"):
            if change == "reset":
                return rotate(code.flatten(0, 1)[:, None], False).reshape_as(code)
            if change == "swap":
                # Exchange the order of writes 2 and 3, only after both are available.
                shuffled = rotate(code[:, [0, 2, 1, 3, 4]], False)
                return torch.cat((rotate(code[:, :2], False), shuffled[:, 2:]), 1)
            return rotate(code, self.kind == "plane")
        if self.kind in ("last", "signed"):
            return code
        if self.kind == "sum":
            return prefix(code)/math.sqrt(5.)
        if self.kind == "fifo":
            mask = torch.ones((5, 5), device=code.device, dtype=code.dtype).tril()
            return self.mix((code[:, None]*mask[None, :, :, None]).flatten(2)).tanh()
        h = code.new_zeros((len(code), STATE))
        states = []
        for v in code.unbind(1):
            h = self.cell(v, h)
            states.append(h)
        return torch.stack(states, 1)

    def forward(self, x: torch.Tensor, q: torch.Tensor, change: str = "keep") -> Response:
        """Read nominal [N,5,F] features and [N,R,5] patterns; no actual measurements."""
        if (x.shape != (len(x), 5, len(self.center)) or q.ndim != 3 or q.size(0) != len(x)
                or not len(x) or not q.size(1) or q.size(2) != 5 or q.dtype != x.dtype
                or q.device != x.device or x.dtype != self.center.dtype or x.device != self.center.device):
            raise ValueError("Features and patterns must have the same batch and units")
        y = ((x-self.center)/self.scale).clamp(-5., 5.)
        if self.kind == "commands":
            y = torch.cat((y[..., :-VISUAL], torch.zeros_like(y[..., -VISUAL:])), -1)
        code = self.code(y).tanh()
        states = self.memory(code, change)
        h = states[:, BLOCKS]
        # Source information for the signed readout is always in its real block order.
        pattern = q.transpose(1, 2)
        signed = prefix(pattern[..., None]*code[:, :, None])[:, BLOCKS]/math.sqrt(5.)
        total = prefix(pattern)[:, BLOCKS]
        if self.kind == "total":
            means = prefix(code)[:, BLOCKS]/code.new_tensor([1., 3., 4., 5.])[None, :, None]
            signed = total[..., None]*means[:, :, None]/math.sqrt(5.)
        cumulative = prefix(pattern.square())[:, BLOCKS]/5.
        if self.modulation is not None:
            signed = signed*(1.+self.modulation(h).tanh())[:, :, None]
        b = self.odd(signed)
        c = self.even(h)
        even = c[..., :1]*cumulative+c[..., 1:]*total.square()/25.
        return Response(self.base(h).squeeze(-1), b, even, states)


class Decision(NamedTuple):
    choice: torch.Tensor           # 0 Direct, then + and - for each ordered pattern
    score: torch.Tensor            # mean less empirical spread and margin
    gain: torch.Tensor             # predicted gain for the selected revision


def choose(odd: torch.Tensor, even: torch.Tensor, margin: float = 0.) -> Decision:
    """Rank [ensemble,N,R] prospective responses; ties prefer the original request."""
    if (odd.shape != even.shape or odd.ndim != 3 or min(odd.shape) <= 0 or margin < 0.
            or not math.isfinite(margin) or even.dtype != odd.dtype or even.device != odd.device
            or not odd.is_floating_point() or not torch.isfinite(odd).all() or not torch.isfinite(even).all()):
        raise ValueError("Wrong ensemble predictions or decision threshold")
    candidates = torch.stack((even+odd, even-odd), -1).flatten(2)
    mean = candidates.mean(0)
    # Empirical spread is a conservative heuristic, not a calibrated interval.
    score = mean-candidates.std(0, unbiased=False)-margin
    zero = torch.zeros_like(mean[:, :1])
    choice = torch.cat((zero, score), 1).argmax(1)
    gain = torch.cat((zero, mean), 1).gather(1, choice[:, None]).squeeze(1)
    return Decision(choice, score, gain)


def rank(odd: torch.Tensor, even: torch.Tensor, margin: float = MARGIN) -> Decision:
    """Use the same time weights for every [model,source,time,pattern] forecast."""
    if odd.ndim != 4 or odd.size(2) != len(TIMES) or odd.shape != even.shape:
        raise ValueError("Explicit ensemble and time dimensions are required")
    coeff = odd.new_tensor(TIME_WEIGHTS)[None, None, :, None]
    return choose((odd*coeff).sum(2), (even*coeff).sum(2), margin)


def revise(requests: torch.Tensor, q: torch.Tensor, axis: torch.Tensor, choice: torch.Tensor) -> torch.Tensor:
    """Apply exactly one .12 standardized intervention, with bitwise fallback to Direct."""
    n = len(requests)
    if (requests.ndim != 3 or requests.size(1) != 5 or requests.size(2) not in (10, 25) or not n
            or q.ndim != 3 or q.size(0) != n or q.size(2) != 5 or q.size(1) == 0
            or choice.shape != (n,) or choice.dtype != torch.long or choice.device != requests.device
            or q.device != requests.device or not torch.isfinite(q).all() or (q.abs() > 1.).any()
            or (choice < 0).any() or (choice > 2*q.size(1)).any() or not requests.is_floating_point()
            or not torch.isfinite(requests).all() or axis.shape != (n, requests.size(-1)//5)
            or axis.device != requests.device or not axis.is_floating_point()
            or not torch.allclose(axis.double().norm(dim=1), axis.new_ones(n).double(), rtol=0., atol=1.e-6)):
        raise ValueError("Invalid candidate direction, amplitude or plan")
    idx = ((choice-1).clamp_min(0)//2)
    mode = q.gather(1, idx[:, None, None].expand(-1, 1, 5)).squeeze(1)
    du = AMPLITUDE*axis.double().repeat(1, 5)[:, None]*mode.double()[..., None]
    sign = (choice % 2)*2-1
    proposed = (requests.double()+sign[:, None, None]*du).to(requests.dtype)
    return torch.where(choice[:, None, None] == 0, requests, proposed)
