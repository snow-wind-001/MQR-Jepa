"""Online residual memory with a reversible, prequential admission decision.

Each window contains only the last five observed JEPA transitions.  A qualified
addition can be removed without changing the base learner's training path.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import recording_memory as history
from .compact_recording import MAX_PENDING

PENALTY = 1.
MIN_ALIGNMENT = .03
MIN_GAIN = .001
HORIZON = 3
CHANNELS = {"f25": (192, 3, 2), "policy": (50, 4, 4)}
ABLATIONS = ("swap", "reset", "no_error", "sum", "fast")


def rms(x: torch.Tensor) -> torch.Tensor:
    return x.square().mean().sqrt().clamp_min(1.e-9)


@dataclass(frozen=True)
class Scales:
    """Four scalar RMS scales from past observations in the initial support only."""
    motion: torch.Tensor
    surprise: torch.Tensor
    speed: torch.Tensor
    displacement: torch.Tensor

    @classmethod
    def fit(cls, prefix: history.Prefix) -> Scales:
        z = prefix.frames
        return cls(rms(z.diff(dim=1)), rms(z[:, 1:]-prefix.forecasts),
                   rms(prefix.past), rms(z[:, -1]-z[:, 0]))

    def output(self, task: str) -> torch.Tensor:
        if task not in CHANNELS:
            raise ValueError("Unknown residual task")
        return self.speed if task=="policy" else self.displacement


@dataclass(frozen=True)
class Inputs:
    """Dimensionless direct templates, trigger proxy and five causal vector events."""
    direct: torch.Tensor
    proxy: torch.Tensor
    events: torch.Tensor


def prepare(task: str, prefix: history.Prefix, base: torch.Tensor, center: torch.Tensor,
            scales: Scales, rollout: torch.Tensor | None = None) -> Inputs:
    """Form [N,D,P], [N,D] and [N,5,A,3]. Policy inputs exclude any future command."""
    n = len(prefix.frames)
    if task not in CHANNELS or base.shape!=(n, CHANNELS[task][0]) or center.shape!=base.shape[1:]:
        raise ValueError("Unaligned base predictions")
    history._finite(base, center, prefix.frames, *vars(scales).values())
    if any(t.ndim or t<=0 for t in vars(scales).values()):
        raise ValueError("Invalid support scales")
    delta = prefix.frames.diff(dim=1)
    residual = prefix.frames[:, 1:]-prefix.forecasts
    commands = prefix.past.reshape(n, 5, 5, 2)/scales.speed
    if task=="f25":
        if rollout is None or rollout.shape!=base.shape or delta.shape[2]!=base.shape[1]:
            raise ValueError("Expected the legal future-command rollout")
        history._finite(base, rollout)
        now = prefix.frames[:, -1]
        x = torch.stack((base-center, now-base, rollout-now), -1)/scales.displacement
        speed = commands.square().mean((2, 3)).sqrt()-1.
        v = torch.stack((delta/scales.motion, residual/scales.surprise,
                         speed[..., None].expand_as(delta)), -1)
        proxy = (now-prefix.frames[:, 0])/scales.displacement
    else:
        if rollout is not None:
            raise ValueError("Imitation cannot see future-command predictions")
        plan = base.reshape(n, 25, 2)/scales.speed
        t = torch.arange(25, device=base.device, dtype=base.dtype)[None, :, None]
        recent = commands.mean(2)
        x = torch.stack((plan, plan*(t/12.-1.), commands[:, -1, -1:]*torch.exp(-t/5.),
                         recent[:, -1:]*torch.exp(-t/5.)), -1).reshape(n, 50, 4)
        align = (delta*residual).sum(-1)/(delta.norm(dim=-1)*residual.norm(dim=-1)).clamp_min(1.e-12)
        v = torch.stack((recent, commands[:, :, -1], align[..., None].expand_as(recent)), -1)
        proxy = (recent.mean(1,keepdim=True)*torch.exp(-t/5.)).reshape(n, 50)
    history._finite(x, proxy, v)
    return Inputs(x, proxy, .35*torch.tanh(v))


def read_memory(events: torch.Tensor, task: str, mode: str = "ring") -> torch.Tensor:
    """Read the two sign-equivariant coordinates after five SO(4) left rotations."""
    if (task not in CHANNELS or mode not in ("ring", "ema", *ABLATIONS)
            or events.shape[1:]!=(5, 192 if task=="f25" else 2, 3)):
        raise ValueError("Unexpected five-event memory")
    history._finite(events)
    v = events
    if mode=="swap":
        v = v[:, [0, 2, 1, 3, 4]]
    if mode=="no_error":
        v = v*v.new_tensor((1., 0., 1.) if task=="f25" else (1., 1., 0.))
    if mode=="reset":
        v = v[:, -1:]
    if mode in ("ema", "fast"):
        v = v*v.new_tensor([1./16., 1./8., 1./4., 1./2., 1.])[None, :, None, None]
    q = v.new_zeros((len(v), v.size(2), 4))
    q[..., 0] = 1.
    for a in (v.sum(1, keepdim=True) if mode in ("ema", "sum") else v).unbind(1):
        q = history.rotation(q, a)
    if (q.norm(dim=-1)-1.).abs().max()>1.e-10:
        raise FloatingPointError("Quaternion drift")
    h = q[..., 1:3]
    if task=="f25":
        return h.contiguous()
    t = torch.arange(25, dtype=v.dtype, device=v.device).reshape(1, 25, 1, 1)
    return torch.cat((h[:, None].expand(-1, 25, -1, -1), h[:, None]*torch.exp(-t/5.)), -1).reshape(-1, 50, 4)


def justified(history_rows: list[tuple[float, ...]]) -> bool:
    """For each comparator seek at least two wins and a positive rolling relative gain."""
    rows = history_rows[-HORIZON:]
    return len(rows)>=2 and all(sum(x>0 for x in gains)>=2 and sum(gains)>MIN_GAIN*len(rows)
                                for gains in zip(*rows, strict=True))


def trigger(alignment: list[float]) -> bool:
    """Two consecutive groups with the same signed residual direction."""
    if len(alignment)<2:
        return False
    a,b = alignment[-2:]
    return a*b>0 and min(abs(a), abs(b))>MIN_ALIGNMENT


class Moments:
    """Compressed least squares with one coefficient shared by all output coordinates."""

    def __init__(self, size: int, like: torch.Tensor):
        self.gram = torch.eye(size, dtype=like.dtype, device=like.device)*PENALTY
        self.cross = like.new_zeros(size)

    def solve(self) -> torch.Tensor:
        return torch.linalg.solve(self.gram, self.cross)

    def enlarge(self, width: int) -> Moments:
        """Embed the old normal equations, with all new coefficients initially zero."""
        n = len(self.cross)
        result = Moments(n+width, self.cross)
        result.gram[:n, :n] = self.gram
        result.cross[:n] = self.cross
        return result

    def updated(self, x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> Moments:
        w = x*weights[:, None, None]
        a,b = (t.flatten(0, 1) for t in (x,w))
        gram = self.gram+a.T@b
        cross = self.cross+b.T@y.flatten()
        history._finite(gram, cross)
        result = Moments(len(cross), cross)
        result.gram,result.cross = gram,cross
        return result

def residual_bytes(task: str, allocated: bool = True) -> tuple[int, int]:
    """Resident payload and the upper bound with 128 rows awaiting their outcomes."""
    d,p,m = CHANNELS[task]
    # Four support scales, one private copy, direct normal equations, two scalar trigger slots,
    # round, birth, update count, and last three comparisons against three controls.
    slots = 5+p*(p+1)+2+3+3*HORIZON
    if allocated:
        slots += 2*(p+m)*(p+m+1)
    # Store base, direct inputs, proxy, ring/EMA features, one int64 ID per row.
    pending = d*(2+p+(2*m if allocated else 0))+1
    return 8*slots, 8*(slots+MAX_PENDING*pending)


class ReversibleRing:
    """A single optional online residual head with a read-only base and a matched EMA critic.

    submit() reads no labels. reveal() accepts a complete chronological group.
    The optional fixed and control runs each use an independent instance.
    """

    def __init__(self, task: str, scale: torch.Tensor, *, preallocate: bool = False,
                 mode: str = "ring"):
        history._finite(scale)
        if (task not in CHANNELS or scale.ndim or scale<=0 or
                mode not in ("ring", "sum", "no_error", "fast", "reset", "swap")):
            raise ValueError("Invalid residual design")
        self.task, self.scale, self.mode = task, scale.detach().clone(), mode
        self.round = 0
        self.born = None
        self.trained = 0
        self.pending = None
        self.simple = Moments(CHANNELS[task][1], self.scale)
        self.extra: dict[str, Moments] = {}
        self.alignments: list[float] = []
        self.gains: list[tuple[float, ...]] = []
        if preallocate:
            self._allocate()

    @property
    def enabled(self) -> bool:
        return self.born is not None and justified(self.gains)

    def _allocate(self) -> None:
        if self.extra:
            raise RuntimeError("Repeated expansion")
        self.born = self.round
        self.extra = {k:self.simple.enlarge(CHANNELS[self.task][2]) for k in ("ring", "ema")}

    def _predictions(self, base: torch.Tensor, x: torch.Tensor, memory: dict) -> dict:
        fitted = base+self.scale*(x@self.simple.solve())
        values = dict(base=base, calibrated=fitted, ring=fitted, ema=fitted, zero=fitted)
        for k,learner in self.extra.items():
            if not self.trained:
                continue
            c = learner.solve()
            values[k] = base+self.scale*(torch.cat((x,memory[k]), -1)@c)
            if k=="ring":
                values["zero"] = base+self.scale*(x@c[:x.size(-1)])
        return values

    @torch.no_grad()
    def submit(self, step: int, base: torch.Tensor, inputs: Inputs, episodes: torch.Tensor,
               *, diagnose: bool = False) -> dict[str, torch.Tensor]:
        """Commit one [N,D] decision. Only yesterday's evidence can authorize a write."""
        d,p,_ = CHANNELS[self.task]
        x,proxy = inputs.direct,inputs.proxy
        if (self.pending is not None or step!=self.round or not 1<=len(base)<=MAX_PENDING
                or base.shape!=(len(base), d) or x.shape!=(len(base), d, p)
                or proxy.shape!=base.shape or episodes.shape!=(len(base),)
                or episodes.device!=base.device or episodes.dtype!=torch.long
                or torch.any(episodes[1:]<episodes[:-1])
                or inputs.events.shape!=(len(base), 5, 192 if self.task=="f25" else 2, 3)):
            raise ValueError("Stale prediction or misaligned rows")
        history._finite(base, x, proxy, inputs.events, self.scale)
        memory = {}
        if self.extra:
            memory = {k:read_memory(inputs.events, self.task, mode)
                      for k,mode in (("ring", self.mode), ("ema", "ema"))}
        raw = self._predictions(base,x,memory)
        active = self.enabled
        data = dict(raw)
        data["online"] = raw["ring"] if active else base
        data["mask"] = raw["zero"] if active else base
        data["remove"] = raw["calibrated"] if active else base
        if diagnose:
            for mode in ABLATIONS:
                value = raw["ring"]
                if self.trained:
                    code = read_memory(inputs.events,self.task,mode)
                    value = base+self.scale*(torch.cat((x,code),-1)@self.extra["ring"].solve())
                data["live_"+mode] = value if active else base
                data["trial_"+mode] = value
        history._finite(*data.values())
        # Never alias caller-owned buffers, including the counterfactual outputs.
        self.pending = (base.clone(),x.clone(),proxy.clone(),episodes.clone(),
                        {k:t.clone() for k,t in memory.items()})
        return {k:t.clone() for k,t in data.items()}

    @property
    def pending_bytes(self) -> int:
        if self.pending is None:
            return 0
        a,b,c,d,m = self.pending
        return sum(t.numel()*t.element_size() for t in (a,b,c,d,*m.values()))

    @torch.no_grad()
    def reveal(self, step: int, target: torch.Tensor, *, shuffle_memory: bool = False) -> dict:
        """Form the actually issued residual before updating any of the normal equations."""
        if self.pending is None or step!=self.round or target.shape!=self.pending[0].shape:
            raise ValueError("Missing matching submission")
        base,x,proxy,ids,memory = self.pending
        history._finite(base,target)
        _,inv,counts = torch.unique_consecutive(ids, return_inverse=True, return_counts=True)
        weights = 1./(counts[inv].to(target.dtype)*target.size(1))
        old = self._predictions(base,x,memory)
        rel = (target-base)/self.scale
        error = (target-old["calibrated"])/self.scale
        weighted = weights[:, None]*proxy
        power = ((weighted*proxy).sum()*(weights[:,None]*error.square()).sum()).sqrt()
        similarity = float((weighted*error).sum()/power.clamp_min(1.e-18))
        evaluation = None
        if self.trained:
            # Mean within an episode, then equal weight for each episode.
            losses = {k:float((weights[:,None]*((target-old[k])/self.scale).square()).sum())
                      for k in ("ring","base","calibrated","ema")}
            evaluation = tuple((losses[k]-losses["ring"])/max(losses[k],1.e-18)
                               for k in ("base","calibrated","ema"))
        history._finite(rel,error,power)
        # Compute new equations out of place. An overflow must leave all heads unchanged.
        updates = {}
        if shuffle_memory and self.extra:
            order = history.permute_targets(ids)
            memory = {k:v.index_select(0,order) for k,v in memory.items()}
        for k,learner in {"simple":self.simple,**self.extra}.items():
            features = x if k=="simple" else torch.cat((x,memory[k]),-1)
            updates[k] = learner.updated(features,rel,weights)
        self.simple = updates.pop("simple")
        self.extra = updates
        self.trained += int(bool(self.extra))
        if evaluation is not None:
            self.gains = [*self.gains,evaluation][-HORIZON:]
        self.alignments = [*self.alignments,similarity][-2:]
        self.pending = None
        self.round += 1
        if not self.extra and trigger(self.alignments):
            self._allocate()
        return dict(alignment=similarity, gains=None if evaluation is None else list(evaluation),
                    born=self.born, enabled_next=self.enabled, trained=self.trained)
