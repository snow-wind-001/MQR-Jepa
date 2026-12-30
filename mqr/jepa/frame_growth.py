"""Online conditional residuals from an expanding set of orthogonal starting states.

Each column observes the action of a common ordered rotation on a different
unit vector. The columns share neural weights. Their online least-squares
statistics are independent. All updates are delayed until after selection.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import NamedTuple

import torch

from . import return_memory as value
from .zero_fusion import apply_cyclic_givens

KINDS = ("grow","one","two","three","reserve","sum","recent","swap")
STYLES = ("ordered","sum","recent","swap")
LIMIT = 3
RIDGE = 4.
WIDTH = value.WIDTH


def starts(like: torch.Tensor, depth: int) -> torch.Tensor:
    """Orthonormal rows [J,16], with the normalized initial state of ReturnMemory first."""
    if depth not in range(1,LIMIT+1):
        raise ValueError("Expected one to three orthogonal states")
    axes = like.new_zeros((depth,WIDTH))
    axes[0,::2] = 1.
    if depth>=2:
        axes[1,1::2] = 1.
    if depth>=3:
        axes[2,::4],axes[2,2::4] = 1.,-1.
    return axes/sqrt(WIDTH/2)


def columns(code: torch.Tensor, depth: int, style: str = "ordered") -> torch.Tensor:
    """Apply five [N,5,16] event codes to J unit vectors, output [N,J,16] displacements."""
    if (code.ndim!=3 or code.shape[1:]!=(5,WIDTH) or style not in STYLES
            or not code.is_floating_point() or not torch.isfinite(code).all()):
        raise ValueError("Expected five finite events and a known operator")
    origins = starts(code,depth)
    if style=="recent":
        return code.flip(1)[:,:depth]/sqrt(WIDTH)
    rows = origins[None].expand(len(code),-1,-1)
    if style=="sum":
        code = code.sum(1,keepdim=True)
    if style=="swap":
        code = code[:,[0,2,1,3,4]]
    h = rows.reshape(len(code)*depth,WIDTH)
    for event in code.unbind(1):
        u = event[:,None].expand(-1,depth,-1).reshape(len(h),WIDTH)
        h = apply_cyclic_givens(h,*(.65*u).chunk(2,-1))
    return h.reshape_as(rows)-rows


@torch.no_grad()
def features(model: value.ReturnMemory, events: value.Events, depth: int, style: str) -> torch.Tensor:
    """Use the trained nominal and action-interaction layers on [N,A,5,5D] proposals."""
    if model.kind!="ring":
        raise ValueError("Require the frozen primary writer")
    x = ((events.base-model.mean)/model.scale).clamp(-5.,5.)
    code = model.event(x)[:,None]+model.alternative(events.delta)*(1.+model.interaction(x)[:,None].tanh())
    n,a = code.shape[:2]
    return columns(code.tanh().reshape(n*a,5,WIDTH),depth,style).reshape(n,a,depth,WIDTH)


@dataclass
class Ridge:
    """One stage's regularized normal equations. No retention of individual observations."""
    gram: torch.Tensor
    rhs: torch.Tensor

    @classmethod
    def empty(cls,like: torch.Tensor,targets: int) -> Ridge:
        if targets<=0 or like.dtype!=torch.double:
            raise ValueError("Use double precision and a positive output dimension")
        return cls(RIDGE*torch.eye(WIDTH,device=like.device,dtype=like.dtype),
                   like.new_zeros((WIDTH,targets)))

    @property
    def nbytes(self) -> int:
        return (self.gram.numel()+self.rhs.numel())*self.rhs.element_size()

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return x@torch.linalg.solve(self.gram,self.rhs)

    @torch.no_grad()
    def append(self, x: torch.Tensor, y: torch.Tensor) -> None:
        if (x.shape!=(len(x),WIDTH) or y.shape!=(len(x),self.rhs.size(1))
                or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
            raise ValueError("Expected aligned finite observations")
        self.gram.add_(x.T@x)
        self.rhs.add_(x.T@y)


@dataclass
class Admission:
    """Only evidence measured before the present write can support a promotion."""
    depth: int
    allocated: int
    mode: str
    batches: int = 0
    total: int = 0
    trained: bool = False
    windows: int = 0
    rows: int = 0
    visual: float = 0.
    brier: float = 0.

    @classmethod
    def build(cls,mode: str) -> Admission:
        if mode not in KINDS:
            raise ValueError("Unknown capacity policy")
        d = {"one":1,"two":2,"grow":1,"reserve":1}.get(mode,LIMIT)
        return cls(d,LIMIT if mode=="reserve" else d,mode)

    @property
    def shadow(self) -> bool:
        return self.mode in ("grow","reserve") and self.depth<self.allocated and self.total>=8 and self.batches>=2

    def observe(self,n: int,vis_gain: float,val_gain: float) -> str:
        """Return a decision that only takes effect on the next call to plan."""
        if n<0 or not all(-float("inf")<v<float("inf") for v in (vis_gain,val_gain)):
            raise ValueError("Invalid confirmation evidence")
        candidate = self.shadow
        self.batches += 1
        self.total += n
        if self.mode not in ("grow","reserve") or self.depth==LIMIT:
            return "fixed"
        if not candidate:
            if self.total>=8 and self.batches>=2:
                self.allocated = max(self.allocated,self.depth+1)
                return "propose"
            return "collect"
        if not n:
            return "absent"
        if not self.trained:
            self.trained = True
            return "train"
        self.windows += 1
        self.rows += n
        self.visual += vis_gain
        self.brier += val_gain
        if self.windows<4 or self.rows<8:
            return "evaluate"
        promote = self.visual>0. and self.brier>0.
        self.windows = self.rows = 0
        self.visual = self.brier = 0.
        if promote:
            self.depth += 1
            self.allocated = max(self.allocated,min(LIMIT,self.depth+1))
            self.trained = False
            return "admit"
        return "retain"


class Forecast(NamedTuple):
    support: torch.Tensor           # [N,J,K]
    innovation: torch.Tensor        # [N,J,Z] cumulative pre-update estimates
    depth: int
    nbytes: int


class Plans(NamedTuple):
    query: torch.Tensor             # [L,5,J,K]
    correction: torch.Tensor        # [L,5,J] cumulative outcome predictions
    prospective: torch.Tensor       # [J,3,L,5] probability after image calibration only
    scores: torch.Tensor            # [J,3,L,5] after both online projections
    action: torch.Tensor            # [L] in local candidate order


def cumulative(a: torch.Tensor, dim: int) -> torch.Tensor:
    """Short explicit sums, with identical arithmetic for shared prefixes."""
    rows = []
    for x in a.unbind(dim):
        rows.append(rows[-1]+x if rows else x)
    return torch.stack(rows,dim)


class FrameBank:
    """Strict issue, observe and commit interface. Only chosen outcomes are accepted at commit."""

    def __init__(self, mode: str, prototype: torch.Tensor, width: int = 192):
        self.rule = Admission.build(mode)
        self.style = mode if mode in STYLES else "ordered"
        self.width = width
        self.prototype = prototype.new_empty(0)
        self.vision: list[Ridge] = []
        self.value: list[Ridge] = []
        self._grow()
        self._prefix = None
        self._decision = None
        self._rows = None

    def _grow(self) -> None:
        while len(self.vision)<self.rule.allocated:
            self.vision.append(Ridge.empty(self.prototype,self.width))
            self.value.append(Ridge.empty(self.prototype,1))

    @property
    def nbytes(self) -> int:
        return sum(r.nbytes for r in self.vision+self.value)

    @property
    def pending_bytes(self) -> int:
        """Tensor payload retained by this bank between calls, excluding persistent normal equations."""
        tensors = [self._rows]
        for item in (self._prefix,self._decision):
            if item is not None:
                tensors.extend(item)
        return sum(t.numel()*t.element_size() for t in tensors if isinstance(t,torch.Tensor))

    @torch.no_grad()
    def issue(self, x: torch.Tensor) -> Forecast:
        """Before seeing the achieved image or live mask, predict for all first plans."""
        if (self._prefix is not None or x.ndim!=3 or not len(x) or x.dtype!=self.prototype.dtype
                or x.device!=self.prototype.device
                or x.shape[1:]!=(self.rule.allocated,WIDTH) or not torch.isfinite(x).all()):
            raise ValueError("Invalid or already issued batch")
        early = torch.stack([r.predict(x[:,j]) for j,r in enumerate(self.vision)],1)
        self._prefix = Forecast(x.clone(),cumulative(early,1),self.rule.depth,self.nbytes)
        # The caller may mutate a returned tensor. Keep the learner's record of the
        # issued forecast and the selected command independent of that storage.
        return Forecast(x.clone(),self._prefix.innovation.clone(),self.rule.depth,self.nbytes)

    @torch.no_grad()
    def choose(self, live: torch.Tensor, query: torch.Tensor, prospective: torch.Tensor,
               fallback: bool = False) -> Plans:
        """Receive live proposed probabilities for each current capacity, without any outcomes."""
        j_count = self.rule.allocated
        if (self._prefix is None or self._decision is not None or live.dtype!=torch.bool
                or any(t.device!=self.prototype.device for t in (live,query,prospective))
                or any(t.dtype!=self.prototype.dtype for t in (query,prospective))
                or live.shape!=(len(self._prefix.support),) or query.shape!=(int(live.sum()),5,j_count,WIDTH)
                or prospective.shape!=(j_count,3,len(query),5)
                or not torch.isfinite(query).all() or not torch.isfinite(prospective).all()
                or torch.any((prospective<0.)|(prospective>1.))):
            raise ValueError("Unissued, duplicate or misaligned candidate set")
        residual = torch.stack([head.predict(query[:,:,j]).squeeze(-1) for j,head in enumerate(self.value)],2)
        correction = cumulative(residual,2)
        scores = (prospective+correction.permute(2,0,1)[:,None]).clamp(0.,1.)
        action = value.select(scores[self.rule.depth-1])[0]
        if fallback:
            action = torch.zeros_like(action)
        self._decision = Plans(query.clone(),correction,prospective.clone(),scores,action)
        self._rows = live.clone()
        return Plans(*(v.clone() for v in self._decision))

    @torch.no_grad()
    def commit(self, innovation: torch.Tensor, reward: torch.Tensor) -> dict:
        """Update using only the current image innovations and chosen-action results.

        A candidate's comparison uses its pre-update predictions on the active
        policy's observations. The fitting-only first informative batch is
        deliberately not used as admission evidence.
        """
        pre, post, live = self._prefix,self._decision,self._rows
        if (pre is None or post is None or innovation.shape!=(len(post.query),self.width)
                or not torch.isfinite(innovation).all() or reward.ndim!=1 or reward.shape!=post.action.shape
                or reward.dtype!=torch.bool or innovation.dtype!=self.prototype.dtype
                or innovation.device!=self.prototype.device or reward.device!=self.prototype.device):
            raise ValueError("Expected exactly one fact per issued live command sequence")
        n = len(reward)
        rows = torch.arange(n,device=reward.device)
        prior = pre.innovation[live]
        choices = post.action
        selected = post.scores.mean(1)[:,rows,choices]
        v_error = (prior-innovation[:,None]).square().mean(2).sum(0)
        y_error = (selected-reward.double()).square().sum(1)
        visual = score = 0.
        j = self.rule.depth
        if self.rule.shadow and n:
            visual = float(v_error[j-1]-v_error[j])
            score = float(y_error[j-1]-y_error[j])
        if n:
            for i,(vx,vy) in enumerate(zip(self.vision,self.value,strict=True)):
                target = innovation if not i else innovation-prior[:,i-1]
                vx.append(pre.support[live,i],target)
                residual = reward.double()-post.prospective[i].mean(0)[rows,choices]
                if i:
                    residual = residual-post.correction[rows,choices,i-1]
                vy.append(post.query[rows,choices,i],residual[:,None])
        event = self.rule.observe(n,visual,score)
        self._grow()
        self._prefix = self._decision = self._rows = None
        return dict(event=event,depth=j,next_depth=self.rule.depth,allocated=len(self.vision),
                    visual=v_error.tolist(),brier=y_error.tolist(),used=n,bytes_after=self.nbytes)
