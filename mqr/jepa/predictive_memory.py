"""Contact-independent memory of JEPA motion with a fixed-target training loss.

The only data required online are the current latent, command and uncorrected
one-step prediction. The action-only regression is confined to loss and audit.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from . import predictor_fusion as fusion
from .zero_fusion import apply_cyclic_givens

CELLS = ("ring","last","instant","plane","sum","gru","no_velocity","no_action")
MODES = (*CELLS,"linear","frozen")
INTERVENTIONS = fusion.INTERVENTIONS


class Feedback(nn.Module):
    """Common parameter shapes, with optional memory or current-only nonlinear gates."""

    def __init__(self, kind: str, dim: int, num_actions: int, width: int):
        super().__init__()
        if kind not in CELLS or width<4 or width%2 or min(dim,num_actions)<1:
            raise ValueError("Expected a supported recurrent cell and an even memory width")
        self.kind = kind
        self.input = nn.Linear(2*dim+num_actions,width)
        self.cell = nn.GRUCell(width,width)
        self.output = nn.Linear(2*width,dim,bias=False)
        nn.init.zeros_(self.output.weight)
        initial = torch.zeros(width)
        if kind not in ("sum","gru"):
            initial[::2] = 2.**.5
        self.register_buffer("initial",initial)

    def write(self, state: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        if self.kind=="gru":
            return self.cell(q,state)
        x = F.linear(q,self.cell.weight_ih,self.cell.bias_ih)
        context = q.square() if self.kind=="instant" else state-self.initial
        r = F.linear(context,self.cell.weight_hh,self.cell.bias_hh)
        gate,hold,value = x.chunk(3,-1)
        use,skip,history = r.chunk(3,-1)
        update = .5*torch.sigmoid(-hold-skip)*torch.tanh(value+torch.sigmoid(gate+use)*history)
        if self.kind=="sum":
            return state+update
        even,odd = update.chunk(2,-1)
        if self.kind=="plane":
            even,odd = even+odd,torch.zeros_like(odd)
        return apply_cyclic_givens(state,even,odd)

    def forward(self, inputs: torch.Tensor, memory: fusion.State, method: str) -> tuple:
        """In the swap control, revisit only writes two and three after both are available."""
        current = torch.tanh(self.input(inputs))
        if method not in INTERVENTIONS or memory.h.shape!=current.shape:
            raise ValueError("Wrong batch or memory intervention")
        initial = self.initial.expand_as(current)
        origin = initial if self.kind in ("last","instant") or method=="reset" else memory.h
        first = pending = None
        if method=="swap" and memory.count==2 and self.kind not in ("last","instant"):
            if memory.first is None or memory.pending is None:
                raise ValueError("Missing causal swap history")
            h = self.write(self.write(memory.first,current),memory.pending)
        else:
            h = self.write(origin,current)
            if method=="swap" and memory.count==1:
                first,pending = memory.h,current
        delta = torch.zeros_like(h) if method=="current" else h-initial
        result = self.output(torch.cat((current,delta),dim=-1))
        return result,fusion.State(h,first,pending,memory.count+1)


class MotionMemory(fusion.PredictorFusion):
    """Post-projector correction at each public autoregressive step, never at its input image."""

    def __init__(self, kind: str, *, width: int = 192, action_dim: int = 10, memory: int = 32, rank: int = 54):
        super().__init__("frozen",width=width,action_dim=action_dim)
        if kind not in MODES or rank<1:
            raise ValueError("Unsupported memory design")
        self.kind = kind
        self.recurrent = Feedback(kind,width,action_dim,memory) if kind in CELLS else None
        self.bottleneck = None
        if kind=="linear":
            self.bottleneck = nn.Sequential(nn.Linear(2*width+action_dim,rank,bias=False),
                                            nn.Linear(rank,width,bias=False))
            nn.init.zeros_(self.bottleneck[1].weight)

    def initial_state(self, batch: int) -> fusion.State | None:
        if self.recurrent is None:
            return None
        return fusion.State(self.recurrent.initial.expand(batch,-1))

    def correct(self, current: torch.Tensor, action: torch.Tensor, nominal: torch.Tensor,
                state: fusion.State | None, method: str="keep") -> tuple:
        """Map [B,D], [B,A], [B,D] and the old state to the next prediction and state."""
        if (current.shape!=nominal.shape or current.shape!=(len(current),self.width)
                or action.shape!=(len(current),self.action_dim) or method not in INTERVENTIONS):
            raise ValueError("Unpaired prediction, command or observation")
        if method=="off" or self.kind=="frozen":
            return nominal,state
        velocity = 2.*(nominal-current)
        if self.kind=="no_velocity":
            velocity = torch.zeros_like(velocity)
        if self.kind=="no_action":
            action = torch.zeros_like(action)
        context = torch.cat((current,velocity,4.*action),dim=-1)
        if self.bottleneck is not None:
            return nominal+self.bottleneck(context),state
        if state is None:
            raise ValueError("Missing recurrent state")
        delta,following = self.recurrent(context,state,method)
        return nominal+delta,following

    def advance(self, model: nn.Module, history: torch.Tensor, commands: torch.Tensor,
                state: fusion.State | None, method: str="keep") -> tuple:
        """Each call sees one outgoing command per entry in the actual input prefix."""
        if self.recurrent is not None and method!="off" and (state is None or state.count!=history.size(1)-1):
            raise ValueError("Stale or cross-plan recurrent state")
        nominal,_ = super().advance(model,history,commands,None,"off")
        return self.correct(history[:,-1],commands[:,-1],nominal,state,method)

    def adjacent(self, model: nn.Module, z: torch.Tensor, commands: torch.Tensor,
                 method: str="keep") -> torch.Tensor:
        """One-step teacher forcing for diagnostics only. The training path uses imagine()."""
        self._validate(model,z,commands,method)
        if z.ndim!=3 or z.shape[:2]!=commands.shape[:2] or z.shape[1]<2:
            raise ValueError("Expected teacher image/command pairs")
        state = self.initial_state(len(z))
        rows = []
        for t in range(1,z.size(1)):
            item,state = self.advance(model,z[:,:t],commands[:,:t],state,method)
            rows.append(item)
        return torch.stack(rows,1)


def prefixes(commands: torch.Tensor) -> torch.Tensor:
    """[B,T,A] -> [B,T,1+TA] with a constant and future coordinates exactly zero."""
    if commands.ndim!=3 or min(commands.shape)<1 or not commands.is_floating_point():
        raise ValueError("Expected non-empty batch, time and action axes")
    b,t,_ = commands.shape
    causal = torch.ones(t,t,dtype=torch.bool,device=commands.device).tril()
    values = torch.where(causal[None,:,:,None],commands[:,None],0.)
    return torch.cat((commands.new_ones((b,t,1)),values.flatten(2)),dim=-1)


@torch.no_grad()
def action_fit(z: torch.Tensor, commands: torch.Tensor) -> torch.Tensor:
    """Frozen support-only ridge on each action prefix, with one unit of identity precision."""
    design = prefixes(commands.double()).transpose(0,1)
    if z.ndim!=3 or z.shape[:2]!=(len(commands),commands.size(1)+1) or z.device!=commands.device:
        raise ValueError("Expect one start and the observed successors")
    target = z.double()
    y = (target[:,1:]-target[:,:1]).transpose(0,1)
    xt = design.transpose(1,2)
    eye = torch.eye(xt.size(1),device=z.device,dtype=torch.double)
    result = torch.linalg.solve(xt@design+eye,xt@y)
    if not result.isfinite().all():
        raise ArithmeticError("Invalid action baseline")
    return result


def motion(commands: torch.Tensor, fit: torch.Tensor) -> torch.Tensor:
    """Action-only movement reference. Always excluded from the control graph."""
    if fit.requires_grad or fit.ndim!=3 or fit.shape[:2]!=(commands.size(1),1+commands.size(1)*commands.size(2)):
        raise ValueError("Mismatched action calibration")
    return torch.einsum("bti,tij->btj",prefixes(commands),fit.to(commands))


def content(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
    """Cosine matching at fixed lag plus channel spread on [B,T,D] motion residuals."""
    if prediction.shape!=target.shape or prediction.ndim!=3 or len(prediction)<2:
        raise ValueError("Expected paired movement with independent source negatives")
    x,y = prediction.transpose(0,1),target.detach().transpose(0,1)
    a,b = (F.normalize(v,dim=-1,eps=1.e-6) for v in (x,y))
    logits = (a@b.transpose(1,2))/.1
    ids = torch.arange(len(prediction),device=prediction.device).repeat(x.size(0))
    ranking = F.cross_entropy(logits.flatten(0,1),ids)
    sx,sy = ((v.var(dim=1,unbiased=False)+1.e-8).sqrt() for v in (x,y))
    spread = ((sx-sy).square().mean(-1)/sy.square().mean(-1)).mean()
    return ranking,spread


def objective(model: nn.Module, z: torch.Tensor, commands: torch.Tensor, prediction: torch.Tensor,
              reference: torch.Tensor, *, auxiliary: bool) -> tuple[torch.Tensor,dict]:
    """The held-out teacher and final visual goal are used only for training losses."""
    z = z.detach()
    terms = fusion.rollout_losses(model,z,commands,prediction)
    loss = terms["roll"]+.5*terms["motion"]+terms["actor"]
    if auxiliary:
        anchor = z[:,:1]+reference.detach()
        terms["retrieval"],terms["spread"] = content(prediction-anchor,z[:,1:]-anchor)
        loss = loss+.01*(terms["retrieval"]+terms["spread"])
    return loss,terms
