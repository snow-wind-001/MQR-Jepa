"""Option-conditioned neural execution with a one-step JEPA error channel.

The upstream memory chooses a sign. Only this sign and the 23 visible body
features reach the actor. Neither the simulator goal nor a trajectory index
is an argument to the policy. This model is for the local P0 state task.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Polar y and axial x/z change sign under reflection (x,y,z) -> (x,-y,z).
MIRRORED = (1,3,5,8,11,13,15,16,18,20,22)
MODES = ("jepa","no_error","no_prediction","bc")


def mirror(body: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """Map [B,23] to the selected local frame, preserving all physical channels."""
    if body.ndim!=2 or body.size(1)!=23 or side.shape!=(len(body),):
        raise ValueError("Expected [B,23] states and one sign per row")
    out = body.clone()
    out[:,MIRRORED] *= side[:,None]
    return out


def motor(actions: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    """Reflect the y-axis of [B,2] polar vectors. This is its own inverse."""
    return torch.stack((actions[:,0],actions[:,1]*side),1)


def limit(actions: torch.Tensor) -> torch.Tensor:
    return actions/actions.norm(dim=1,keepdim=True).clamp_min(1.)


def assert_neutral(body: np.ndarray, visible: np.ndarray | None = None) -> None:
    """Reject hidden-goal leakage via full-state relative-position channels."""
    if (body.ndim!=2 or body.shape[1]!=23 or not np.isfinite(body).all()
            or not np.allclose(body[:,5]+body[:,22],0.,rtol=0.,atol=1e-6)):
        raise ValueError("Expected finite, neutral visible body features")
    if visible is not None and (visible.shape!=(len(body),2) or
            not np.allclose(body[:,4:6]+body[:,21:23],visible,rtol=0.,atol=2e-6)):
        raise ValueError("Simulator did not retain the neutral goal")


def demonstrations(obs: np.ndarray, nxt: np.ndarray, actions: np.ndarray, offsets: np.ndarray) -> dict:
    """Use only observable demonstration states to infer each source option."""
    if (obs.shape != nxt.shape or obs.ndim != 2 or obs.shape[1]!=23 or actions.shape!=(len(obs),2)
            or offsets.ndim!=1 or len(offsets)<2 or offsets[0]!=0 or offsets[-1]!=len(obs)
            or np.min(np.diff(offsets))<1 or not np.isfinite(actions).all()):
        raise ValueError("Incomplete sequential demonstrations")
    assert_neutral(obs)
    assert_neutral(nxt)
    seq = np.sign(nxt[offsets[1:]-1,5])
    if np.any(seq==0.) or len(np.unique(seq))!=2:
        raise ValueError("Ambiguous or unbalanced source options")
    side = torch.as_tensor(np.repeat(seq,np.diff(offsets)),dtype=torch.float32)
    current,future = [mirror(torch.as_tensor(v,dtype=torch.float32),side) for v in (obs,nxt)]
    act = motor(torch.as_tensor(actions,dtype=torch.float32),side)
    has_prev = torch.ones(len(side),dtype=torch.bool)
    has_prev[offsets[:-1]] = False
    if not torch.equal(current[has_prev],future.roll(1,0)[has_prev]):
        raise ValueError("History crossed an episode boundary")
    return dict(current=current,future=future,actions=act,history=has_prev)


def network(n: int,k: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,k))


@dataclass(frozen=True)
class Output:
    action: torch.Tensor
    proposal: torch.Tensor
    forecast: torch.Tensor
    error: torch.Tensor


class NeuralPush(nn.Module):
    """Action prediction with a frozen one-step innovation and measured response."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        if mean.shape!=(23,) or scale.shape!=(23,) or not torch.all(scale>0.):
            raise ValueError("Invalid source normalization")
        self.register_buffer("mean",mean.clone())
        self.register_buffer("scale",scale.clone())
        self.encoder = network(23,32)
        self.recover = network(32,23)
        self.propose = network(32,2)
        self.forward_model = network(34,32)
        self.correct = network(96,2)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(((x-self.mean)/self.scale).clamp(-6.,6.))

    def increment(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.forward_model(torch.cat([z,action],1))

    def policy(self, z: torch.Tensor, previous: torch.Tensor | None, mode: str) -> Output:
        if mode not in MODES:
            raise ValueError("Unspecified controller")
        a = limit(self.propose(z))
        d = self.increment(z,a)
        e = torch.zeros_like(z) if previous is None else z-previous
        if mode!="bc":
            d,e = d.detach(),e.detach()
        if mode in ("no_error","no_prediction"):
            e = torch.zeros_like(e)
        if mode=="no_prediction":
            d = torch.zeros_like(d)
        delta = self.correct(torch.cat([z,d,e],1))
        u = limit(a+delta)
        return Output(u,a,z+self.increment(z,u),e)

    def step(self, body: torch.Tensor, side: torch.Tensor, previous: torch.Tensor | None,
             mode: str) -> tuple[torch.Tensor,torch.Tensor]:
        if not torch.all((side==1.)|(side==-1.)):
            raise ValueError("Requires an already committed direction")
        z = self.encode(mirror(body,side))
        out = self.policy(z,previous,mode)
        return motor(out.action,side),out.forecast

    def fingerprint(self) -> str:
        h = sha256()
        for k,v in self.state_dict().items():
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()


def source_loss(model: NeuralPush, data: dict, ids: torch.Tensor, mode: str) -> tuple[torch.Tensor,dict]:
    """Teacher-forced dynamics on known source actions. Mask episode starts."""
    if mode not in ("jepa","bc"):
        raise ValueError("Deployment ablations must use an existing JEPA controller")
    prev = (ids-1).clamp_min(0)
    obs = data["current"][ids]
    act = data["actions"][ids]
    z = model.encode(obs)
    last = model.encode(data["current"][prev])
    forecast = last + model.increment(last,data["actions"][prev])
    history = torch.where(data["history"][ids,None],forecast,z)
    out = model.policy(z,history,mode)
    imitation = F.mse_loss(out.action,act)+.5*F.mse_loss(out.proposal,act)
    nxt = model.encode(data["future"][ids]).detach()
    prediction = F.mse_loss(z+model.increment(z,act),nxt)
    retention = F.mse_loss(model.recover(z),((obs-model.mean)/model.scale).clamp(-6.,6.))
    loss = imitation + .1*retention
    if mode=="jepa":
        loss = loss + .25*prediction
    return loss,{"imitation":imitation.detach(),"prediction":prediction.detach(),"content":retention.detach()}


def train(data: dict, seed: int, mode: str, *, device: str, steps: int = 600) -> tuple[NeuralPush,dict]:
    """Fit one source policy. Identical initial weights and row indices for BC and JEPA."""
    if mode not in ("bc","jepa") or steps<1:
        raise ValueError("Invalid source fit")
    data = {k:v.to(device) for k,v in data.items()}
    x = data["current"]
    torch.manual_seed(seed)
    model = NeuralPush(x.mean(0),x.std(0,unbiased=False).clamp_min(.05)).to(device)
    rng = torch.Generator(device=device).manual_seed(seed+631)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    initial = model.fingerprint()
    for _ in range(steps):
        ids = torch.randint(len(x),(128,),device=device,generator=rng)
        loss,values = source_loss(model,data,ids,mode)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
    model.requires_grad_(False).eval()
    with torch.no_grad():
        z = model.encode(x)
        sv = torch.linalg.svdvals((z-z.mean(0)).double()).square()
        prob = sv/sv.sum().clamp_min(1e-12)
        _,metrics = source_loss(model,data,torch.arange(len(x),device=device),mode)
        result = dict(steps=steps,transitions=len(x),episodes=int((~data["history"]).sum()),
                      parameters=sum(t.numel() for t in model.parameters()),
                      initial=initial,trained=model.fingerprint(),mode=mode,
                      effective_rank=float(torch.exp(-torch.special.xlogy(prob,prob).sum())),
                      latent_variance=float(sv.sum()/len(x)),
                      **{k:float(v) for k,v in metrics.items()})
    return model.cpu(),result
