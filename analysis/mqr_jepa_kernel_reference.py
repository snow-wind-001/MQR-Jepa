"""Independent verification of trajectory kernels and single-solve action gradients."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_adjoint_control import adjustment, independent_steps
from analysis.mqr_jepa_arrival_live import unpack_array
from analysis.mqr_jepa_intact_audit import check


def features(z: torch.Tensor, u: torch.Tensor, label: str, first: bool) -> torch.Tensor:
    """Build a [B,5,D] sequence. z includes the start but does not include the goal."""
    x = z.double()
    a = u.double().reshape(len(u), 5, 5, -1)
    pieces = []
    if label != "command":
        pieces.append((x[:,1:]-x[:,:-1]) / np.sqrt(5*x.size(-1)))
    if label != "vision":
        pieces.append(a.sum(2) / (5*np.sqrt(5*a.size(-1))))
    q = torch.cat(pieces, 2)
    if label in ("swap_both", "swap_first" if first else "swap_second"):
        q = q.index_select(1, torch.tensor([0,2,1,3,4], device=q.device))
    return q


def embedding(q: torch.Tensor, label: str) -> torch.Tensor:
    """Use unit directions and explicit sine/cosine instead of the rational rotation."""
    base = label.removesuffix("_grad")
    if base in ("last","sum","full"):
        x = {"last":q[:,-1], "sum":q.sum(1), "full":q.reshape(len(q),-1)}[base]
        return x/torch.sqrt(1.+x.square().sum(1,keepdim=True))
    h = torch.zeros_like(q[:,0])
    s = q.new_ones((len(q),1))
    for t in range(q.size(1)):
        v = q[:,t]
        length = torch.linalg.vector_norm(v,dim=1,keepdim=True)
        theta = torch.atan(length)
        axis = v/length.clamp_min(1.e-20)
        r = (h*axis).sum(1,keepdim=True)
        new = r*torch.cos(theta) + s*torch.sin(theta)
        # At zero use the analytic first variation, including the derivative of the scalar.
        small = length < 1.e-20
        h, s = (torch.where(small, h+s*v, h+(new-r)*axis),
                torch.where(small, s-(v*h).sum(1,keepdim=True), s*torch.cos(theta)-r*torch.sin(theta)))
    return h


def similarity(old: tuple, query: tuple, label: str) -> torch.Tensor:
    if label in ("adjoint","constant"):
        return query[0].new_full((len(query[0]),), .25 if label == "constant" else 0., dtype=torch.float64)
    a = embedding(features(*old,label,True),label)
    b = embedding(features(*query,label,False),label)
    return torch.einsum("bi,bi->b", a, b) / (1.+torch.sum(a*a,1)) * (-1. if label == "negative" else 1.)


def graph(model, start: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Differentiate one stacked [B,5,5*A] leaf through explicit causal predictor windows."""
    z = start[:,None].contiguous()
    window = model.predictor.pos_embedding.size(1)
    for j in range(5):
        k = max(0, j+1-window)
        embedding = model.action_encoder(action[:, k:j+1].contiguous())
        point = model.predict(z[:,k:], embedding)[:, -1:]
        z = torch.cat((z,point),1)
    return z


def reconstruct(model, first: dict, second: dict, device: str) -> tuple:
    def array(item):
        return torch.as_tensor(unpack_array(item),device=device)
    z0, z1 = array(first["seen"]), array(second["seen"])
    slots = second["slots"]
    old = torch.cat((z0[slots,:1],z0[slots,2:]),1), array(first["nominal"])[slots]
    u = array(second["nominal"]).requires_grad_()
    pred = graph(model,z1[:,0],u)
    check(torch.equal(pred[:,1:],z1[:,2:]), "Explicit window gave a different forecast")
    truth = z1[:,0].double() - old[0][:,-1].double()
    return old, (pred,u), z1[:,1], truth


def vector_product(old: tuple, query: tuple, goal: torch.Tensor, delta: torch.Tensor,
                   label: str) -> tuple:
    """Apply the terminal and kernel cotangents separately with clip and actor fixed."""
    pred,u = query
    beta = similarity(old,query,label)
    with torch.no_grad():
        end = pred[:,-1]-goal
        raw = delta*beta[:,None]
        limit = torch.linalg.vector_norm(end.double(),dim=1)/2.
        norm = torch.linalg.vector_norm(raw,dim=1)
        factor = torch.ones_like(norm)
        hit = norm > limit
        factor[hit] = limit[hit]/norm[hit]
        r = end + (raw*factor[:,None]).to(end)
        loss = r.square().sum(1)/2.
    outputs = [pred[:,-1]]
    vectors = [r]
    if label.endswith("_grad"):
        outputs.append(beta)
        vectors.append((r.double()*delta).sum(1)*factor)
    g, = torch.autograd.grad(outputs, u, grad_outputs=vectors, retain_graph=True)
    return tuple(t.detach().cpu().numpy() for t in (beta,factor,loss,g))


def close_step(values: tuple, submission: dict, nominal: np.ndarray) -> tuple:
    """Check all rows, including zero-energy, clipping and final action rounding."""
    beta,factor,loss,grad = values
    slope = unpack_array(submission["gradient"])
    obj = unpack_array(submission["loss"])
    check(np.allclose(beta, submission["beta"], atol=1.e-11, rtol=0.) and
          np.allclose(factor, submission["factor"], atol=1.e-10, rtol=0.)
          and np.allclose(loss,obj,rtol=1.e-6,atol=1.e-8) and np.max(np.abs(beta))<=.5+1.e-12,
          "Different ridge prediction or energy")
    diff = np.linalg.norm((grad.astype(float)-slope).reshape(len(grad),-1),axis=1)
    magnitude = np.linalg.norm(grad.astype(float).reshape(len(grad),-1),axis=1)
    check((diff<=1.e-7+1.e-4*magnitude).all(), "Different nominal gradient")
    masked, observed = grad.copy(), slope.copy()
    masked[:,:2] = 0.
    observed[:,:2] = 0.
    step, issued = unpack_array(submission["step"]), unpack_array(submission["actions"])
    diagnostics = independent_steps(masked, loss, "blocks", step)
    check(np.allclose(adjustment(observed,obj,"blocks"),step,atol=1.e-9,rtol=1.e-7)
          and not np.count_nonzero(step[:,:2]) and np.array_equal(nominal+step,issued)
          and nominal[:,:2].tobytes() == issued[:,:2].tobytes()
          and np.linalg.norm((issued-nominal).reshape(len(grad),25,-1),axis=2).max() <= .2+1.e-6,
          "Different step, bound or command")
    diagnostics.update(max_gradient_gap=float(diff.max()),
                       max_beta_gap=float(np.abs(beta-submission["beta"]).max()))
    return issued,diagnostics


@torch.enable_grad()
def verify(model, live: list, variants: dict, arms: tuple, device: str = "cuda") -> tuple:
    """Recover the first trajectory, every query, derivative and submitted command."""
    first = live[0]
    z0, u0 = (torch.as_tensor(unpack_array(first[k]),device=device) for k in ("seen","nominal"))
    with torch.no_grad():
        pred = graph(model,z0[:,0],u0)
    check(torch.equal(pred[:,1:],z0[:,2:]) and first["bytes"] == len(z0)*(
        4*z0.size(2)+8*(z0.size(2)+u0.size(2)//5)), "Wrong first memory or nominal forecast")
    if len(live) == 1:
        check(not variants, "No second solve expected")
        return {k:None for k in arms}, {}
    second = live[1]
    check(set(variants) == set(arms)-{"direct"} and second["bytes"] == 0
          and all(v == second[k] for k,v in variants["ring"].items()), "Incomplete branch submission")
    original = unpack_array(second["nominal"])
    plans, diagnostics = {"direct":original}, {}
    old,query,goal,delta = reconstruct(model,first,second,device)
    for k,v in variants.items():
        values = vector_product(old,query,goal,delta,k)
        plans[k],diagnostics[k] = close_step(values,v,original)
    # Permuting both paths by the same orthogonal time permutation preserves the full kernel.
    p = [0,2,1,3,4]
    a, b = (features(*data,"full",True) for data in (old,query))
    def joint(x,y):
        return (embedding(x,"full")*embedding(y,"full")).sum(1)
    check(torch.allclose(joint(a,b),joint(a[:,p],b[:,p]),atol=1.e-12,rtol=0.),
          "Full history permutation control changed")
    return plans,diagnostics
