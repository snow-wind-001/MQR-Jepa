"""Rebuild spatial observations from the independent Direct forward pass."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from analysis import mqr_jepa_region_union as manual
from analysis.mqr_jepa_intact_audit import check,digest
from analysis.mqr_jepa_observer_control import verify_direct


def decode(net, v: torch.Tensor) -> np.ndarray:
    """Apply the same learned weights, unpacking patches independently."""
    paired = []
    for block in v.split(24):
        q = (block.to(torch.float16).float()-net.center)/net.scale
        h = F.gelu(F.linear(q,net.first.weight,net.first.bias))
        logits = F.linear(h,net.last.weight,net.last.bias)
        masks = (logits>0).reshape(len(q),16,16,2,14,14).permute(0,3,1,4,2,5)
        paired.append(masks.reshape(len(q),2,224,224).cpu().numpy())
    return np.concatenate(paired)


def verify_moments(predicted: np.ndarray, saved: np.ndarray) -> float:
    check(predicted.shape==(len(saved),2,224,224) and saved.shape[1:]==(2,9), "Malformed masks")
    q = np.stack([np.stack([manual.moments(manual.mask(m,"union")) for m in both]) for both in predicted])
    worst = float(abs(q-saved).max())
    check(worst < 1.e-9 and np.array_equal(q[...,7:],saved[...,7:]), "Inconsistent components or angles")
    return worst


@torch.inference_mode()
def verify(model, processor, scale, x, goal, previous, call: dict, fields: dict,
           readers, stages: tuple) -> tuple[np.ndarray,float]:
    """Inputs exclude simulator state. Rebuild patches without the collection hook utility."""
    frozen,early = [],[]
    hook = model.encoder.register_forward_hook(lambda _,args,out: frozen.append((args[0],out.last_hidden_state)))
    before = model.encoder.embeddings.patch_embeddings.register_forward_hook(lambda _,args,v: early.append(v))
    try:
        plan = verify_direct(model,processor,scale,x,goal,previous,call,fields)
    finally:
        hook.remove()
        before.remove()
    check(len(frozen)==len(early)==2 and len(call["masks"])==2*len(stages),"Missing frozen image")
    worst = 0.
    for j,((pixels,outputs),tag) in enumerate(zip(frozen,("cls","goal_cls"),strict=True)):
        check(outputs.shape==(len(x),257,192) and np.array_equal(outputs[:,0].cpu().numpy(),fields[tag]),
              "Changed encoder layout")
        views = dict(late=outputs[:,1:],early=early[j])
        if "random" in stages:
            patches = pixels.unfold(2,14,14).unfold(3,14,14)
            pixels_flat = patches.permute(0,2,3,1,4,5).reshape(len(x),256,588)
            views["random"] = pixels_flat@readers.projection
        for stage in stages:
            name = tag+"_"+stage
            signature = call["masks"][name]
            a = views[stage]
            check(digest(a.half().cpu().numpy())==signature["tokens"],"Changed spatial inputs")
            predicted = decode(readers.networks[stage],a)
            check(digest(predicted)==signature["bits"],"Changed region assignments")
            worst = max(worst,verify_moments(predicted,fields[name]))
    return plan,worst
