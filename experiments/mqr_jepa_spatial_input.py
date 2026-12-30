"""Read spatial masks from exactly the same two image encodings as a Direct solve."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch

from analysis.mqr_jepa_intact_audit import check, digest
from experiments import mqr_jepa_observer_control as observer
from experiments import mqr_jepa_patch_decoder as trained
from mqr.jepa import region_masks, region_patches as rp

fit = observer.fit


@dataclass(frozen=True)
class Heads:
    networks: dict[str,rp.RegionDecoder]
    projection: torch.Tensor


def heads(weight: int, record: dict) -> Heads:
    return Heads({k:trained.restore(weight,k,"union",record) for k in rp.STAGES},
                 rp.projection(weight,fit.DEVICE))


@contextmanager
def capture(encoder: torch.nn.Module) -> Iterator[tuple]:
    """Passive hooks for ordered start and goal views, keeping all outputs intact."""
    images = []
    def before(_,args):
        images.append(args[0].detach().clone())
    handle = encoder.register_forward_pre_hook(before)
    try:
        with rp.capture(encoder) as outputs:
            yield images,outputs
    finally:
        handle.remove()


def extract(image: np.ndarray) -> np.ndarray:
    """Measure grouped mask area, camera position and direction without RGB targets."""
    check(image.shape==(2,224,224) and image.dtype==bool, "Not a paired spatial prediction")
    return np.stack([region_masks.moment(region_masks.components(m,"union")) for m in image])


@torch.inference_mode()
def decode(net: rp.RegionDecoder, tokens: torch.Tensor) -> tuple[np.ndarray,str]:
    check(tokens.ndim==3 and tokens.shape[1:]==(256,192) and len(tokens)>0,"Wrong spatial input")
    predictions = torch.cat([net.masks(x).cpu() for x in tokens.split(24)]).numpy()
    q = np.stack([extract(v) for v in predictions])
    check(np.isfinite(q).all(),"Invalid spatial measurement")
    return q, digest(predictions)


def split(inputs: tuple, branch: int, cls: np.ndarray, projection: torch.Tensor,
          stages: tuple) -> dict:
    """Use the exact transformed image at the frozen encoder's input for the random control."""
    images,outputs = inputs
    check(len(images)==len(outputs["early"])==len(outputs["late"])==2 and branch in (0,1)
          and stages and len(set(stages))==len(stages) and set(stages)<=set(rp.STAGES),
          "Missing or repeated frozen views")
    early,late,c = rp.strip(outputs,branch,len(cls))
    check(np.array_equal(c.cpu().numpy(),cls) and tuple(images[branch].shape)==(len(cls),3,224,224),
          "Different image row or content")
    data = dict(early=early,late=late)
    if "random" in stages:
        data["random"] = rp.patchify(images[branch])@projection
    return {k:data[k] for k in stages}


@torch.inference_mode()
def observe(model, processor, scale, x: np.ndarray, goal: np.ndarray, previous: np.ndarray,
            readers: Heads, stages: tuple) -> tuple[dict,dict]:
    """Only current and goal RGB, last five issued commands and frozen parameters are visible."""
    with capture(model.encoder) as taps:
        fields,call = observer.direct(model,processor,scale,x,goal,previous)
    call["masks"] = {}
    for j,tag in enumerate(("cls","goal_cls")):
        tokens = split(taps,j,fields[tag],readers.projection,stages)
        for k,v in tokens.items():
            name = tag+"_"+k
            q,signature = decode(readers.networks[k],v)
            fields[name] = q
            call["masks"][name] = dict(bits=signature,tokens=digest(v.half().cpu().numpy()))
    return fields,call
