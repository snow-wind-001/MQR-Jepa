"""Two 25-step PushT decisions with different uses of the frozen predictor.

A first action derivative needs a differentiable model pass. Replanning uses the
new camera measurement and the actual previous motor command. No simulator
variables, success flags, or measurements of another trajectory are inputs.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from . import adjoint_control as adjoint
from .patch_motion import Motion
from .predictor_fusion import PredictorFusion


@dataclass(frozen=True)
class StagedController:
    """Frozen first-decision predictor and physical-unit second-decision response."""

    predictor: PredictorFusion
    response: Motion
    rule: adjoint.Rule = adjoint.Rule()

    @torch.inference_mode(False)
    @torch.no_grad()
    def first(self, model: nn.Module, start: torch.Tensor, goal: torch.Tensor,
              previous: torch.Tensor) -> adjoint.Plan:
        """Plan from [B,D] JEPA codes and [B,10] standardized executed history."""
        if previous.shape != (len(start),10) or not torch.isfinite(previous).all():
            raise ValueError("Expected the last five two-axis commands")
        inputs = [x.clone() if torch.is_inference(x) else x for x in (start,goal,previous)]
        return adjoint.solve(model,self.predictor,*inputs,self.rule)

    @torch.no_grad()
    def second(self, nominal: torch.Tensor, previous: torch.Tensor, current: torch.Tensor,
               goal: torch.Tensor, limit: float, enabled: bool = True) -> torch.Tensor:
        """Revise a physical [B,25,2] plan using current and goal [B,2,9] camera moments.

        Measurements for the pusher are in the first of the two rows. The other
        row describes the object and is deliberately ignored in this update.
        """
        n = len(nominal)
        if (not n or nominal.shape!=(n,25,2) or previous.shape!=(n,5,2)
                or previous.dtype!=nominal.dtype or previous.device!=nominal.device
                or not nominal.is_floating_point() or not torch.isfinite(nominal).all()
                or not torch.isfinite(previous).all()):
            raise ValueError("Expected physical commands and their actual five-step prefix")
        if not enabled:
            return nominal.clone()
        if (current.shape!=goal.shape or current.shape!=(n,2,9) or current.dtype!=goal.dtype
                or current.device!=goal.device or current.device!=nominal.device
                or not current.is_floating_point()):
            raise ValueError("Expected two aligned camera measurements")
        x,y = current[:,0],goal[:,0]
        valid = (x[:,7]>0) & (y[:,7]>0) & torch.isfinite(x[:,:2]).all(1) & torch.isfinite(y[:,:2]).all(1)
        diff = torch.where(valid[:,None],y[:,:2].double()-x[:,:2].double(),0.)
        action,_,_ = self.response.revise(previous[:,-1].double(),nominal.double(),diff,valid,limit)
        return action.to(nominal)
