"""A single real innovation sets a bounded, directional intent gain.

The first horizon is unmodified. The response only affects the actor's input
on the second solve. It does not overwrite states imagined by the predictor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import torch

from .intact_ring import DirectRingMixin, RingConfig, PathMemory, PlanTrace

MODES = ("replan_ring", "replan_swap", "replan_sum", "replan_endpoint",
         "replan_scalar", "replan_observed", "replan_reverse", "replan_fixed")


def source_hashes() -> dict[str,str]:
    root = Path(__file__).resolve().parents[2]
    return {p:sha256((root/p).read_bytes()).hexdigest()
            for p in ("mqr/jepa/intact_replan.py", "experiments/mqr_jepa_intact_replan.py")}


@dataclass(frozen=True)
class ReplanConfig:
    """Gain multiplies the fixed normalized positive agreement in [0,1]."""
    mode: str
    gain: float = .5
    sources: dict = field(default_factory=source_hashes)

    def __post_init__(self) -> None:
        if self.mode not in MODES or not 0 <= self.gain <= 1:
            raise ValueError("Unsupported replan mode or gain")

    @property
    def write_mode(self) -> str:
        return {"replan_swap":"path_swap","replan_sum":"path_sum"}.get(self.mode, "path_ring")


@dataclass
class IntentGain:
    """One coefficient and one unit direction for each surviving slot."""
    axis: torch.Tensor
    agreement: torch.Tensor
    scalar: bool

    @classmethod
    def from_feedback(cls, cfg: ReplanConfig, trace: PlanTrace, memory: PathMemory,
                      current: torch.Tensor, goal: torch.Tensor) -> IntentGain:
        """Use [B,D] observed features at t=25 and sealed first-plan memory."""
        e = trace.endpoint-current
        h = memory.h
        if cfg.mode == "replan_observed":
            e = h = goal-trace.initial
        elif cfg.mode == "replan_endpoint":
            h = trace.endpoint-trace.initial
        r = goal-current
        if (h.shape != r.shape or current.ndim != 2 or not all(torch.isfinite(t).all() for t in (e,h,r))):
            raise ValueError("Inconsistent or nonfinite replan features")
        scale = (e.square()+r.square()).sum(1,keepdim=True)
        similarity = 2*(e*r).sum(1,keepdim=True)/scale.clamp_min(1e-12)
        c = torch.where(scale>1e-12, similarity.clamp(0.,1.), 0.)
        if cfg.mode == "replan_fixed":
            # The only t=25 decision is whether the remaining intent is zero.
            # This control never uses endpoint surprise to estimate a gain.
            c = (r.square().sum(1,keepdim=True)>1e-12).to(current)
        width = h.norm(dim=-1,keepdim=True)
        axis = torch.where(width>1e-6,h/width.clamp_min(1e-6),0.)
        return cls(axis,c,cfg.mode=="replan_scalar")

    def apply(self, v: torch.Tensor, cfg: ReplanConfig) -> torch.Tensor:
        if v.shape != self.axis.shape or self.agreement.shape != (len(v),1):
            raise ValueError("Gain no longer aligned with the active slots")
        part = v if self.scalar else self.axis*(v*self.axis).sum(1,keepdim=True)
        signed = -cfg.gain if cfg.mode=="replan_reverse" else cfg.gain
        return v + signed*self.agreement*part

    def nbytes(self) -> int:
        return sum(t.numel()*t.element_size() for t in (self.axis,self.agreement))


class ReplanMixin(DirectRingMixin):
    """Use the existing private slot routing, write timing and zero-gain path."""

    def reset_ring(self, cfg: ReplanConfig) -> None:
        if not isinstance(cfg, ReplanConfig):
            raise ValueError("ReplanMixin serves only registered replan modes")
        # Original plan trace, with its own steering explicitly disabled.
        super().reset_ring(RingConfig(mode=cfg.write_mode, gain=0.))
        self.replan_config = cfg
        self._gain = None

    def get_action(self, info: dict, horizon: int = 1, prefix_actions=None) -> torch.Tensor:
        if len(self.ring_log) >= 2 or horizon != 5:
            raise ValueError("Expected the E1 two-plan budget")
        plan = super().get_action(info, horizon=horizon, prefix_actions=prefix_actions)
        item = self.ring_log[-1]
        if self._gain is not None:
            item["incremental_gain_bytes"] = self._gain.nbytes()
            item["forecast_bytes"] += self._gain.nbytes()
            self._gain = None
        return plan

    def goal_intent(self, current: torch.Tensor, goal: torch.Tensor,
                    steps_remaining: int | float) -> torch.Tensor:
        cfg = self.replan_config
        if self._block == 0 and self._trace is not None:
            self._gain = IntentGain.from_feedback(cfg, self._trace, self._path, current, goal)
            self._log["agreement"] = self._gain.agreement.flatten().tolist()
            self._log["online_updates"] = len(current) if cfg.gain else 0
            self._log["uses_endpoint_error"] = cfg.mode not in ("replan_fixed", "replan_observed")
            self._log["before"] = []
            self._log["after"] = []
        v = super().goal_intent(current,goal,steps_remaining)
        if self._gain is None:
            return v
        # Keep the full before/after sequences in the audit trail only. No
        # information from the log is available to the controller or writer.
        out = self._gain.apply(v,cfg)
        if self._block == 0:
            self._log["nonzero_updates"] = int(((out-v).norm(dim=1)>0).sum())
        self._log["before"].append(v.tolist())
        self._log["after"].append(out.tolist())
        return out
