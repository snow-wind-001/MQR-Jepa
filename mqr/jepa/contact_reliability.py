"""Sequential reliability estimates for using new memory in a frozen image-based forecaster.

Each proposal is made on its own issued trajectory. Parameters and risk evidence
are updated together, only after the entire submitted batch becomes observable.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import contact_online as online

DYNAMIC = {"protected":"double", "protected_mismatch":"double", "reserved":"double", "restart":"single",
           "copy":"duplicate", "area":"area"}
BASIC = ("frozen","raw","raw_double","gated_single","shrink","quarter",
         "current","gru","fifo","mismatch","grouped")
ARMS = (*BASIC,*DYNAMIC)
MIXES = ("adaptive","reverse","equal","once","mismatch","grouped","endpoint")


class Reliability:
    """Past prediction directions d and residuals r determine the bounded gain for the next batch."""

    def __init__(self, device: str | torch.device, grouped: bool = False):
        self.parts = 2 if grouped else 1
        self.sums = torch.zeros(2,self.parts,device=device,dtype=torch.double)

    def gain(self) -> torch.Tensor:
        """Return four coordinate gains. All are identical except under the two-part ablation."""
        alpha = (self.sums[0]/(1.+self.sums[1])).clamp(0.,1.)
        return alpha.repeat_interleave(4//self.parts)

    @torch.no_grad()
    def add(self, delta: torch.Tensor, residual: torch.Tensor) -> None:
        if (delta.shape!=residual.shape or delta.shape!=(len(delta),4) or
                any(x.dtype!=torch.double or x.device!=self.sums.device or not x.isfinite().all()
                    for x in (delta,residual))):
            raise ValueError("Expected finite double [batch,4] changes and errors")
        if not len(delta):
            return
        d,r = (x.reshape(len(delta),self.parts,4//self.parts) for x in (delta,residual))
        total = self.sums+torch.stack(((d*r).sum((0,2)),d.square().sum((0,2))))
        if not total.isfinite().all():
            raise ArithmeticError("Invalid accumulated evidence")
        self.sums = total

    def storage(self) -> int:
        return self.sums.element_size()*self.sums.numel()


def checked(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> None:
    if (x.shape!=y.shape or x.shape!=(len(x),4) or y.dtype!=x.dtype or x.dtype!=torch.double
            or not len(x) or x.device!=y.device or x.device!=mask.device or mask.shape!=(len(x),)
            or mask.dtype!=torch.bool or not x.isfinite().all() or not y[mask].isfinite().all()):
        raise ValueError("Incomplete or nonfinite targets")


def measured_error(truth: torch.Tensor, start: torch.Tensor, valid: torch.Tensor, shuffle: bool) -> torch.Tensor:
    checked(start,truth,valid)
    diff = truth[valid]-start[valid]
    return diff.roll(1,0) if shuffle else diff


@dataclass(frozen=True)
class Blend:
    reference: torch.Tensor
    delta: torch.Tensor
    gain: torch.Tensor
    value: torch.Tensor


class Mixer:
    """Compare two pre-existing forecasts by the same-action estimates from past batches."""

    def __init__(self, mode: str, device: str | torch.device):
        if mode not in MIXES:
            raise ValueError("Unknown mixture")
        self.mode = mode
        self.risk = Reliability(device,mode=="grouped")
        self.steps = 0
        self.pending: Blend | None = None

    def gain(self) -> torch.Tensor:
        a = self.risk.gain()
        if self.mode in ("equal","endpoint"):
            return torch.full_like(a,.5 if self.mode=="equal" else 1.)
        return 1.-a if self.mode=="reverse" else a

    @torch.no_grad()
    def submit(self, before: torch.Tensor, other: torch.Tensor) -> Blend:
        if self.pending is not None:
            raise RuntimeError("An earlier batch has not received feedback")
        checked(before,other,torch.ones(len(before),device=before.device,dtype=torch.bool))
        alpha = self.gain()
        out = torch.lerp(before,other,alpha)
        x,y = (other,before) if self.mode=="reverse" else (before,other)
        self.pending = Blend(x,y-x,alpha,out)
        return self.pending

    @torch.no_grad()
    def observe(self, submission: Blend, truth: torch.Tensor, valid: torch.Tensor) -> dict:
        if self.pending is None or self.pending is not submission:
            raise RuntimeError("Repeated or foreign evidence")
        residual = measured_error(truth,submission.reference,valid,self.mode=="mismatch")
        if self.mode not in ("equal","endpoint") and (self.mode!="once" or not self.steps):
            self.risk.add(submission.delta[valid],residual)
        self.steps += 1
        self.pending = None
        return dict(batch=self.steps,valid=len(residual),gain=submission.gain.tolist(),
                    following=self.gain().tolist(),bytes=self.risk.storage())


@dataclass(frozen=True)
class Prediction:
    code: online.Encoding
    raw: torch.Tensor
    trial: torch.Tensor | None
    primary: torch.Tensor
    challenger: torch.Tensor | None
    deployed: torch.Tensor
    selected: str
    gain: torch.Tensor
    trial_gain: torch.Tensor | None


class Reader:
    """Keep zero calibration available even after the first readout has been trained."""

    def __init__(self, name: str, device: str | torch.device):
        if name not in ARMS:
            raise ValueError("Unknown calibration scheme")
        self.name = name
        kind = dict(frozen="bias",raw_double="double",current="current",gru="gru",fifo="fifo").get(
            name,"single")
        self.first = online.Ridge(kind,device)
        self.risk = Reliability(device,name=="grouped")
        self.trial: online.Ridge | None = None
        self.trial_risk: Reliability | None = None
        if name=="reserved":
            self._create()
        self.permission = False
        self.streak = 0
        self.batches = 0
        self.pending: Prediction | None = None

    def _create(self) -> None:
        if self.trial is not None:
            raise RuntimeError("Candidate already allocated")
        self.trial = online.Ridge(DYNAMIC[self.name],self.first.weight.device)
        self.trial_risk = Reliability(self.first.weight.device)

    def storage(self) -> int:
        n = self.first.storage()+self.risk.storage()
        if self.trial is not None:
            n += self.trial.storage()+self.trial_risk.storage()
        return n

    def selection(self) -> str:
        if self.trial is not None and self.streak>=2:
            return "trial"
        if self.name=="frozen" or ((self.name=="gated_single" or self.name in DYNAMIC)
                                   and not self.permission):
            return "frozen"
        return "first"

    def gain(self) -> torch.Tensor:
        a = self.risk.gain()
        fixed = dict(frozen=0.,raw=1.,raw_double=1.,quarter=.25)
        return torch.full_like(a,fixed[self.name]) if self.name in fixed else a

    def snapshot(self) -> online.Readout:
        """The current prediction and the action Jacobian must use identical coefficients."""
        selected = self.selection()
        if selected=="trial":
            return online.Readout(self.trial.kind,self.trial.weight*self.trial_risk.gain())
        weight = self.first.weight
        w = torch.zeros_like(weight) if selected=="frozen" else weight*self.gain()
        return online.Readout(self.first.kind,w)

    @torch.no_grad()
    def submit(self, code: online.Encoding) -> Prediction:
        if self.pending is not None:
            raise RuntimeError("Repeated prediction before receiving feedback")
        x = code.pose
        raw = self.first.snapshot()(code)
        a = self.gain()
        primary = raw if self.name in ("raw","raw_double") else x+a*(raw-x)
        trial = challenger = b = None
        if self.trial is not None:
            b = self.trial_risk.gain()
            trial = self.trial.snapshot()(code)
            challenger = x+b*(trial-x)
        selected = self.selection()
        deployed = {"frozen":x,"first":primary,"trial":challenger}[selected]
        if not len(x) or any(not t.isfinite().all() for t in (deployed,primary,challenger) if t is not None):
            raise ValueError("Invalid prediction")
        self.pending = Prediction(code,raw,trial,primary,challenger,deployed,selected,a,b)
        return self.pending

    @torch.no_grad()
    def observe(self, pending: Prediction, truth: torch.Tensor, valid: torch.Tensor) -> dict:
        if self.pending is None or self.pending is not pending:
            raise RuntimeError("Repeated or foreign evidence")
        code = pending.code
        residual = measured_error(truth,code.pose,valid,self.name in ("mismatch","protected_mismatch"))
        n = len(residual)
        x = code.pose[valid]
        def spread(v: torch.Tensor) -> float:
            return float(16.*(v[:,:2]-v[:,:2].mean(0)).square().mean().sqrt())
        base_error = residual-(pending.primary[valid]-x)
        first_gain = trial_gain = None
        created = False
        if n>=4:
            reference = residual.square().mean()
            first = base_error.square().mean()
            first_gain = float(reference-first)
            self.permission = first_gain>1.e-12
            if pending.challenger is not None:
                trial = (residual-(pending.challenger[valid]-x)).square().mean()
                trial_gain = float(torch.minimum(reference,first)-trial)
                self.streak = self.streak+1 if trial_gain>1.e-12 else 0
            elif self.name in DYNAMIC and min(spread(residual),spread(base_error))>1.:
                self._create()
                created = True
        if self.name!="frozen":
            self.risk.add(pending.raw[valid]-x,residual)
            self.first.add(online.features(code,self.first.kind)[valid],residual)
        if self.trial is not None:
            if pending.trial is not None:
                self.trial_risk.add(pending.trial[valid]-x,residual)
            self.trial.add(online.features(code,self.trial.kind)[valid],residual)
        self.batches += 1
        self.pending = None
        return dict(batch=self.batches,valid=n,selected=pending.selected,following=self.selection(),
                    gain=pending.gain.tolist(),trial_gain=(
                        pending.trial_gain.tolist() if pending.trial_gain is not None else None),
                    first_advantage=first_gain,trial_advantage=trial_gain,created=created,streak=self.streak,
                    permission=self.permission,bytes=self.storage(),support=self.first.count,
                    trial_support=self.trial.count if self.trial is not None else None)
