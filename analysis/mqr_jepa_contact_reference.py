"""Independent complex-plane features and full-data least squares for checking online contact readers."""
from __future__ import annotations

import numpy as np

from analysis import mqr_jepa_object_reference as obj
from analysis.mqr_jepa_intact_audit import check
from mqr.jepa import contact_online as settings


def rotate(x: np.ndarray, angle: np.ndarray, odd: bool) -> np.ndarray:
    indices = np.arange(int(odd),x.shape[1],2)
    following = (indices+1)%x.shape[1]
    z = (x[:,indices]+1j*x[:,following])*np.exp(1j*angle)
    result = np.empty_like(x)
    result[:,indices],result[:,following] = z.real,z.imag
    return result


def closed(q: np.ndarray, h0: np.ndarray) -> np.ndarray:
    """Close using explicit edge indexing, without modulo state reads."""
    h = h0
    for i,j in ((0,1),(1,2),(2,3),(3,4),(4,0)):
        a,b = np.split(q[:,j]-q[:,i],2,axis=1)
        h = rotate(rotate(rotate(h,a/2.,False),b,True),a/2.,False)
    return h-h0


def variables(params: dict, initial: np.ndarray, previous: np.ndarray, physical: np.ndarray,
              start: np.ndarray, path: np.ndarray, response: list, gru: bool = True) -> dict:
    """Evaluate the learned model at the actual path. The reference increments stay in float32."""
    inputs = obj.inputs(initial,previous[:,-1],physical,*response)
    dz = np.diff(np.concatenate((start[:,None],path),1),axis=1)
    y,history,q = obj.forward(params["ring"],"ring",inputs,dz)
    base = np.broadcast_to(params["ring"]["initial"].astype(float),q[:,0].shape)
    data = dict(pose=y[:,-1],history=history[:,-1],initial=base,q=q,geometry=inputs)
    if gru:
        data["gru"] = obj.forward(params["gru"],"gru",inputs,dz)[1][:,-1]
    return data


def design(x: dict, mode: str) -> np.ndarray:
    q = x["q"]
    common = np.column_stack((np.ones(len(q)),x["pose"]/2.))
    if mode=="bias":
        return common[:,:1]
    if mode=="current":
        return common
    if mode=="fifo":
        return np.column_stack((common,q.reshape(len(q),240)/np.sqrt(240.)))
    single = x["history"]-x["initial"]
    primary = single
    if mode=="last":
        primary = q[:,4]
    elif mode=="sum":
        primary = np.sum(q,axis=1)/5.
    elif mode=="ema":
        primary = np.average(q,axis=1,weights=[.5**i for i in range(4,-1,-1)])
    elif mode=="gru":
        primary = x["gru"]
    elif mode in ("double","swap","area","plane","duplicate","normalized"):
        if mode=="area":
            # Fan triangulation, anchored at q[0].
            z = q-q[:,0:1]
            partner = np.concatenate((z[:,:,1:],z[:,:,:1]),2)
            value = .5*(z[:,1:-1]*partner[:,2:]-partner[:,1:-1]*z[:,2:]).sum(axis=1)
        elif mode=="plane":
            value = np.zeros_like(single)
        elif mode in ("duplicate","normalized"):
            primary = single/np.sqrt(2.) if mode=="normalized" else single
            value = primary
        else:
            value = closed(q if mode=="double" else q[:,[0,2,1,3,4]],x["initial"])
        primary = np.column_stack((primary,value))
    else:
        check(mode=="single","Unexpected reference features")
    return np.column_stack((common,primary/np.sqrt(48.)))


def labels(initial: np.ndarray, slots: np.ndarray, observed: np.ndarray) -> tuple:
    y = np.zeros((len(initial),4))
    valid = np.zeros(len(initial),bool)
    check(np.array_equal(np.unique(slots),slots) and np.all((slots>=0)&(slots<len(y))),"Repeated slot")
    if len(slots):
        t,ok = obj.relative(initial[slots],observed[:,None])
        y[slots],valid[slots] = t[:,0],ok[:,0]
    return y,valid


def close(actual: np.ndarray, expected: np.ndarray, tol: float = 2.e-10) -> float:
    check(actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all(),
          "Invalid online arrays")
    error = float(abs(actual-expected).max(initial=0.))
    check(error <= tol, "Independent online computation differs: "+str(error))
    return error


class Support:
    """Retain prior rows only on the evaluation side. Solve augmented least squares by QR."""

    def __init__(self, mode: str):
        self.mode = mode
        self.d = settings.DIM[mode]
        self.x = [np.eye(self.d)]
        self.y = [np.zeros((self.d,4))]

    def weight(self) -> np.ndarray:
        q,r = np.linalg.qr(np.vstack(self.x), mode="reduced")
        return np.linalg.solve(r,q.T@np.vstack(self.y))

    def update(self, design: np.ndarray, labels: np.ndarray) -> None:
        check(design.shape == (len(labels),self.d) and labels.shape[1:]==(4,), "Misaligned targets")
        self.x.append(design.copy())
        self.y.append(labels.copy())

    def count(self) -> int:
        return sum(len(x) for x in self.x[1:])

    def bytes(self) -> int:
        return 8*self.d*(self.d+8)


class Auditor:
    """Reconstruct each policy from prior observations, never from the reported coefficients."""

    def __init__(self, name: str):
        self.name = name
        first = dict(frozen="bias",once="double",mismatch="double",grow="single",
                     grow_copy="single",grow_area="single",restart="single",preallocated="single")
        self.base = Support(first.get(name,name))
        self.trial = Support("double") if name=="preallocated" else None
        self.valid_wins = []
        self.batches = 0

    def active(self) -> bool:
        return len(self.valid_wins)>=2 and all(self.valid_wins[-2:])

    def reader(self) -> Support:
        return self.trial if self.active() else self.base

    def forecasts(self, data: dict) -> dict:
        arrays = {}
        def evaluate(support: Support, field: str):
            w = support.weight()
            arrays[field] = w
            return data["pose"]+design(data,support.mode)@w
        base = evaluate(self.base,"base")
        if self.trial is not None:
            arrays["shadow"] = evaluate(self.trial,"second")
        arrays["forecast"] = arrays["shadow"] if self.active() else base
        if self.name in ("double","grow"):
            if self.active() or self.name=="double":
                w = arrays["second" if self.active() else "base"]
                arrays["masked"] = data["pose"]+design(data,"single")@w[:-48]
                arrays["swapped"] = data["pose"]+design(data,"swap")@w
            else:
                arrays["masked"] = arrays["swapped"] = base
        return arrays

    def step(self, data: dict, target: np.ndarray, valid: np.ndarray, log: dict, arrays: dict) -> float:
        support = self.reader()
        before = self.forecasts(data)
        check(set(arrays)==set(before),"Missing predictions or changed candidate allocation")
        gap = max(close(arrays[k],v) for k,v in before.items())
        n = int(valid.sum())
        observed = target[valid]
        frozen = observed-data["pose"][valid]
        design_x = design(data,self.base.mode)[valid]
        residual = frozen-design_x@before["base"]
        def spread(y):
            return float(16.*np.sqrt(np.var(y[:,:2],axis=0).mean())) if n else 0.
        uncertainty,original = spread(residual),spread(frozen)
        alternatives = dict(grow="double",restart="single",grow_area="area",grow_copy="duplicate")
        made = self.trial is None and self.name in alternatives and n>=4 and min(uncertainty,original)>1.
        if made:
            self.trial = Support(alternatives[self.name])
        expected = dict(batch=self.batches+1, valid=n, selected=support.mode, active=self.active(), created=made)
        improvement = None
        if "shadow" in before and n>=4:
            rms = min(np.mean(frozen**2),np.mean(residual**2))
            improvement = float(rms-np.mean((observed-before["shadow"][valid])**2))
            self.valid_wins.append(improvement>1.e-12)
        status = log["mse_advantage"]
        check((status is None) == (improvement is None)
              and (status is None or abs(status-improvement)<1.e-10)
              and abs(log["spread_pixels"]-uncertainty)<1.e-9
              and abs(log["frozen_pixels"]-original)<1.e-9,"Incorrect growth evidence")
        if self.name=="mismatch":
            frozen = np.concatenate([frozen[-1:],frozen[:-1]])
        if self.name!="frozen" and (self.name!="once" or not self.batches):
            self.base.update(design_x,frozen)
        if self.trial is not None:
            self.trial.update(design(data,self.trial.mode)[valid],frozen)
        self.batches += 1
        streak = 0
        for win in reversed(self.valid_wins):
            if not win:
                break
            streak += 1
        expected.update(streak=streak, active_next=self.active(), next=self.reader().mode,
                        bytes=self.base.bytes()+(self.trial.bytes() if self.trial else 0),
                        observations=self.base.count(),candidate_observations=(
                            self.trial.count() if self.trial is not None else None))
        check(all(log[k]==v for k,v in expected.items()), "Incorrect stream state or budget")
        return gap
