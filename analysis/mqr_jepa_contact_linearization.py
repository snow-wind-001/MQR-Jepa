"""Check contact readers by frozen-context numerical derivatives and prior-only QR fits."""
from __future__ import annotations

import numpy as np

from analysis import mqr_jepa_contact_reference as ref
from analysis import mqr_jepa_object_control as physics
from analysis import mqr_jepa_state_reference as moving
from analysis.mqr_jepa_intact_audit import check
from experiments import mqr_jepa_contact_live as run

obj = ref.obj
EXTRA = ("base","forecast","second","shadow","masked","swapped")


def weights(auditors: dict) -> dict:
    """Only the auditor's previously verified examples determine the active coefficients."""
    readers = {}
    for k,s in auditors.items():
        chosen = s.reader()
        readers[k] = (chosen.mode,chosen.weight())
    for k,(source,operation) in run.FORKS.items():
        mode,w = readers[source]
        check(mode in ("single","double"),"Invalid counterfactual")
        if mode=="single":
            readers[k] = mode,w
        elif operation=="masked":
            readers[k] = "single",w[:-48]
        else:
            readers[k] = "swap",w
    return readers


def models(w: int, gpu: str) -> dict:
    trained = run.state.records(gpu)
    base = run.old.study.records(gpu)
    return {**{k:run.old.study.parameters(w,k,base)[1] for k in ("ring","gru")},
            **{k:run.state.parameters(w,k,trained)[1] for k in run.WEIGHTS}}


class Operation:
    """One incoming Direct solve with fixed JEPA increments and fixed opening camera features."""

    def __init__(self, first: dict, prior: np.ndarray, coeff: list, nets: dict, readers: dict):
        self.current,self.goal = first["cls_late"],first["goal_cls_late"]
        self.prior,self.coeff,self.nets,self.readers = prior,coeff,nets,readers
        self.start,self.path = first["start"],first["path"]
        self.dz = np.diff(np.concatenate([self.start[:,None],self.path],axis=1),axis=1)
        self.valid = obj.valid(self.current)&obj.valid(self.goal)
        self.desired = obj.relative(self.current,self.goal[:,None])[0][:,0]
        self.u,self.a = first["nominal"],first["adjusted"]

    def linear(self, commands: np.ndarray, keys: list) -> dict:
        """For each displaced trajectory, rebuild the common contact forecast only once."""
        x = ref.variables(self.nets,self.current,self.prior,commands,self.start,self.path,self.coeff)
        result = {}
        features = {}
        for key in keys:
            if key in self.readers:
                kind,w = self.readers[key]
                if kind not in features:
                    features[kind] = ref.design(x,kind)
                value = x["pose"]+features[kind]@w
            else:
                net,intervention = run.READERS[key]
                value = moving.forward(self.nets[net],net,x["geometry"],self.dz,intervention)[0][:,-1]
            result[key] = np.where(self.valid[:,None],value,0.)
        return result

    def numerical(self, keys: list, limit: float) -> tuple:
        prediction = self.linear(self.u.astype(float),keys)
        jac = {k:np.empty((len(self.u),4,8)) for k in keys}
        step = 1.e-5
        for j,delta in enumerate(physics.gradient.columns()):
            high = self.linear(self.u+delta*limit*step,keys)
            low = self.linear(self.u-delta*limit*step,keys)
            for k in keys:
                jac[k][:,:,j] = (high[k]-low[k])/(2.*step)
        return prediction,jac

    def arrival(self, key: str, command: np.ndarray) -> tuple:
        """The physical trajectory uses the rounded proposal, not the nominal Direct plan."""
        if key in self.readers:
            kind,w = self.readers[key]
            x = ref.variables(self.nets,self.current,self.prior,command,self.start,self.path,self.coeff,
                              gru=kind=="gru")
            return x["pose"]+ref.design(x,kind)@w,x
        net,method = run.READERS[key]
        g = obj.inputs(self.current,self.prior[:,-1],command,*self.coeff)
        return moving.forward(self.nets[net],net,g,self.dz,method)[0][:,-1],None


def adjustment(data: dict, u: np.ndarray, a: np.ndarray, limit: float) -> dict:
    jac = data["derivative"]
    values = physics.independent_step(jac,data["desired"]-data["pose"],data["valid"],u,a,limit)
    errors = {}
    for k,expected in values.items():
        actual = data[k]
        if k=="enabled":
            check(actual.dtype==np.bool_ and np.array_equal(actual,expected),"Incorrect active rows")
        elif k=="singular":
            gap = float((abs(actual-expected)/(1.+expected[:,:1])).max(initial=0.))
            check(gap<1.e-7,"Incorrect spectrum")
            errors[k] = gap
        else:
            errors[k] = physics.close(actual,expected,1.e-9,k)
    rounding = physics.verify_sum(data["issued"],u,u,data["command"],limit)
    return dict(**errors,endpoint=float(rounding.max(initial=0.)))


def verify(op: Operation, proposals: dict, limit: float) -> tuple:
    """Check before any current-batch targets can enter the auditor's support."""
    keys = list(proposals)
    check(set(keys)==set(op.readers)|set(run.READERS),"Missing linearization")
    prediction,jac = op.numerical(keys,limit)
    errors,features = {},{}
    for key,values in proposals.items():
        check(np.array_equal(op.valid,values["valid"]) and values["valid"].dtype==np.bool_,
              "Changed trajectory validity")
        gaps = dict(desired=ref.close(values["desired"],np.where(op.valid[:,None],op.desired,0.)),
                    pose=ref.close(values["pose"],prediction[key]),
                    derivative=physics.close(values["derivative"],jac[key],1.e-5,"derivative"),
                    **adjustment(values,op.u,op.a,limit))
        forecast,x = op.arrival(key,values["issued"])
        gaps["arrival"] = ref.close(values["forecast"],forecast)
        if key in run.online.ARMS:
            features[key] = x
        for metric,gap in gaps.items():
            errors[metric] = max(errors.get(metric,0.),gap)
    return features,errors
