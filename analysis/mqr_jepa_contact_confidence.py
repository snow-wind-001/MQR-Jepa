"""Row-wise replay of past forecast directions and labels, independently of online moments."""
from __future__ import annotations

import numpy as np

from analysis import mqr_jepa_contact_reference as ref
from analysis.mqr_jepa_intact_audit import check


class Pairs:
    """Refit a scalar on all earlier direction/error pairs with one unit precision row."""

    def __init__(self, grouped: bool):
        self.groups = 2 if grouped else 1
        self.pairs = []

    def add(self, delta: np.ndarray, error: np.ndarray) -> None:
        check(delta.shape==error.shape==(len(error),4),"Invalid exposure")
        self.pairs.append((delta.copy(),error.copy()))

    def gain(self) -> np.ndarray:
        if not self.pairs:
            return np.zeros(4)
        d,r = [np.vstack(v) for v in zip(*self.pairs)]
        alpha = np.zeros(4)
        for i in np.split(np.arange(4),self.groups):
            x = np.append(d[:,i].ravel(),1.)
            y = np.append(r[:,i].ravel(),0.)
            alpha[i] = np.clip(np.linalg.lstsq(x[:,None],y,rcond=None)[0][0],0.,1.)
        return alpha


def check_log(log: dict, expected: dict) -> None:
    check(set(log)==set(expected),"Changed log fields")
    for k,v in expected.items():
        if isinstance(v,(float,np.ndarray)):
            check(log[k] is not None and np.shape(log[k])==np.shape(v) and
                  np.allclose(v,log[k],rtol=0.,atol=2.e-10),"Incorrect coefficient or risk "+k)
        else:
            check(log[k]==v,"Wrong lifecycle field "+k)


def error(truth: np.ndarray, fixed: np.ndarray, valid: np.ndarray, wrong: bool) -> np.ndarray:
    r = truth[valid]-fixed[valid]
    return np.concatenate((r[-1:],r[:-1])) if wrong else r


class Blend:
    def __init__(self, kind: str):
        self.kind = kind
        self.fit = Pairs(kind=="grouped")
        self.index = 0

    def gain(self) -> np.ndarray:
        if self.kind in ("equal","endpoint"):
            return np.full(4,.5 if self.kind=="equal" else 1.)
        a = self.fit.gain()
        return 1.-a if self.kind=="reverse" else a

    def step(self, x: np.ndarray, z: np.ndarray, truth: np.ndarray, valid: np.ndarray,
             log: dict, saved: np.ndarray) -> float:
        a = self.gain()
        gap = ref.close(saved,(1.-a)*x+a*z)
        if self.kind=="reverse":
            x,z = z,x
        inc = error(truth,x,valid,self.kind=="mismatch")
        if self.kind not in ("equal","endpoint") and (self.kind!="once" or not self.index):
            self.fit.add(z[valid]-x[valid],inc)
        self.index += 1
        check_log(log,dict(valid=len(inc),gain=a,following=self.gain(),batch=self.index,bytes=16*self.fit.groups))
        return gap


class Audit:
    """QR support fits and an explicit history of eligible votes."""
    options = {"protected":"double","reserved":"double","area":"area","copy":"duplicate",
               "restart":"single","protected_mismatch":"double"}

    def __init__(self, name: str):
        self.name = name
        self.fit = Pairs(name=="grouped")
        self.second_fit = Pairs(False)
        mode = dict(frozen="bias",raw_double="double",current="current",fifo="fifo",gru="gru").get(name,"single")
        self.first = ref.Support(mode)
        self.second = ref.Support("double") if name=="reserved" else None
        self.wins = []
        self.allowed = False
        self.index = 0

    def choice(self) -> str:
        if len(self.wins)>1 and all(self.wins[-2:]):
            return "trial"
        if self.name=="frozen" or (self.name in (*self.options,"gated_single") and not self.allowed):
            return "frozen"
        return "first"

    def predict(self, x: dict) -> tuple:
        fixed = x["pose"]
        correction = ref.design(x,self.first.mode)@self.first.weight()
        override = dict(frozen=0.,raw=1.,raw_double=1.,quarter=.25)
        a = np.full(4,override[self.name]) if self.name in override else self.fit.gain()
        b = None
        expected = dict(raw=fixed+correction,primary=fixed+correction*a)
        if self.second is not None:
            b = self.second_fit.gain()
            delta = ref.design(x,self.second.mode)@self.second.weight()
            expected.update(trial=fixed+delta,challenger=fixed+delta*b)
        chosen = self.choice()
        expected["deployed"] = {"frozen":fixed,"first":expected["primary"],
                                "trial":expected.get("challenger")}[chosen]
        return expected,chosen,a,b

    def step(self, x: dict, truth: np.ndarray, valid: np.ndarray, log: dict, data: dict) -> float:
        fields,selected,a,b = self.predict(x)
        check(set(data)==set(fields),"Wrong number of proposals")
        gap = max(ref.close(data[k],v) for k,v in fields.items())
        f = x["pose"]
        r = error(truth,f,valid,self.name in ("mismatch","protected_mismatch"))
        n = len(r)
        created = False
        first_gain = second_gain = None
        if n>=4:
            first = f[valid]+r-fields["primary"][valid]
            e,e0 = np.mean(first**2),np.mean(r**2)
            first_gain = float(e0-e)
            self.allowed = first_gain>1.e-12
            if self.second is None:
                spread = [np.var(v[:,:2],axis=0).mean() for v in (r,first)]
                if self.name in self.options and min(spread)>1./256.:
                    self.second = ref.Support(self.options[self.name])
                    created = True
            else:
                trial = f[valid]+r-fields["challenger"][valid]
                second_gain = float(min(e,e0)-np.mean(trial**2))
                self.wins.append(second_gain>1.e-12)
        if self.name!="frozen":
            self.fit.add(fields["raw"][valid]-f[valid],r)
            self.first.update(ref.design(x,self.first.mode)[valid],r)
        if self.second is not None:
            if "trial" in fields:
                self.second_fit.add(fields["trial"][valid]-f[valid],r)
            self.second.update(ref.design(x,self.second.mode)[valid],r)
        streak = 0
        for won in self.wins[::-1]:
            if not won:
                break
            streak += 1
        self.index += 1
        memory = self.first.bytes()+16*self.fit.groups
        if self.second:
            memory += self.second.bytes()+16
        check_log(log,dict(batch=self.index,valid=n,selected=selected,following=self.choice(),gain=a,trial_gain=b,
            first_advantage=first_gain,trial_advantage=second_gain,created=created,streak=streak,
            permission=self.allowed,bytes=memory,support=self.first.count(),
            trial_support=self.second.count() if self.second else None))
        return gap
