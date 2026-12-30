"""Fixed-coordinate differences of differences for paired sources and command orders."""
from __future__ import annotations

from itertools import product

import numpy as np

from analysis.mqr_jepa_predictor_content import StateProbe, state_axes

GROUPS = ("pusher","object","yaw","speed")
MAIN = ("frozen","gru","instant","plain_ring","ring_reset","ring_swap","null")


def effects(x: np.ndarray) -> dict:
    """[N,4,T,D] -> [N,T,D] effects. Take the contrast *before* nonlinear scoring."""
    x = np.asarray(x,dtype=np.float64)
    if (x.ndim != 4 or x.shape[1] != 4 or len(x) % 2 or min(x.shape) <= 0
            or not np.isfinite(x).all()):
        raise ValueError("Need paired finite branches")
    own,other = x[:,0]-x[:,1],x[:,2]-x[:,3]
    return dict(own=own,other=other,interaction=own-other)


def rows(pred: np.ndarray, target: np.ndarray) -> dict:
    """Nonzero cosines exclude zero denominators. Exact direction ties count as one half."""
    p,t = np.asarray(pred,float),np.asarray(target,float)
    if (p.ndim != 3 or p.shape != t.shape or p.size == 0 or not np.isfinite(p).all()
            or not np.isfinite(t).all()):
        raise ValueError("Unmatched responses")
    dot = (p*t).sum(-1)
    norm = np.linalg.norm(p,axis=-1)*np.linalg.norm(t,axis=-1)
    return dict(mse=np.square(p-t).mean(-1),energy=np.square(t).mean(-1),
                predicted=np.square(p).mean(-1),zero=(t==0.).all(-1),
                cosine=np.divide(dot,norm,out=np.zeros_like(dot),where=norm>0.),
                valid=norm>0.,direction=np.where(abs(dot)<=1.e-12,.5,(dot>0.).astype(float)))


def ratio(num: np.ndarray, den: np.ndarray) -> list:
    return [float(x/y) if y>0. else None for x,y in zip(num,den,strict=True)]


def summary(data: dict) -> dict:
    values = {k:v.mean(0).tolist() for k,v in data.items() if k not in ("cosine","valid")}
    values["ratio"] = ratio(data["mse"].sum(0),data["energy"].sum(0))
    values["cosine"] = ratio(data["cosine"].sum(0),data["valid"].sum(0))
    values["cosine_count"] = data["valid"].sum(0).tolist()
    return values


def state_target(s: np.ndarray, probe: StateProbe) -> np.ndarray:
    """[N,4,5,7] of Pymunk observations in the *probe* training coordinates."""
    if s.ndim != 4 or s.shape[1:] != (4,5,7):
        raise ValueError("Wrong score-only state")
    labels = state_axes(s.reshape(-1,5,7)).reshape(len(s),4,5,8)
    return (labels-probe.location)/probe.spread


def panel(z: np.ndarray, pred: np.ndarray, target: np.ndarray, probe: StateProbe) -> tuple:
    """Score the same interaction on visual features and four independent physical groups."""
    if (pred.shape != z.shape or target.shape != (*pred.shape[:3],8)
            or z.shape[1:3] != (4,5) or z.shape[-1] != len(probe.center)):
        raise ValueError("Invalid scoring shapes")
    fitted = ((pred.astype(float)-probe.center)/probe.scale)@probe.coefficients
    inputs = {"latent":(pred,z)}
    for j,k in enumerate(GROUPS):
        cols = slice(2*j,2*(j+1))
        inputs[k] = (fitted[...,cols],target[...,cols])
    report,details = {},{}
    for k,(p,t) in inputs.items():
        pe,te = effects(p),effects(t)
        record = report[k] = {}
        for effect in pe:
            stats = rows(pe[effect],te[effect])
            if any(np.any(stats[key][:,0]) for key in ("mse","energy","predicted")):
                raise ValueError("Changed first block")
            record[effect] = summary(stats)
            if effect=="interaction":
                details[k] = stats
    return report,details


def pooled(values: np.ndarray) -> np.ndarray:
    """Keep both command sources within one sampling unit for all three weights."""
    if (values.ndim != 2 or values.shape[0] != 3 or not values.shape[1]
            or values.shape[1]%2 or not np.isfinite(values).all()):
        raise ValueError("Need all weights with adjacent pairs")
    return values.reshape(3,-1,2).mean(2)


def samples(n: int, draws: int = 10000, seed: int = 38177) -> np.ndarray:
    if min(n,draws) <= 0:
        raise ValueError("Empty sampling scheme")
    return np.random.default_rng(seed).integers(n,size=(draws,n))


def paired(difference: np.ndarray, energy: np.ndarray, ids: np.ndarray) -> dict:
    """Both error differences and differences of ratios use a common paired resample."""
    change = pooled(difference)
    power = pooled(energy)
    if (ids.ndim != 2 or not len(ids) or ids.shape[1] != change.shape[1] or
            not np.issubdtype(ids.dtype,np.integer) or ids.min()<0 or ids.max()>=ids.shape[1]
            or change.shape != power.shape or (energy<0.).any()):
        raise ValueError("Incorrect pairing or power")
    w = change.mean(1)
    sign = np.array(list(product((-1.,1.),repeat=3)))
    dist = (sign@w)/3
    result = dict(weights=w.tolist(),mean=float(w.mean()),pairs=ids.shape[1],
                  p=float(np.mean(abs(dist)>=abs(w.mean())-1.e-12)),
                  interval=np.quantile(change.mean(0)[ids].mean(1),[.025,.975]).tolist())
    denom = power.mean(1)
    if np.any(denom<=0.):
        return dict(result,ratio=None)
    spreads = []
    for i in range(0,len(ids),500):
        take = ids[i:i+500]
        y = power[:,take].mean(2)
        x = change[:,take].mean(2)
        ratio_draws = np.divide(x,y,out=np.full_like(y,np.nan),where=y>0.).mean(0)
        spreads.append(ratio_draws)
    boot = np.concatenate(spreads)
    result["ratio"] = dict(mean=float((w/denom).mean()),weights=(w/denom).tolist(),
                           undefined=int((~np.isfinite(boot)).sum()),
                           interval=np.quantile(boot,[.025,.975]).tolist()
                           if np.isfinite(boot).all() else None)
    return result


def compare(all_rows: dict, weights: tuple) -> dict:
    """Primary = fifth-block interactions. Physical comparisons remain diagnostic."""
    def last(k,field,metric):
        return np.stack([all_rows[str(w)][k][field][metric][:,4] for w in weights])

    power = last("ring","latent","energy")
    ids = samples(power.shape[1]//2)
    small = 2.*(last("ring","object","energy")+last("ring","yaw","energy")) <= 1.e-12
    if not np.array_equal(small,np.broadcast_to(small[0],small.shape)):
        raise ValueError("Mismatched physical outcomes")
    effect = {}
    for k in MAIN:
        comparisons = effect[k] = {}
        for field in ("latent",*GROUPS):
            energy = last("ring",field,"energy")
            base = last(k,field,"mse")
            if not np.array_equal(last(k,field,"energy"),energy):
                raise ValueError("Methods were compared on different targets")
            d = last("ring",field,"mse")-base
            data = comparisons[field] = paired(d,energy,ids)
            data["contribution"] = [float((d*mask).mean()) for mask in (small,~small)]
    return dict(ring_minus=effect,near_zero_object=int(small[0].sum()),
                sources=int(power.shape[1]),draws=len(ids))
