"""Independent complex-plane geometry and double arithmetic for the contact reader."""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from analysis.mqr_jepa_intact_audit import check
from analysis.mqr_jepa_observer_reference import linear,recurrence


def pair(x: np.ndarray) -> np.ndarray:
    return x[...,0].astype(float)+1j*x[...,1].astype(float)


def coords(x: np.ndarray) -> np.ndarray:
    return np.stack([x.real,x.imag],axis=-1)


def valid(x: np.ndarray,require: bool=True) -> np.ndarray:
    c = x[...,1,:]
    ok = ((c[...,7]>0)&(c[...,8]>0)&np.isfinite(c[...,:2]).all(-1)
          &(abs(abs(pair(c[...,4:6]))**2-1.) < .0001))
    if require:
        ok &= (x[...,0,7]>0) & np.isfinite(x[...,0,:2]).all(-1)
    return ok


def inputs(initial: np.ndarray,previous: np.ndarray,actions: np.ndarray,k: float,b: float) -> np.ndarray:
    """Enumerate the 26 absolute positions and then form the overlapping five blocks."""
    anchor = pair(initial[:,0,:2])-pair(initial[:,1,:2])
    basis = pair(initial[:,1,4:6]).conj()
    u = pair(actions)
    last = pair(previous)
    pieces = [anchor*basis]
    for i in range(25):
        pieces.append((anchor+k*np.sum(u[:,:i+1],axis=1)+b*(last-u[:,i]))*basis)
    path = np.stack(pieces,1)
    rows = []
    for j in range(0,25,5):
        p = path[:,j:j+6]
        positions = coords(p).reshape(len(path),12)/32.
        steps = coords(np.diff(p,axis=1)).reshape(len(path),10)/5.
        rows.append(np.column_stack([positions,steps]))
    return np.stack(rows,1)


def relative(start: np.ndarray,y: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    obj = start[:,1]
    c = pair(obj[:,4:6]).conj()[:,None]
    p = (pair(y[:,:,1,:2])-pair(obj[:,:2])[:,None])*c
    q = pair(y[:,:,1,4:6])*c-1.
    enabled = valid(start)[:,None]&valid(y,False)
    target = np.concatenate((coords(p)/16.,coords(q)),axis=2)
    return np.where(enabled[...,None],target,0.),enabled


def recenter(predicted: np.ndarray,decoded: np.ndarray,original: np.ndarray) -> np.ndarray:
    """Map a prediction from the decoded initial basis to the teacher's initial basis."""
    p = pair(decoded[:,1,:2])-pair(original[:,1,:2])
    a = pair(decoded[:,1,4:6])[:,None]
    b = pair(original[:,1,4:6]).conj()[:,None]
    position = ((p[:,None]/16.)+a*pair(predicted[...,:2]))*b
    direction = (1.+pair(predicted[...,2:]))*a*b-1.
    return np.concatenate([coords(position),coords(direction)],2)


def forward(net: dict,mode: str,geometry: np.ndarray,dz: np.ndarray,method: str="keep",
            start: np.ndarray | None=None) -> tuple:
    """Compute numpy output, states and q. Do not depend on any training labels."""
    if mode=="static":
        check(start is not None, "Static frame required")
        dz = np.repeat(start[:,None],5,axis=1)
    if mode.startswith("path_") or method=="no_dream":
        dz = np.zeros_like(dz)
    if mode=="dream":
        geometry = np.zeros_like(geometry)
    image = np.tanh(linear(dz.astype(float)/float(net["rms"]),net,"image"))
    u = linear(np.concatenate((geometry.astype(float),image),axis=2),net,"input")
    q = np.tanh(linear(u*expit(u),net,"angle"))
    base = np.broadcast_to(net["initial"].astype(float),q[:,0].shape)
    states = []
    for i in range(5):
        if mode.endswith("fifo"):
            w = np.arange(1,i+2,dtype=float)
            h = np.einsum("btf,t->bf",q[:,:i+1],w/np.sqrt(w@w))
        elif i==2 and method=="swap":
            h = base
            for step in (0,2,1):
                h = recurrence(h,q[:,step],net,mode)
        else:
            prev = base if i==0 or mode.endswith("last") or method=="reset" else states[i-1]
            h = recurrence(prev,q[:,i],net,mode)
        states.append(h)
    history = np.stack(states,1)
    residual = np.zeros_like(history) if method=="current" else history-base[:,None]
    hidden = linear(np.concatenate([q,residual],axis=2),net,"read")
    return linear(hidden*expit(hidden),net,"output"),history,q


def assemble(images: np.ndarray,u: np.ndarray,z: np.ndarray,path: np.ndarray,coeff: list,
             replacements: np.ndarray | None=None) -> dict:
    """Substitute only a [B,5,2,9] set of start frames at t5,...,25, never target frames."""
    check(images.shape==(len(u),11,2,9) and
          (replacements is None or replacements.shape==(len(u),5,2,9)),
          "Expected exactly the five t5 to t25 initial measurements")
    seq = {k:[] for k in ("geometry","increments","truth","valid","start","initial","teacher")}
    for j in range(5):
        idx = j+1
        past = images[:,idx] if replacements is None else replacements[:,j]
        data = inputs(past,u[:,idx*5-1],u[:,idx*5:idx*5+25],*coeff)
        geometry = np.where(valid(past)[:,None,None],data,0.)
        y,ok = relative(images[:,idx],images[:,idx+1:idx+6])
        delta = np.diff(np.concatenate([z[:,j:j+1],path[:,j]],axis=1),axis=1)
        for key,value in zip(seq,(geometry,delta,y,ok,z[:,j],past,images[:,idx]),strict=True):
            seq[key].append(value)
    return {k:np.stack(v,1).reshape(len(u)*5,*v[0].shape[1:]) for k,v in seq.items()}
