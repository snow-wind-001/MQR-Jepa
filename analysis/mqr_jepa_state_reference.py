"""Independent double-precision reconstruction of moving-frame state rotations."""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from analysis.mqr_jepa_intact_audit import check
from analysis.mqr_jepa_object_reference import coords, pair
from analysis.mqr_jepa_observer_reference import linear, recurrence, rotate


def phase(z: np.ndarray) -> np.ndarray:
    length = np.abs(z)
    return np.divide(z,length,out=np.ones_like(z),where=length>1.e-8)


def body(path: np.ndarray, center: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Positions have 32-pixel units, center has 16-pixel units."""
    n = len(path)
    v = pair(path.reshape(n,11,2))
    v[:,:6] -= center[:,None]/2.
    return coords(v * direction[:,None].conj()).reshape(n,22)


def update(weights: dict, kind: str, h: np.ndarray, code: np.ndarray) -> np.ndarray:
    """Direct trigonometrical rotation, independent of the rational torch expression."""
    if kind=="gru":
        return recurrence(h,code,weights,"gru")
    context = h-weights["initial"]
    if kind=="tangent":
        delta = recurrence(context,code,weights,"gru")-context
        radius = np.linalg.norm(h,axis=1,keepdims=True)
        axis = h/np.where(radius==0.,1.,radius)
        v = delta-axis*(delta*axis).sum(1,keepdims=True)
        step = np.linalg.norm(v,axis=1,keepdims=True)
        theta = 2.*np.arctan2(step,2.*radius)
        return h*np.cos(theta)+radius*np.sin(theta)*v/np.where(step==0.,1.,step)
    def affine(x: np.ndarray, name: str) -> tuple:
        mapping = x@weights["cell.weight_"+name].T + weights["cell.bias_"+name]
        return tuple(np.split(mapping,3,axis=-1))
    a,b,c = affine(code,"ih")
    i,j,k = affine(code if kind=="open" else context,"hh")
    projected = np.tanh(code+c+k*expit(a+i))*expit(b+j)
    check(kind in ("ring","plane","open","last","sum"),"Unknown reconstruction")
    return h+.5*projected if kind=="sum" else rotate(h,projected,kind=="plane")


def forward(weights: dict, variant: str, geometry: np.ndarray, difference: np.ndarray,
            method: str="keep") -> tuple:
    """Rebuild [B,5,4] endpoint, hidden vector and input code at each prefix."""
    scope,kind = variant.split("_")
    n = len(geometry)
    check(geometry.shape==(n,5,22) and difference.shape==(n,5,192)
          and scope in ("global","local","path")
          and method in ("keep","swap","current","reset","no_dream"),"Invalid features")
    geometry = geometry.astype(float)
    dz = np.zeros_like(difference) if scope=="path" or method=="no_dream" else difference
    visual = np.tanh(linear(dz.astype(float)/float(weights["rms"]),weights,"image"))
    origin = np.broadcast_to(weights["initial"].astype(float),(n,48))
    h = origin
    center,direction = np.zeros(n,dtype=complex),np.ones(n,dtype=complex)
    poses,states,codes = [],[],[]
    for i in range(5):
        p = geometry[:,i] if scope=="global" else body(geometry[:,i],center,direction)
        layer = linear(np.column_stack([p,visual[:,i]]),weights,"input")
        q = np.tanh(linear(layer*expit(layer),weights,"angle"))
        if method=="swap" and i==2:
            h = origin
            for v in (codes[0],q,codes[1]):
                h = update(weights,kind,h,v)
        else:
            reset = method=="reset" or kind=="last"
            h = update(weights,kind,origin if reset else h,q)
        diff = np.zeros_like(h) if method=="current" else h-origin
        pre = linear(np.column_stack([q,diff]),weights,"read")
        x = linear(pre*expit(pre),weights,"output")
        if scope!="global":
            center = center + direction*pair(x[:,:2])
            direction = phase(direction*phase(1.+pair(x[:,2:])))
            x = np.column_stack([coords(center),coords(direction-1.)])
        poses.append(x)
        states.append(h)
        codes.append(q)
    return tuple(np.stack(data,1) for data in (poses,states,codes))
