"""Independent reconstruction of the post-projector memory and action-only training reference."""
from __future__ import annotations

import numpy as np
from scipy.special import expit,logsumexp

from analysis import mqr_jepa_observer_reference as cell
from analysis.mqr_jepa_intact_audit import check


def action_fit(z: np.ndarray, commands: np.ndarray) -> np.ndarray:
    """Fit on the variable-length prefix with QR. Unseen future coefficients must be zero."""
    n,t,a = commands.shape
    check(z.shape[:2]==(n,t+1),"Unaligned calibration")
    output = np.zeros((t,t*a+1,z.shape[-1]))
    for j in range(1,t+1):
        d = 1+j*a
        x = np.column_stack((np.ones(n),commands[:,:j].reshape(n,-1)))
        y = z[:,j].astype(float)-z[:,0]
        q,r = np.linalg.qr(np.vstack((x,np.eye(d))),mode="reduced")
        output[j-1,:d] = np.linalg.solve(r,q[:n].T@y)
    return output


def motion(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    n,t,a = u.shape
    predictions = []
    for j in range(t):
        v = u[:,:j+1].reshape(n,-1)
        stop = 1+(j+1)*a
        check(not w[j,stop:].any(),"Noncausal support model")
        predictions.append(w[j,0]+v@w[j,1:stop])
    return np.stack(predictions,axis=1)


def writer(h: np.ndarray, q: np.ndarray, weights: dict, kind: str) -> np.ndarray:
    """Explicit reset, retention and displacement gates, with complex plane products."""
    if kind=="gru":
        return cell.recurrence(h,q,weights,"gru")
    x = q@weights["cell.weight_ih"].T+weights["cell.bias_ih"]
    ctx = q*q if kind=="instant" else h-weights["initial"]
    r = ctx@weights["cell.weight_hh"].T+weights["cell.bias_hh"]
    use,hold,value = np.split(x,3,axis=-1)
    memory,skip,prev = np.split(r,3,axis=-1)
    gates = (1.-expit(hold+skip))*np.tanh(value+expit(use+memory)*prev)
    return h+.5*gates if kind=="sum" else cell.rotate(h,gates,kind=="plane")


def rebuild(current: np.ndarray, commands: np.ndarray, nominal: np.ndarray,
            state: dict, kind: str, method: str) -> tuple:
    """Check each correction under the already submitted prefix. Never use teacher forcing."""
    check(current.shape==nominal.shape and commands.shape[:2]==current.shape[:2] and
          method in ("keep","reset","current","swap","off"),"Invalid sequence")
    n,t,_ = nominal.shape
    if method=="off" or kind=="frozen":
        return nominal.astype(float),None
    velocity,action = 2.*(nominal.astype(float)-current),4.*commands.astype(float)
    if kind=="no_velocity":
        velocity.fill(0.)
    if kind=="no_action":
        action.fill(0.)
    inputs = np.concatenate((current,velocity,action),axis=2)
    if kind=="linear":
        hidden = cell.linear(inputs,state,"bottleneck.0")
        return nominal+cell.linear(hidden,state,"bottleneck.1"),None
    params = {k.removeprefix("recurrent."):v.astype(float) for k,v in state.items()}
    q = np.tanh(cell.linear(inputs,params,"input"))
    origin = np.broadcast_to(params["initial"],q[:,0].shape)
    values = []
    h = origin
    for j in range(t):
        if method=="swap" and j==2 and kind not in ("last","instant"):
            h = origin
            for i in (0,2,1):
                h = writer(h,q[:,i],params,kind)
        else:
            before = origin if kind in ("last","instant") or method=="reset" else h
            h = writer(before,q[:,j],params,kind)
        values.append(h)
    history = np.stack(values,axis=1)
    change = history-origin[:,None]
    if method=="current":
        change.fill(0.)
    features = np.concatenate((q,change),axis=-1)
    return nominal+cell.linear(features,params,"output"),history


def losses(z: np.ndarray, y: np.ndarray, u_reference: np.ndarray,
           acted: np.ndarray, truth: np.ndarray, auxiliary: bool) -> dict:
    """NumPy evaluation of all training terms, with teacher actions restricted to scoring."""
    z,y = z.astype(float),y.astype(float)
    changes = np.diff(np.concatenate((z[:,:1],y),axis=1),axis=1)
    record = dict(roll=float(np.mean((y-z[:,1:])**2)),motion=float(np.mean((changes-np.diff(z,axis=1))**2)),
                  actor=float(np.mean((acted.astype(float)-truth)**2)))
    value = record["roll"]+.5*record["motion"]+record["actor"]
    if auxiliary:
        ranking,spread = [],[]
        for j in range(y.shape[1]):
            a,b = (v-z[:,0]-u_reference[:,j] for v in (y[:,j],z[:,j+1]))
            def unit(x):
                return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-6)
            scores = 10.*unit(a)@unit(b).T
            ranking.append((logsumexp(scores,axis=1)-np.diag(scores)).mean())
            p,q = (np.sqrt(np.var(x,axis=0)+1.e-8) for x in (a,b))
            spread.append(np.sum((p-q)**2)/np.sum(q**2))
        record.update(retrieval=float(np.mean(ranking)),spread=float(np.mean(spread)))
        value += .01*(record["retrieval"]+record["spread"])
    return dict(loss=value,**record)


def deviation(y: np.ndarray, expected: np.ndarray, tol: float, label: str) -> float:
    check(y.shape==expected.shape and np.isfinite(y).all() and np.isfinite(expected).all(),"Invalid "+label)
    peak = float(abs(y-expected).max(initial=0.))
    check(peak<=tol,"Independent "+label+" disagreement "+str(peak))
    return peak
