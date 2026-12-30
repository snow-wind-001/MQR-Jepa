"""Fixed-gallery content comparisons and same-trajectory interventions in a shared coordinate frame."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from analysis import mqr_jepa_predictor_content as prior
from analysis.mqr_jepa_intact_audit import check

NULLS = ("training_mean","keep_start","command_only","shuffled_ring","shuffled_frozen")


def match_commands(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest distinct command prefix, with ties counted before choosing lowest index."""
    n,t,_ = u.shape
    check(n>=2 and t>0 and np.isfinite(u).all(),"Bad command prefixes")
    result,ties = [],[]
    for i in range(1,t+1):
        distance = cdist(u[:,:i].reshape(n,-1),u[:,:i].reshape(n,-1),"sqeuclidean")
        np.fill_diagonal(distance,np.inf)
        result.append(distance.argmin(1))
        least = distance.min(1,keepdims=True)
        ties.append((distance<=least+1.e-12*np.maximum(least,1.)).sum(1)>1)
    return np.stack(result,axis=1),np.stack(ties,axis=1)


def neighbors(u: np.ndarray) -> np.ndarray:
    return match_commands(u)[0]


def assignment(x: np.ndarray, y: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Credit the two-row assignment over the exchanged targets, half credit at a tie."""
    n,t = x.shape[:2]
    check(x.shape==y.shape and ids.shape==(n,t) and np.issubdtype(ids.dtype,np.integer)
          and np.isfinite(x).all() and np.isfinite(y).all() and np.all(ids!=np.arange(n)[:,None])
          and ids.min()>=0 and ids.max()<n,"Unpaired rows")
    columns = np.arange(t)[None]
    left = x-x[ids,columns]
    right = y-y[ids,columns]
    margin = np.sum(left*right,axis=-1)
    return np.where(abs(margin)<=1.e-12,.5,(margin>0.).astype(float))


def nearest(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Independent strict Euclidean check, leaving queries and candidates in the original order."""
    check(x.shape==y.shape and x.ndim==3 and len(x)>1 and np.isfinite(x).all()
          and np.isfinite(y).all(),"Mismatched retrieval gallery")
    result = []
    for a,b in zip(x.transpose(1,0,2),y.transpose(1,0,2),strict=True):
        distances = cdist(a,b,"sqeuclidean")
        own = distances.diagonal().copy()
        np.fill_diagonal(distances,np.inf)
        result.append(own+1.e-12*np.maximum(own,1.) < distances.min(1))
    return np.stack(result,axis=1)


def cosine_hits(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Secondary retrieval in the same geometry as the content loss. A zero query misses."""
    check(x.shape==y.shape and x.ndim==3 and len(x)>1 and
          np.isfinite(x).all() and np.isfinite(y).all(),"Invalid motion coordinates")
    def normalized(z):
        return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1.e-6)
    a,b = (normalized(z.astype(float)).transpose(1,0,2) for z in (x,y))
    similarity = a@b.transpose(0,2,1)
    own = similarity.diagonal(axis1=1,axis2=2).copy()
    idx = np.arange(len(x))
    similarity[:,idx,idx] = -np.inf
    return (own>similarity.max(-1)+1.e-12).T


def content(pred: np.ndarray, z: np.ndarray, motion: np.ndarray, ids: np.ndarray) -> dict:
    """Use the unaltered 192-D coordinates as well as the shared-anchor residual."""
    origin,goal = z[:,0],z[:,1:]
    check(pred.shape==goal.shape==motion.shape,"Wrong fixed targets")
    observations = prior.row_metrics(origin,pred,goal)
    anchor = origin[:,None]+motion
    x,y = pred-anchor,goal-anchor
    measure = prior.retrieval(x,y)[1]
    check(np.array_equal(measure,nearest(x,y)) and
          np.array_equal(observations["across"],nearest(pred,goal)),"Different row matching")
    pair = assignment(x,y,ids)
    observations.update(residual=measure,paired=pair,pair_tie=pair==.5,
                        residual_cosine=cosine_hits(x,y),
                        delta=nearest(pred-origin[:,None],goal-origin[:,None]))
    return observations


def spectral(x: np.ndarray, y: np.ndarray) -> dict:
    """Row centering per lag prevents variance across horizons from inflating spread."""
    def at(j):
        a,b = prior.spectrum(x[:,j]),prior.spectrum(y[:,j])
        return dict(variance=a["rms"]**2,truth=b["rms"]**2,rank=a["rank"],true_rank=b["rank"],
                    ratio=(a["rms"]/b["rms"])**2 if b["rms"]>1.e-10 else None)
    return {str(j+1):at(j) for j in range(x.shape[1])}


def compact(values: dict) -> dict:
    return {k:dict(times=v.mean(0).tolist(),mean=float(v.mean()),early=float(v[:,:4].mean()))
            for k,v in values.items()}


def controls(z: np.ndarray, mean: np.ndarray, motion: np.ndarray, primary: np.ndarray, frozen: np.ndarray) -> dict:
    expected = z[:,1:].shape
    check(mean.shape==expected[1:] and primary.shape==frozen.shape==motion.shape==expected,
          "Misaligned control")
    return dict(training_mean=np.broadcast_to(mean,expected),keep_start=np.broadcast_to(z[:,:1],expected),
                command_only=z[:,:1]+motion,shuffled_ring=np.roll(primary,1,0),
                shuffled_frozen=np.roll(frozen,1,0))


def panel(z: np.ndarray, motion: np.ndarray, ids: np.ndarray, pred: np.ndarray,
          probe: prior.StateProbe, truth: np.ndarray, actor: dict | None) -> tuple:
    rows = content(pred,z,motion,ids)
    rows.update(probe.error(pred,truth))
    if actor is not None:
        check(actor["response"].shape==actor["actor"].shape and actor["response"].shape[1]==4,
              "Bad actor forecast")
        rows.update(actor=np.square(actor["actor"].astype(float)-actor["response"]).mean(2))
    anchor = z[:,:1]+motion
    summary = dict(metrics=compact(rows),visual=spectral(pred,z[:,1:]),
                   residual=spectral(pred-anchor,z[:,1:]-anchor))
    return rows,summary


def comparison(arms: dict, primary: str, other: str) -> dict:
    """The gallery stays fixed. Resampling is over aligned source-level scores only."""
    x,y = arms[primary],arms[other]
    check(x.keys()>=set(("mse","residual")) and y.keys()>=set(("mse","residual")),"Missing endpoints")
    contrasts = {}
    for label in ("mse","temporal","across","residual","residual_cosine","paired","delta",
                  "actor","pusher","object","yaw","speed"):
        if label not in x or label not in y:
            continue
        check(x[label].shape==y[label].shape,"Mismatched query coverage")
        diff = x[label].astype(float)-y[label].astype(float)
        check(diff.shape[:2]==(3,x["mse"].shape[1]) and diff.shape[2]>=4,"Wrong matched shape")
        contrasts[label] = {str(t+1):prior.contrast(diff[:,:,t]) for t in (3,4) if t<diff.shape[2]}
        contrasts[label]["early"] = prior.contrast(diff[:,:,:4].mean(2))
    return contrasts
