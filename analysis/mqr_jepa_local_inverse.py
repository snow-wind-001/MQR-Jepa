"""Independently reconstruct episode-local fits with full time projectors and replay physics."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_late_control as late
from analysis import mqr_jepa_temporal_planes as geometry
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_local_inverse as plans
from experiments import mqr_jepa_pusht_arrivals as frames

OUTPUT = frames.OUT/"local_inverse_control.json"


def options(x: np.ndarray, a: np.ndarray, scale: float) -> dict:
    """Rebuild all equal-rank variants with rank determined only by the main ring."""
    p = geometry.options(x,a,scale)
    ranks = np.rint(np.trace(p["adaptive"],axis1=1,axis2=2)).astype(int)
    joint = np.concatenate((x/np.sqrt(x.shape[2]), a/(5.*np.sqrt(2.)*scale)),2)
    ix = np.arange(len(a))
    total = np.maximum(np.linalg.norm(a,axis=(1,2)),1.e-30)
    for mode in ("sum","swap","endpoint","recurrent"):
        h = geometry.extend(np.zeros_like(p["full"]),geometry.first(joint,mode))
        candidates = [h]
        for _ in range(2):
            r = a-h@a
            i = np.linalg.norm(r,axis=1).argmax(1)
            v = (geometry.first(joint-h@joint,"ring") if mode=="recurrent"
                 else r[ix,:,i]/total[:,None])
            h = geometry.extend(h,v)
            candidates.append(h)
        p[mode] = np.stack(candidates)[ranks-1,ix]
    return p


def predict(x: np.ndarray, y: np.ndarray, query: np.ndarray, penalty: np.ndarray) -> np.ndarray:
    """SVD shrinkage without forming the runtime normal equations."""
    u,s,v = np.linalg.svd(x,full_matrices=False)
    coef = ((v@query[:,:,None])[:,:,0]*s)/(s*s+penalty[:,None])
    return ((u@coef[:,:,None]).transpose(0,2,1)@y)[:,0]


def reconstruct(key: str, record: dict, meta: dict) -> dict:
    data = plans.history.source(key,meta)
    slots, commands = plans.history.old.before(key,data,meta)
    table = plans.load(key,record["arrays"])
    check(np.array_equal(slots,table["slots"]),"Reordered slots")
    idx = np.column_stack((slots,np.arange(len(slots))+100))
    z = data["start"][idx].astype(float)
    future = data["path"][idx].astype(float)
    q = data["goal"][100:].astype(float)-z[:,1]
    h = z[:,1:]-z[:,:1]
    x = np.diff(np.concatenate((z[:,:,None],future),2),axis=2)
    y = commands[idx].astype(float).reshape(len(z),2,5,5,2).sum(3)
    base = commands[100:].astype(float)
    c = base.sum(1)
    truth = commands[slots].astype(float).sum(1,keepdims=True)
    scale = np.sqrt(np.mean(np.square(meta["scaler"][1])))
    p = options(x.reshape(-1,5,x.shape[-1]),y.reshape(-1,5,2),scale)
    reg = .01*np.maximum(np.mean(np.sum(x*x,3),(1,2)),1.e-12)
    check(np.allclose(reg,table["ridge"],rtol=1.e-12,atol=1.e-14),"Wrong shared penalty")
    delta = 0.
    clip = {}
    for i,name in enumerate(plans.ARMS):
        projection = p[name if name in p else "adaptive"].reshape(-1,2,5,5)
        rank = np.rint(np.trace(projection,axis1=2,axis2=3)).astype(int)
        if name in ("frozen","stop","double","dampen","measured"):
            rank *= 0
            if name=="measured":
                adjustment = predict(h,truth,q,.01*np.maximum((h*h).sum((1,2)),1.e-12))-c
            else:
                adjustment = {"frozen":0.,"stop":-1.,"double":1.,"dampen":-.5}[name]*c
        else:
            a = projection@(y[:,:,::-1] if name=="unpaired" else y)
            state = projection@x
            ridge = reg*(10. if name=="strong_ridge" else 1.)
            if name in ("first","second"):
                j = int(name=="second")
                rank[:,1-j] = 0
                ridge = .01*np.maximum(np.mean((x[:,j]**2).sum(2),1),1.e-12)
                state,a = state[:,j],a[:,j]
            else:
                state,a = state.reshape(len(z),10,-1),a.reshape(len(z),10,2)
            if name not in ("second","imagined"):
                state,a = np.concatenate((state,h),1),np.concatenate((a,truth),1)
            if name=="residual":
                adjustment = predict(state,a,q+z[:,1]-future[:,1,-1],ridge)
            else:
                adjustment = predict(state,a,q,ridge)-c
                if name=="opposite":
                    adjustment *= -1
                if name=="half":
                    adjustment *= .5
        check(np.array_equal(rank,table["rank"][i]),"Projection rank drift "+name)
        size = np.linalg.norm(adjustment,axis=1,keepdims=True)
        expect = base.copy()
        expect[:,10:] += (adjustment/np.maximum(15.,size/scale))[:,None]
        err = np.max(np.abs(expect.astype(np.float32).astype(float)-table["physical"][i]))
        residual = np.max(np.abs(adjustment-table["requested"][i]))
        delta = max(delta,err,residual)
        check(err < 1.e-5 and residual < 1.e-6, f"Changed inverse {key} {name} {err} {residual}")
        clip[name] = int((size>15.*scale).sum())
    return dict(max_error=float(delta),clipped=clip,panel=meta["panel"],survivors=len(z),
                total_rank=table["rank"].sum((1,2)).tolist())


def run(workers: int, verify: bool) -> None:
    record = read(plans.OUTPUT)
    inputs, parent = plans.records.inputs()
    check(record["code"]==plans.versions() and record["parent"]==parent, "Unverified plan")
    reconstructed = {k:reconstruct(k,v,inputs[k]) for k,v in record["panels"].items()}
    print("Reconstructed",len(reconstructed),flush=True)
    first = {m:(51 if m=="frozen" else 36) for m in plans.ARMS}
    result = late.replay(plans,first,("frozen","adaptive","full","action_two","stop"),workers)
    result.update(audit=reconstructed,code=plans.e1.sha256_file(Path(__file__)),
                  parent=plans.e1.sha256_file(plans.OUTPUT))
    frames.save(OUTPUT,result,verify)
    print("Verified local physical plans",len(result["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    run(args.workers,args.verify)
