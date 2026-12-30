"""Verify all columns of the learned contact proposal before closed-loop trials."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_fit as training
from analysis import mqr_jepa_object_reference as ref
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from mqr.jepa import contact_path as cp

study = training.study
sha = study.sha
OUT = study.OUT/"gradient.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_object_sensitivity_protocol.md"
METHODS = {**{m:(m,"keep") for m in cp.od.MODES},
           **{"ring_"+k:("ring",k) for k in cp.od.METHODS[1:]}}


def version() -> dict:
    files = (Path(__file__),Path(cp.__file__),PROTOCOL,ROOT/"test_mqr_jepa_contact_path.py",
             ROOT/"test_mqr_jepa_object_gradient.py",training.OUT)
    return {**training.version(),**{str(p.relative_to(ROOT)):sha(p) for p in files}}


def select(x: np.ndarray,n: int=16) -> tuple:
    """Take the first visible window per source. Both ends must be valid."""
    check(x.shape[1:]==(11,2,9) and n>0,"Unexpected history")
    visible = ref.valid(x)
    pairs = visible[:,1:6] & visible[:,6:11]
    eligible = np.flatnonzero(pairs.any(1))[:n]
    check(len(eligible)==n,"Too few fitting sources")
    return eligible,pairs[eligible].argmax(1)+1


def subset(w: int,source: dict) -> tuple:
    x,u,z,p = study.episode_arrays(w,"fit",source,True)
    i,t = select(x)
    pos = t*5
    y = p[i,t-1]
    start = z[i,t-1]
    dz = np.diff(np.concatenate([start[:,None],y],1),axis=1)
    return (x[i,t],x[i,t+5],u[i,pos-1],u[i[:,None],pos[:,None]+np.arange(25)],start,dz)


def columns() -> np.ndarray:
    """Eight perturbations as independent contrast vectors in physical time."""
    p = np.zeros((8,25,2),dtype=float)
    for k in range(8):
        p[k,:20,k%2] = -.25
        p[k,5*(k//2):5*(k//2+1),k%2] += 1.
    return p


def reference(parameters: dict,mode: str,method: str,data: tuple,response: list,
              scale: float,step: float=1.e-5) -> tuple:
    """Numerical derivative via a second implementation using complex arithmetic."""
    initial,goal,previous,nominal,start,dz = data
    valid = ref.valid(initial)&ref.valid(goal)
    y = ref.relative(initial,goal[:,None])[0][:,0]
    pre = previous.astype(float)
    def f(u):
        features = ref.inputs(initial,pre,u,*response)
        return ref.forward(parameters,mode,features,dz,method,start)[0][:,-1]
    value = f(nominal.astype(float))
    grads = []
    for a in columns():
        plus = f(nominal+a*scale*step)
        minus = f(nominal-a*scale*step)
        grads.append((plus-minus)/(2.*step))
    jac = np.stack(grads,axis=2)
    return (np.where(valid[:,None],value,0.),np.where(valid[:,None,None],jac,0.),
            np.where(valid[:,None],y,0.),valid)


def assess(actual: cp.Linearization,expected: tuple,mode: str,method: str,double: bool) -> dict:
    pose,J,target,seen = [a.cpu().numpy() for a in actual]
    check(np.array_equal(seen,expected[-1]) and J.shape==expected[1].shape
          and all(np.isfinite(a).all() for a in (pose,J,target)),"Invalid learned linearization")
    worst = {}
    for key,a,b in zip(("pose","jacobian","target"),(pose,J,target),expected[:3],strict=True):
        d = abs(a-b)
        scaled = float((d/(1.+abs(b))).max(initial=0.))
        worst[key] = dict(absolute=float(d.max(initial=0.)),relative=scaled)
        if double:
            check(scaled<1.e-5,f"Numerical check failed {mode} {method} {key} {scaled}")
    s = np.linalg.svd(J.astype(float),compute_uv=False)
    ranks = (s>1.e-8*(1.+s[:,0:1])).sum(1)
    if double and (method in ("reset","current") or mode.endswith("last")):
        check((ranks<=2).all(),"Endpoint-only model gained early information")
    if mode=="dream":
        check(not J.any(),"Vision-only derivative leak")
    return dict(max_error=worst,ranks=np.bincount(ranks,minlength=5).tolist(),
                singular=s.tolist(),outputs=[digest(a) for a in (pose,J,target,seen)])


def run(verify: bool) -> None:
    gpu = study.fit.bind()
    source = study.tape.inventory()
    book = study.records(gpu)
    check(source["gpu"]==gpu and read(training.OUT)["design"]==training.version(),"Unchecked inputs")
    scale = np.sqrt(np.square(study.tape.old.inputs()[0]["normalization"]["std"]).mean())
    response = study.response()
    result = dict(design=version(),gpu=gpu,scale=float(scale),records={})
    for w in TRAIN:
        rows = result["records"][str(w)] = {}
        data = subset(w,source)
        x = [torch.from_numpy(a).to(study.fit.DEVICE) for a in data]
        for name,(mode,method) in METHODS.items():
            net = study.restore(w,mode,book)
            frozen = study.fit.hashes(net)
            params = study.parameters(w,mode,book)[1]
            expected = reference(params,mode,method,data,[response.slope,response.boundary],scale)
            audit = {}
            for precision in ("float","double"):
                if precision=="double":
                    net = net.double()
                answer = cp.linearize(net,*x,response,scale,method)
                audit[precision] = assess(answer,expected,mode,method,precision=="double")
                check(all(t.grad is None for t in net.parameters()),"Changed model gradients")
            check(study.fit.hashes(net.float())==frozen,"Changed network weights")
            rows[name] = audit
        print("Checked contact path columns",w,len(rows),flush=True)
    check(version()==result["design"],"Changed contact model")
    study.clips.save(OUT,result,verify)
    print("Verified contact derivatives",len(TRAIN),len(METHODS),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args().verify)
