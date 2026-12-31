"""Factor and reconstruct the direct effect of orthogonal transport on 25-step commands."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_transport as prior
from analysis.mqr_jepa_intact_audit import TRAIN, check, read

run,sha,old = prior.run,prior.sha,prior.old
OUT = run.OUT/"effect.json"


def verified(path: Path) -> dict:
    check(read(path.with_suffix(".verified.json"))==dict(record=sha(path)), "Incomplete transport replay")
    return read(path)


def split(x: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Separate 25 actions along the width-50 axis. Rows are paired in time."""
    check(x.ndim==3 and x.shape[1]==50 and np.isfinite(x).all(), "Expected [B,50,D]")
    z = x.reshape(len(x),25,2,-1)
    mean = np.broadcast_to(z.mean(1,keepdims=True),z.shape).reshape(x.shape)
    return mean,x-mean


def apply(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.einsum("nij,nj->ni",a,x)


def effect(span: np.ndarray, rotations: np.ndarray, weight: np.ndarray, means: np.ndarray,
           commands: np.ndarray, displacement: np.ndarray) -> tuple:
    """Use H rather than forming per-window [50,D] responses."""
    n,d,r = span.shape
    check(r<=10 and rotations.shape==(n,r,r) and weight.shape==(50,d) and
          means.shape==(n,50+d) and commands.shape==(n,50) and displacement.shape==(n,d),
          "Wrong response dimensions")
    axes = span.swapaxes(1,2)
    local = rotations-np.eye(r)
    h = (weight@span)@local.swapaxes(1,2)
    _,centered = split(h)
    _,w_time = split(weight[None])
    du = apply(h,apply(axes,displacement))
    common,variable = split(commands[:,:,None])
    intercept = means[:,50:]-means[:,:50]@weight
    dc = apply(span,apply(local,apply(axes,intercept)))
    components = [apply(span,apply(h.swapaxes(1,2),x[...,0])) for x in (common,variable)]
    dv = dc+components[0]+components[1]
    check(abs(np.sum(h*centered,axis=(1,2))-np.sum(centered**2,axis=(1,2))).max()<1.e-9,
          "Command projection not orthogonal")
    a,b = split(du[:,:,None])
    metrics = dict(h2=np.sum(h*h,axis=(1,2)),ht2=np.sum(centered**2,axis=(1,2)),
                   w2=np.full(n,np.sum(weight**2)),wt2=np.full(n,np.sum(w_time**2)),
                   rank=np.linalg.matrix_rank(h,tol=1.e-10),time_rank=np.linalg.matrix_rank(centered,tol=1.e-10),
                   p2=np.sum(du**2,axis=1),p_constant=np.sum(a*a,axis=(1,2)),p_time=np.sum(b*b,axis=(1,2)),
                   f2=np.sum(dv**2,axis=1),f_bias=np.sum(dc*dc,axis=1),
                   f_constant=np.sum(components[0]**2,axis=1),f_time=np.sum(components[1]**2,axis=1),
                   y2=np.sum(displacement**2,axis=1),u2=np.sum(commands**2,axis=1))
    return du,dv,metrics


def fractions(rows: dict) -> dict:
    def ratio(a,b):
        return float(rows[a]/rows[b]) if rows[b]>1.e-20 else None
    return dict(w_time=ratio("wt2","w2"),h_time=ratio("ht2","h2"),p_time=ratio("p_time","p2"),
                p_motion=ratio("p2","u2"),f_motion=ratio("f2","y2"),f_time_motion=ratio("f_time","y2"),
                f_bias_motion=ratio("f_bias","y2"),f_constant_motion=ratio("f_constant","y2"))


def panel(gpu: str, files: dict, book: dict, key: str) -> dict:
    view,w = key.rsplit("-s",1)
    parts = old.prior.load(gpu,view,int(w),files)
    data = {k:np.concatenate([parts[p][k] for p in ("support","validation","test")])
            for k in ("starts","raw","one_step","z")}
    for k in ("raw","one_step","z"):
        data[k] = data[k].astype(float)
    ids = data["starts"][:,0]
    n = int((ids<80).sum())
    x,u,actual,aligned,span,maps,now,info = prior.inputs(data,n)
    su,sy = info["scales"][:2]
    check(n==558 and len(ids)==909, "Unmatched recordings")
    a = {k:old.prior.fit.retrieve(run.CACHE/"native"/(key+"-"+k+".npz"),v)
         for k,v in book["cells"][key]["files"].items()}
    errors = {"policy":0., "f25":0.}
    logs = {}
    for i in range(80,136,4):
        ix = np.flatnonzero((ids>=i)&(ids<i+4))
        l = ix[0]
        (mean,matrix,_),_,_ = prior.solve_prefix(x[:l],u[:l],aligned["ring"][:l])
        du,dv,measure = effect(span[ix],maps["ring"][ix],matrix,x[ix]@mean,actual[ix],
                               (data["z"][ix,10]-now[ix])/sy)
        for k,value in (("policy",du*su),("f25",dv*sy)):
            diff = a[k]["ring"][ix-n]-a[k]["off"][ix-n]
            errors[k] = max(errors[k],prior.baseline.match(diff,value,"Bad transport effect "+k))
        for k,values in measure.items():
            logs.setdefault(k,[]).extend(values.tolist())
    check(all(len(row)==351 and np.isfinite(row).all() for row in logs.values()) and
          max(logs["rank"])<=10 and max(logs["time_rank"])<=10 and
          np.allclose(logs["p2"],np.add(logs["p_constant"],logs["p_time"]),atol=1.e-10,rtol=0.),
          "Unverified rank or action contribution")
    episodes = {k:[float(np.array(v)[ids[n:]==i].mean()) for i in range(80,136)] for k,v in logs.items()}
    return dict(errors=errors,windows=logs,episodes=episodes,starts=data["starts"][n:].tolist())


def audit(verify: bool) -> None:
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    config = run.design(gpu)
    book = verified(run.OUT/"submitted.json")
    scores = verified(run.OUT/"scores.json")
    check(config==read(run.OUT/"design.json") and scores["submitted"]==sha(run.OUT/"submitted.json")
          and book["pilot"]==0 and len(book["cells"])==6, "Incomplete reference")
    files,_ = run.earlier.prior.prior.ep.previous.inventory(False)
    panels = {}
    for view in old.prior.VIEWS:
        for w in TRAIN:
            key = f"{view}-s{w}"
            panels[key] = panel(gpu,files,book,key)
            print("Rebuilt command subspace",key,flush=True)
    summary = {}
    for name in ("both",*old.prior.VIEWS):
        rows = [v["episodes"] for k,v in panels.items() if name=="both" or k.startswith(name+"-")]
        means = {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
        summary[name] = dict(means=means,fractions=fractions(means))
    check(run.design(gpu)==config and book==verified(run.OUT/"submitted.json") and
          scores==verified(run.OUT/"scores.json"), "Changed parent")
    code = {str(p.relative_to(ROOT)):sha(p) for p in
            (Path(__file__),ROOT/"analysis/mqr_jepa_transport_effect_protocol.md",
             ROOT/"test_mqr_jepa_transport_effect.py")}
    run.save(OUT,dict(code=code,source=sha(run.OUT/"scores.json"),panels=panels,summary=summary),verify)
    if verify:
        run.save(OUT.with_suffix(".verified.json"),dict(record=sha(OUT)),False)
    print("Verified command contribution",len(panels),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    audit(parser.parse_args().verify)
