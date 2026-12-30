"""Check raw continuation commands and recompute their exact native first-hit outcomes."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_secant_completion as alternative
from analysis import mqr_jepa_secant_physics as trace
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_raw_camera as run

sim, sha = run.sim, run.sha


def reconstruct(request: np.ndarray, live: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Decompose chronological Direct controls independently. No corrected-image plan is used."""
    n = len(live)
    x = np.zeros((n,5,5,request.shape[-1]),np.float32)
    u = np.zeros((n,5,25,scale.shape[1]),np.float32)
    if live.any():
        x[live] = alternative.proposals(request[live])
        for j in range(5):
            u[live,j] = alternative.verify.ref.inverse(x[live,j],scale)
    return x,u


def layout(early: dict, controls: np.ndarray, out: dict) -> None:
    win,t = out["success"],out["stop"]
    n = len(early["stop"])
    check(win.shape==t.shape==(n,5) and win.dtype==np.bool_ and t.dtype==np.int16
          and np.all((t>=1)&(t<=50)&(win|(t==50)))
          and np.all((t<=25)==early["success"][:,:1]) and
          np.all(np.minimum(25,t)==early["stop"][:,:1]),"Wrong raw stopping rule")
    active = t[...,None]>=np.arange(26,51)
    check(set(out)==set((*run.finish.FIELDS,"success","stop"))
          and all(out[k].shape==early[k].shape and out[k].dtype==early[k].dtype
                  and np.isfinite(out[k]).all() and not out[k][~active].any() for k in run.finish.FIELDS)
          and np.array_equal(out["sent"][active],controls[active])
          and np.all(out["inner"][active]>0),"Invalid raw trajectory or fabricated action")


def rebuild(env, camera, f, task: str, start: int, origins: list, early: dict, controls: np.ndarray,
            out: dict) -> int:
    layout(early,controls,out)
    selected = np.argwhere(out["stop"]>25)
    for i,j in selected:
        goal = trace.restore(env,f,task,start+int(i),origins[i])
        check(np.array_equal(early["restored"][i],sim.snapshot(env,task)),"Reset mismatch")
        for t in range(1,int(out["stop"][i,j])+1):
            data,arm,step = (early,0,t-1) if t<=25 else (out,j,t-26)
            u = early["sent"][i,0,step] if t<=25 else controls[i,j,step]
            hit,actual = trace.step(env,task,goal,u)
            check(hit==bool(t==out["stop"][i,j] and out["success"][i,j]) and
                  all(np.array_equal(data[k][i,arm,step],v) for k,v in actual.items()),
                  "Physical discrepancy or unobserved first hit")
            if t==25:
                check(np.array_equal(camera._get_pixels()[0]["pixels"],early["frames"][i,0,3]),
                      "Mismatched unmodified observation")
    return len(selected)


def worker(item: tuple) -> dict:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from stable_worldmodel.wrapper.default import AddPixelsWrapper

    cv2.setNumThreads(1)
    args,index = item
    root,cache = run.roots(args)
    committed = read(root/"submitted.json")["batches"]
    records = {}
    with run.finish.native.simulator(args.task) as env, h5py.File(
            run.src.HOME/"datasets"/(TASKS[args.task]+".h5"),"r",swmr=True) as f:
        camera = AddPixelsWrapper(env,pixels_shape=(224,224))
        for key,start,origins,early,model,scale in run.samples(args,index):
            spec = committed[key]
            req,u = reconstruct(model["requests"][:,0],~early["success"][:,0],scale)
            check(spec["requests"]==digest(req) and spec["commands"]==digest(u) and
                  spec["prefix"]==digest(early["sent"][:,0]) and np.array_equal(u[:,0],model["commands"][:,0]),
                  "Missing or wrong camera response")
            with np.load(cache/(key+".npz"),allow_pickle=False) as source:
                output = {k:source[k] for k in source.files}
            check(spec["arrays"]=={k:digest(v) for k,v in output.items()},"Modified raw record")
            count = rebuild(env,camera,f,args.task,start,origins,early,u,output)
            records[key] = dict(n=count,sent=digest(output["sent"]),origins=digest(np.asarray(origins,np.int64)))
            print("Rebuilt unmodified-camera candidates",args.task,key,flush=True)
    return records


def audit(args) -> None:
    root,_ = run.roots(args)
    spec = run.design(args)
    source = sha(root/"submitted.json")
    cfg = read(root/"submitted.json")
    check(cfg["design"]==sha(root/"design.json") and read(root/"design.json")==spec
          and (args.pilot or read(root/"submitted.verified.json")==dict(record=source)),"Unverified raw run")
    results = sim.parallel(args,worker)
    check(results.keys()==cfg["batches"].keys()==spec["origins"].keys() and spec==run.design(args)
          and source==sha(root/"submitted.json"),"Raw panel changed")
    sim.write(root/"audit.json",dict(submitted=source,batches=results),args.verify)
    print("Verified independent raw camera controls",args.task,len(results),flush=True)


if __name__=="__main__":
    audit(sim.options(__doc__))
