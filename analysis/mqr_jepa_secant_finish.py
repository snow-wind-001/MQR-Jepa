"""Rebuild every active 50-command path and independently verify the first terminal event."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_secant_physics as trace
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_secant_finish as run

sha, sim = run.sha, run.sim
FIRST = (0,1,2,3,4,0,0,0,0,0)
SAMPLES = (30,40,50)
FIELDS = ("inner","sent","position","raw","effective","clipped")


def layout(first: dict, u: np.ndarray, data: dict) -> np.ndarray:
    """Verify time, eligibility, source, and exact replay of any identical full requests."""
    check(set(data)==set((*FIELDS,"success","stop","active","present","frames","replay")),
          "Inconsistent execution record")
    n = len(u)
    alive = ~first["success"][:,FIRST]
    win, stop, replay = (data[k] for k in ("success","stop","replay"))
    check(win.dtype==np.bool_ and stop.dtype==np.int16 and replay.dtype==np.int8
          and win.shape==stop.shape==replay.shape==(n,10) and data["active"].dtype==np.bool_
          and np.array_equal(alive,data["active"]) and np.array_equal(~alive,stop<=25)
          and np.all(win[~alive]) and np.array_equal(stop[~alive],first["stop"][:,FIRST][~alive])
          and np.all((stop>=1)&(stop<=50)&(win|(stop==50))),"Ineligible prefix or invalid stopping")
    keep = stop[...,None] >= np.arange(26,51)
    observed = stop[...,None] >= np.asarray(SAMPLES)
    check(u.dtype==data["sent"].dtype==np.float32 and u.shape==data["sent"].shape==(n,10,25,u.shape[-1])
          and not u[~alive].any() and np.array_equal(u[keep],data["sent"][keep])
          and all(v.dtype==first[k].dtype and v.shape==(n,10,*first[k].shape[2:]) and not v[~keep].any()
                  for k in FIELDS for v in (data[k],))
          and np.all(data["inner"][keep]>0) and all(np.isfinite(x).all() for x in data.values()),
          "Unrequested actions, wrong native fields or post-hit data")
    check(data["frames"].shape==(n,10,3,224,224,3) and data["frames"].dtype==np.uint8
          and data["present"].dtype==np.bool_ and np.array_equal(data["present"],observed)
          and not data["frames"][~observed].any(), "Missing or invented image times")
    check(np.all(replay[~alive]==-1),"Inactive replay")
    for i,a in zip(*np.where(alive)):
        prefix = first["sent"][i,FIRST[a]].view(np.uint32)
        representative = next(j for j in range(a+1) if alive[i,j]
                              and np.array_equal(first["sent"][i,FIRST[j]].view(np.uint32),prefix)
                              and np.array_equal(u[i,j].view(np.uint32),u[i,a].view(np.uint32)))
        check(replay[i,a]==representative and all(np.array_equal(v[i,a],v[i,representative])
              for v in data.values()),"Invalid materialized replay")
    return replay == np.arange(10)


def rebuild(env, camera, f, task: str, starts: list, offset: int, first: dict, u: np.ndarray,
            data: dict) -> int:
    """Recompute rewards from the task geometry and check each effective actuator value."""
    unique = layout(first,u,data)
    for i,a in zip(*np.where(unique)):
        j = FIRST[a]
        goal = trace.restore(env,f,task,offset+int(i),starts[i])
        check(np.array_equal(first["restored"][i],sim.snapshot(env,task)),"Integration state changed")
        for t in range(1,int(data["stop"][i,a])+1):
            item, branch, at = (first,j,t-1) if t<=25 else (data,a,t-26)
            cmd = first["sent"][i,j,at] if t<=25 else u[i,a,at]
            won, values = trace.step(env,task,goal,cmd)
            check(won==bool(t==data["stop"][i,a] and data["success"][i,a]),
                  "Continuation did not stop at first hit")
            for key,value in values.items():
                check(np.array_equal(value,item[key][i,branch,at]),"Physical replay changed "+key)
            if t==25 or t in SAMPLES:
                frame = item["frames"][i,branch,3 if t==25 else SAMPLES.index(t)]
                check(np.array_equal(camera._get_pixels()[0]["pixels"],frame),"Wrong achieved frame")
    return int(unique.sum())


def worker(item: tuple) -> dict:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from stable_worldmodel.wrapper.default import AddPixelsWrapper

    cv2.setNumThreads(1)
    args, worker = item
    root, cache = run.roots(args)
    receipts = read(root/"submitted.json")["batches"]
    result = {}
    with run.native.simulator(args.task) as env, h5py.File(
            run.src.HOME/"datasets"/(TASKS[args.task]+".h5"),"r",swmr=True) as f:
        camera = AddPixelsWrapper(env,pixels_shape=(224,224))
        for key,offset,starts,first,commands in run.batches(args,worker):
            receipt = receipts[key]
            check(receipt["prefix"]==digest(first["sent"]) and receipt["commands"]==digest(commands),
                  "Continuation plan mismatch")
            with np.load(cache/(key+".npz"),allow_pickle=False) as src:
                data = {k:src[k] for k in src.files}
            check(receipt["arrays"]=={k:digest(v) for k,v in data.items()},"Unsigned execution")
            count = rebuild(env,camera,f,args.task,starts,offset,first,commands,data)
            result[key] = dict(replays=count,source=digest(np.asarray(starts,np.int64)),
                               sent=digest(data["sent"]),frames=digest(data["frames"]))
            print("Rebuilt continuation",args.task,key,flush=True)
    return result


def audit(args) -> None:
    root,_ = run.roots(args)
    path = root/"submitted.json"
    signature = sha(path)
    cfg = run.design(args)
    check(read(root/"design.json")==cfg and read(path)["design"]==sha(root/"design.json")
          and (args.pilot or read(root/"submitted.verified.json")==dict(record=signature)),
          "Missing continuation run")
    records = sim.parallel(args,worker)
    check(records.keys()==cfg["weights"].keys()==read(path)["batches"].keys()
          and signature==sha(path) and cfg==run.design(args),"Different physical subjects")
    sim.write(root/"audit.json",dict(submitted=signature,batches=records),args.verify)
    print("Verified independent continuation",args.task,len(records),flush=True)


if __name__=="__main__":
    audit(sim.options(__doc__))
