"""Audit no-search controls using independent resets, native thresholds and observed suffixes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_raw_camera as reference
from analysis import mqr_jepa_raw_feedback as paired
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from experiments import mqr_jepa_marker_control as run

sim,fit,sha,NAMES = run.sim,run.fit,run.sha,run.NAMES
RING, GOAL = NAMES.index("ring"),NAMES.index("goal")
TRACKED = ("ring","goal","plain","scalar")
TIMES = (30,40,50)


def layout(early: dict, cmd: np.ndarray, data: dict, base: dict) -> np.ndarray:
    n = len(cmd)
    hit,t,idx = (data[k] for k in ("success","stop","mapping"))
    active = ~early["success"][:,0]
    check(hit.shape==idx.shape==t.shape==(n,len(NAMES)) and t.dtype==idx.dtype==np.int16
          and hit.dtype==np.bool_ and set(data)==set((*run.FIELDS,"mapping"))
          and np.all((t>25)==active[:,None]) and np.all((t<=50)&(t>=1)&(hit|(t==50)))
          and np.all(np.minimum(t,25)==early["stop"][:,:1])
          and all(np.array_equal(base[k],data[k][:,0]) for k in run.FIELDS)
          and np.all(idx[~active]==-1) and not cmd[~active].any(),"Wrong early stop or altered Direct")
    valid = t[...,None]>=np.arange(26,51)
    check(np.array_equal(cmd[valid],data["sent"][valid]) and
          all(data[k].shape==(n,len(NAMES),*early[k].shape[2:]) and data[k].dtype==early[k].dtype
              and np.isfinite(data[k]).all() and not data[k][~valid].any() for k in run.finish.FIELDS)
          and np.all(data["inner"][valid]>0),"Unexpected command, state or invalid padding")
    for i in np.flatnonzero(active):
        for arm in range(len(NAMES)):
            chosen = next(j for j in range(arm+1)
                          if np.array_equal(cmd[i,j].view(np.uint32),cmd[i,arm].view(np.uint32)))
            check(idx[i,arm]==chosen and all(np.array_equal(data[k][i,arm],data[k][i,chosen])
                  for k in run.FIELDS),"Changed suffix sharing")
    return (idx==np.arange(len(NAMES)))&(idx>0)


def rebuild(env,camera,f,task: str,start: int,origins: list,early: dict,
            cmd: np.ndarray,data: dict,base: dict) -> np.ndarray:
    unique = layout(early,cmd,data,base)
    for i,j in np.argwhere(unique):
        goal = reference.trace.restore(env,f,task,start+int(i),origins[i])
        check(np.array_equal(early["restored"][i],sim.snapshot(env,task)),"Restored a different state")
        for t in range(1,int(data["stop"][i,j])+1):
            actual,arm,step = (early,0,t-1) if t<=25 else (data,j,t-26)
            u = early["sent"][i,0,step] if t<=25 else cmd[i,j,step]
            hit,fields = reference.trace.step(env,task,goal,u)
            check(hit==bool(t==data["stop"][i,j] and data["success"][i,j]) and
                  all(np.array_equal(actual[k][i,arm,step],v) for k,v in fields.items()),
                  "Different physical response")
            if t==25:
                check(np.array_equal(camera._get_pixels()[0]["pixels"],early["frames"][i,0,-1]),
                      "Different feedback measurement")
    return unique


def observed(record: dict, base: dict) -> dict:
    """Score the common, uncorrected Direct suffix only, without assigning zeros to missing labels."""
    live = record["live"]
    valid = base["stop"][:,None]>=np.asarray(TIMES)
    check(not base["frames"][~valid].any() and not valid[~live].any(),"Invalid optical samples")
    mask = np.zeros_like(valid)
    overlap = np.zeros_like(valid)
    values = np.zeros((*valid.shape,len(TRACKED)+1))
    if valid.any():
        tracks = np.zeros((*valid.shape,8))
        tracks[valid] = run.validated.markers(base["frames"][valid])
        ids = [NAMES.index(k)-1 for k in TRACKED]
        for r,i in enumerate(np.flatnonzero(live)):
            if not record["eligible"][r,ids[:2]].all():
                continue
            for j in np.flatnonzero(valid[i]):
                combo = np.vstack((record["tracks"][r],tracks[i,j]))
                if run.validated.visible(combo):
                    pred = np.vstack((record["predicted"][r,ids,j],combo[2,:2]))
                    mask[i,j] = True
                    overlap[i,j] = record["eligible"][r,ids].all()
                    values[i,j] = np.linalg.norm(pred-combo[-1,:2],axis=1)
    return dict(observed=valid,measured=mask,full_overlap=overlap,errors=values)


def dose(cmd: np.ndarray, live: np.ndarray, raw: np.ndarray, limit: float) -> dict:
    """Compare complete intended 25-step shifts separately from physical first-hit prefixes."""
    check(np.isfinite(limit) and limit>0.,"Undefined actuator bound")
    lag = np.full(len(NAMES),.25)
    lag[NAMES.index("plain")] = 0.
    proposed = np.zeros((*cmd.shape[:3],2))
    proposed[live,1:] = raw
    actual = cmd[...,:2].astype(float)-cmd[:,[0],:,:2].astype(float)
    cap = (np.linalg.norm(proposed,axis=-1)>limit).any(2)
    before = proposed.sum(2)-lag[None,:,None]*proposed[:,:,-1]
    after = actual.sum(2)-lag[None,:,None]*actual[:,:,-1]
    return dict(capped=cap,dose_before=before,dose_after=after)


def rows(record: dict, cmd: np.ndarray, data: dict, base: dict, limit: float) -> dict:
    live = record["live"]
    y = data["success"]
    eligible = np.zeros_like(y)
    if live.any():
        eligible[live,1:] = record["eligible"]
    raw = record["uncapped"] if live.any() else np.zeros((0,len(NAMES)-1,25,2))
    common = np.minimum(data["stop"],data["stop"][:,[RING]])
    clip = (data["raw"]!=data["effective"]).any(-1)|data["clipped"].any(-1)
    mutual = ((clip|clip[:,[RING]])&(np.arange(26,51)<=common[:,:,None])).any(2)
    result = dict(success=y,stop=data["stop"],eligible=eligible,live=live,
                  environment_clip=clip.any(2),paired_clip=mutual,**dose(cmd,live,raw,limit),
                  executed=(data["mapping"]==np.arange(len(NAMES)))&(data["mapping"]>0),
                  **observed(record,base))
    for tag,arm in (("direct",0),("ring",RING)):
        ids = np.broadcast_to(np.arange(len(NAMES)),y.shape)
        issued = paired.ref.changed(data,ids,"sent",arm)
        applied = paired.ref.changed(data,ids,"effective",arm)
        chosen = (cmd!=cmd[:,[arm]]).any((2,3))
        check(not np.any(issued&~chosen) and not np.any(applied&~issued)
              and np.all((y==y[:,[arm]])|issued) and not issued[~live].any(),"Unexplained change of outcome")
        result.update({tag+"_plan":chosen,tag+"_sent":issued,tag+"_effective":applied})
    check(not np.any(result["direct_plan"]&~eligible),"Changed declined plan")
    return result


def worker(item: tuple) -> dict:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from stable_worldmodel.wrapper.default import AddPixelsWrapper

    cv2.setNumThreads(1)
    args,index = item
    folder,cache = run.roots(args)
    spec = read(folder/"submitted.json")["batches"]
    scale = np.asarray(sim.inputs(run.inputs.upstream(args))[0]["scale"])
    limit = float(np.sqrt(np.mean(scale[1,:2]**2)))
    result = {}
    with run.finish.native.simulator(args.task) as env, h5py.File(
            run.src.HOME/"datasets"/(TASKS[args.task]+".h5"),"r",swmr=True) as f:
        camera = AddPixelsWrapper(env,pixels_shape=(224,224))
        for key,start,origins,early,cmd,record,base in run.samples(args,index):
            entry = spec[key]
            check(entry["commands"]==digest(cmd) and entry["prefix"]==digest(early["sent"][:,0]),
                  "Altered request")
            data = fit.retrieve(cache/(key+".npz"),entry["arrays"])
            rebuild(env,camera,f,args.task,start,origins,early,cmd,data,base)
            batch = rows(record,cmd,data,base,limit)
            batch.update(origins=np.array(origins,np.int64))
            result[key] = batch
            print("Rebuilt calibrated trajectory",args.task,key,flush=True)
    return result


def coverage(record: dict, i: int) -> dict:
    """Stratify ring-minus-comparator outcomes by eligibility and applied saturation."""
    on = record["eligible"][:,RING]
    other = record["eligible"][:,i] if i else record["live"]
    both = on&other
    clear = both&~record["capped"][:,i]&~record["capped"][:,RING]
    y = record["success"]
    delta = y[:,RING].astype(int)-y[:,i].astype(int)
    results = {}
    for title,mask in (("both",both),("ring_only",on&~other),("other_only",other&~on),
                       ("both_uncapped",clear),("also_no_env_clip",clear&~record["paired_clip"][:,i])):
        results[title] = dict(n=int(mask.sum()),saved=int((delta[mask]>0).sum()),
                              lost=int((delta[mask]<0).sum()))
    pre,post = record["dose_before"],record["dose_after"]
    results["env_limited"] = int(record["environment_clip"][:,i].sum())
    for label,x in (("total_before",pre[:,i]),("total_after",post[:,i]),
                    ("rounding_and_cap",pre[:,i]-post[:,i]),("vs_ring",post[:,i]-post[:,RING])):
        v = np.linalg.norm(x[both],axis=-1)
        results[label] = dict(mean=float(v.mean()),max=float(v.max())) if len(v) else None
    return results


def summarize(record: dict) -> dict:
    y,live,w = record["success"],record["live"],record["weight"]
    table = dict(n=len(w),exposed=int(live.sum()),replayed=int(record["executed"].sum()),
                 before=int((~live).sum()),by_weight=[int((w==t).sum()) for t in TRAIN],
                 controls={},predictions={})
    for i,name in enumerate(NAMES):
        win = y[:,i]
        counts = dict(success=int(win.sum()),after=int(win[live].sum()),
                      controls=int(record["stop"][:,i].sum()),eligible=int(record["eligible"][:,i].sum()),
                      capped=int(record["capped"][:,i].sum()),
                      weights=[int(win[w==t].sum()) for t in TRAIN])
        for key,arm in (("direct",0),("ring",RING)):
            counts["vs_"+key] = dict(saved=int((win&~y[:,arm]).sum()),lost=int((~win&y[:,arm]).sum()),
                                      **{field:int(record[key+"_"+field][:,i].sum())
                                         for field in ("plan","sent","effective")})
        counts["ring_contrasts"] = coverage(record,i)
        table["controls"][name] = counts
    for j,step in enumerate(TIMES):
        use = record["measured"][:,j]
        both = record["full_overlap"][:,j]
        err = record["errors"][both,j]
        common = record["errors"][use,j,:2]
        table["predictions"][str(step)] = dict(observed=int(record["observed"][:,j].sum()),
            measured=int(use.sum()),pixels={name:float(col.mean()) if len(col) else None
                                             for name,col in zip(TRACKED[:2],common.T,strict=True)},
            all_measured=int(both.sum()),all_pixels={name:float(col.mean()) if len(col) else None
                                           for name,col in zip((*TRACKED,"hold"),err.T,strict=True)})
    return table


def statistics(tasks: list[dict], draws: int=10000) -> dict:
    rng = np.random.default_rng(385331)
    names = [k for k in NAMES if k!="ring"]
    bootstrap = np.zeros((draws,len(names)))
    groups = []
    w = np.zeros((3,len(names)),int)
    for t in tasks:
        y = t["success"].astype(int)
        diff = y[:,[RING]]-np.delete(y,RING,axis=1)
        groups.append(diff)
        for j,key in enumerate(TRAIN):
            d = diff[t["weight"]==key]
            check(len(d)==256,"Incomplete control stratum")
            w[j] += d.sum(0)
            for i in range(0,draws,100):
                piece = bootstrap[i:i+100]
                piece += d[rng.integers(len(d),size=(len(piece),len(d)))].sum(1)
    total = np.concatenate(groups)
    check(total.shape==(len(tasks)*768,12),"Incomplete family")
    boot = bootstrap/len(total)
    table = {k:dict(saved=int((x>0).sum()),lost=int((x<0).sum()),net=int(x.sum()),
                    weights=cols.tolist(),mean=float(x.mean()),p=paired.exact(x),
                    interval=np.quantile(b,[.025,.975]).tolist())
             for k,x,cols,b in zip(names,total.T,w.T,boot.T,strict=True)}
    acc = 0.
    for i,k in enumerate(sorted(table,key=lambda k:table[k]["p"])):
        acc = min(1.,max(acc,(len(names)-i)*table[k]["p"]))
        table[k]["holm"] = acc
    return table


def audit(args) -> None:
    folder,cache = run.roots(args)
    spec = run.design(args)
    record = read(folder/"submitted.json")
    source = sha(folder/"submitted.json")
    check(spec==read(folder/"design.json") and record["design"]==sha(folder/"design.json")
          and (args.pilot or read(folder/"submitted.verified.json")==dict(record=source)),
          "Incomplete continuation evidence")
    batches = sim.parallel(args,worker)
    check(record["batches"].keys()==batches.keys()==spec["origins"].keys()
          and spec==run.design(args) and source==sha(folder/"submitted.json"),"Incomplete replays")
    parts = []
    for key,w,sl in run.physical.batches(args.pilot):
        row = batches[key]
        check(np.array_equal(row["origins"],spec["origins"][key]),"Changed row order")
        row["weight"] = np.full(len(row["live"]),w)
        parts.append(row)
    result = paired.combine(parts)
    check(len(set(result["origins"][:,0]))==len(result["weight"])==(16 if args.pilot else 768),
          "Duplicated or missing source")
    arrays = fit.retain(cache/"outcomes.npz",result,args.verify)
    sim.write(folder/"outcomes.json",dict(source=source,summary=summarize(result),arrays=arrays),args.verify)
    print("Verified no-search control results",args.task,len(parts),flush=True)


def aggregate(verify: bool) -> None:
    groups,summaries,receipts = [],{},{}
    for task in TASKS:
        args = argparse.Namespace(task=task,nvidia=False,pilot=0)
        folder,cache = run.roots(args)
        book = read(folder/"outcomes.json")
        receipts[task] = sha(folder/"outcomes.json")
        check(read(folder/"design.json")==run.design(args) and
              read(folder/"submitted.json")["design"]==sha(folder/"design.json")
              and sha(folder/"submitted.json")==book["source"] and
              read(folder/"outcomes.verified.json")==dict(record=receipts[task])
              and read(folder/"submitted.verified.json")==dict(record=book["source"]),"Missing repeated audit")
        data = fit.retrieve(cache/"outcomes.npz",book["arrays"])
        summaries[task] = summarize(data)
        check(len(set(data["origins"][:,0]))==768 and book["summary"]==summaries[task],"Changed statistics")
        groups.append(data)
    stats = statistics(groups)
    advance = (stats["direct"]["net"]>0 and sum(t>0 for t in stats["direct"]["weights"])>=2
               and all(t["controls"]["ring"]["success"]>=t["controls"]["direct"]["success"]
                       for t in summaries.values()))
    sim.write(run.src.OUT/"marker_control.json",dict(receipts=receipts,tasks=summaries,
              total=summarize(paired.combine(groups)),effects=stats,advance=advance),verify)
    print("Verified no-search marker contrasts",flush=True)


if __name__=="__main__":
    if "--task" in sys.argv and sys.argv[sys.argv.index("--task")+1:][:1]==["all"]:
        args = run.inputs.options(__doc__,True)
        aggregate(args.verify)
    else:
        audit(sim.options(__doc__))
