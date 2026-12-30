"""Independently reconstruct every bounded UR5 output using full-prefix CPU regressions."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve, solve_triangular

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_recording as legacy
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_compact_recording as trial

old, sha = trial.old,trial.sha


def features(v: np.ndarray, terms: list, mode: str, n: int) -> tuple:
    """Reconstruct time weights with independent real four-dimensional matrices."""
    base = [x for j,x in enumerate(terms) if mode!="no_jepa" or j!=1]
    shared = np.column_stack(base)/np.sqrt(len(base))
    scalars = shared.shape[1]+len(base)
    if mode=="none":
        return {"online":shared},8*scalars
    weights = np.exp2(np.arange(-4,1))[None,:,None,None]
    timed = v*weights
    intervention = {}
    if mode=="ring":
        intervention = dict(swap=legacy.encode(timed,"ring","swap"),
                            reset=legacy.encode(timed,"ring","reset"),
                            reschedule=legacy.encode(v[:,[0,2,1,3,4]]*weights,"ring"))
    if mode in ("last","sum","ema","fifo","flat"):
        h = legacy.encode(v,"ring" if mode=="flat" else mode)
    else:
        h = legacy.encode(timed,mode)
    codes = {"online":h,**intervention}
    state = {k:np.column_stack((np.sqrt(.85)*shared,np.sqrt(.15)*legacy.scale(a,h[:n])))
             for k,a in codes.items()}
    return state,8*(scalars+2*v.shape[2]*3+h.shape[1]+1)


def mapping(features: dict, anchors: np.ndarray) -> dict:
    """Kernel distances are computed by direct squared Euclidean differences."""
    atoms = features["online"][anchors]
    lower = np.linalg.cholesky(legacy.covariance(atoms,atoms)+np.eye(len(anchors))*1.e-6)
    return {k:solve_triangular(lower,legacy.covariance(a,atoms).T,lower=True).T
            for k,a in features.items()}


def rebuild(name: str, coords: dict, target: np.ndarray, ids: np.ndarray, off: np.ndarray,
            n: int, start: int) -> tuple:
    """Re-solve directly from all preceding rows. Do not use incremental update functions."""
    groups = [np.flatnonzero((ids>=i)&(ids<i+4)) for i in range(start,int(ids[-1])+1,4)]
    y = target-off
    center = y[:n].mean(0)
    copies = {name:y}
    if name=="ring":
        copies["wrong"] = y.copy()
        if np.ndim(off):
            copies["wrong_change"] = y.copy()
        for batch in groups:
            count = np.unique(ids[batch],return_counts=True)[1].max()
            source = batch[(np.arange(len(batch))-count)%len(batch)]
            check((ids[batch]!=ids[source]).all(),"Same episode sham update")
            if np.ndim(off):
                copies["wrong"][batch] = target[source]-off[batch]
                copies["wrong_change"][batch] = y[source]
            else:
                copies["wrong"][batch] = target[source]
    x = coords["online"]
    answers = {}
    frozen = None
    for batch in groups:
        k = int(batch[0])
        design = x[:k]
        rhs = np.column_stack([a[:k]-center for a in copies.values()])
        normal = design.T@design+.05*np.eye(design.shape[1])
        coef = solve(normal,design.T@rhs,assume_a="pos")
        weights = dict(zip(copies,np.split(coef,len(copies),axis=1),strict=True))
        if frozen is None:
            frozen = weights[name].copy()
        predictions = {key:x[batch]@w+center for key,w in weights.items()}
        predictions[name+"_fixed"] = x[batch]@frozen+center
        if name=="ring":
            predictions["mean"] = predictions["ring_fixed"]+(y[:k]-center).mean(0)
            for key in ("swap","reset","reschedule"):
                predictions[key] = coords[key][batch]@weights[name]+center
        for key,predicted in predictions.items():
            answers.setdefault(key,[]).append(predicted+(off[batch] if np.ndim(off) else 0.))
    return {k:np.concatenate(v) for k,v in answers.items()},groups


def verify(data: dict, task: str, payload: dict, raw: dict, recorded: dict, start: int) -> dict:
    ids = data["starts"][:,0].astype(int)
    n = int((ids<start).sum())
    v = legacy.events(data,n)
    terms,y,cap = legacy.task_features(data,task,n)
    check(payload["limit"] is None if cap is None else abs(payload["limit"]-cap)<1.e-12, "Wrong threshold")
    roster = {"ring","none","plane","flat","sum","fifo","last","no_error","ema","none_64","ring_64"}
    if task!="policy":
        roster.update(("no_jepa","ring_absolute","none_absolute","flat_absolute","ema_absolute"))
    check(set(recorded)==set(payload["logs"])==roster,"Missing bounded model")
    errors, geometry = {},{}
    for name in sorted(roster):
        size = 64 if name.endswith("_64") else 256
        mode = name.removesuffix("_64").removesuffix("_absolute")
        use_skip = task!="policy" and not name.endswith("_absolute")
        f,chart = features(v,terms,mode,n)
        locations = np.random.default_rng(49031).permutation(n)[:size]
        meta = payload["logs"][name]
        check(np.array_equal(locations,meta["anchors"]) and meta["input_width"]==f["online"].shape[1],
              "Wrong dictionary size, input width or anchors")
        phi = mapping(f,locations)
        gap = float(abs(phi["online"]-recorded[name]).max())
        check(recorded[name].shape==phi["online"].shape and gap<1.e-8,"Changed basis")
        geometry[name] = gap
        offset = data["z"][:,5] if use_skip else 0.
        rebuilt, groups = rebuild(name,phi,y,ids,offset,n,start)
        budget = meta["bytes"]
        learner = 8*(size**2+(1+size)*y.shape[1])
        dictionary = 8*size*(size+meta["input_width"])
        controls = 8*(1+size)*y.shape[1]+(learner*(1+int(use_skip)) if name=="ring" else 0)
        threshold = 8*int(task=="policy")
        peak = max(map(len,groups))
        check(peak<=128,"Unexpected prequential batch size")
        expected = dict(learner=learner,dictionary=dictionary,chart=chart,threshold=threshold,
                        resident=learner+dictionary+chart+threshold, pending_max=8*size*peak,
                        context_max=8*peak*y.shape[1]*int(use_skip),controls=controls,
                        control_pending_max=8*size*peak*(1+int(use_skip))*int(name=="ring"))
        check(expected==budget,"Inconsistent bounded storage")
        for j,(idx,row) in enumerate(zip(groups,meta["rounds"],strict=True)):
            check(row["prefix"]==idx[0] and row["step"]==j and row["rows"]==len(idx)
                  and row["coordinates"]==digest(recorded[name][idx])
                  and row["issued"]=={k:digest(raw[k][idx-n]) for k in rebuilt}, "Changed batch receipt")
            if not j:
                check(all(np.allclose(raw[k][idx-n],raw[name][idx-n],atol=1.e-11,rtol=1.e-11)
                          for k in rebuilt if k not in ("swap","reset","reschedule")), "Cold-start mismatch")
        for k,value in rebuilt.items():
            check(k not in errors and raw[k].shape==value.shape, "Changed output names or shapes")
            errors[k] = float(abs(value-raw[k]).max())
            check(errors[k]<1.e-8, f"Inconsistent bounded readout {k} ({errors[k]})")
    check(set(errors)==set(raw),"Unexpected bounded output")
    return dict(outputs=errors,basis=geometry)


def score(label: str, parts: dict, parent: dict, records: dict, cache: Path, pilot: bool) -> dict:
    data = {k:np.concatenate([parts[s][k] for s in ("support","validation","test") if s in parts]).astype(float)
            for k in ("z","raw","one_step","context","starts")}
    start,stop = (72,80) if pilot else (80,136)
    n = int((data["starts"][:,0]<start).sum())
    check(len(data["starts"])==(558 if pilot else 909)
          and (pilot or n==558) and np.array_equal(np.unique(data["starts"][:,0]),np.arange(stop))
          and np.array_equal(np.lexsort(data["starts"].T[::-1]),np.arange(len(data["starts"]))),
          "Bad recorded split order")
    ids = data["starts"][n:,0].astype(int)
    z = data["z"][n:]
    base = {}
    if not pilot:
        base = legacy.visual_baselines(data)
        base["policy"] = dict(zero=np.zeros((len(z),50)),**legacy.past(label,parts,parent))
    details = {}
    for task in old.HEADS:
        record = records[task]
        raw = old.prior.fit.retrieve(cache/f"{label}-{task}.npz",record["arrays"])
        phi = old.prior.fit.retrieve(cache/f"{label}-{task}-phi.npz",record["coordinates"])
        errors = verify(data,task,record,raw,phi,start)
        if not pilot:
            previous = read(old.OUT/"submitted.json")["cells"][label][task]["arrays"]
            full = old.prior.fit.retrieve(old.CACHE/f"{label}-{task}.npz",previous)
            methods = {**base[task],**raw,**{"unbounded_"+m:full[m] for m in ("ring","none","ema")}}
            truth = data["raw"][n:,25:].reshape(len(z),50) if task=="policy" else z[:,6+2*legacy.FORECASTS.index(task)]
            results = {k:legacy.metrics(x,truth,z,ids,task) for k,x in methods.items()}
            spectra = {k:{group:legacy.spread(x,truth,z,lo,hi,ids,task)
                          for group,(lo,hi) in legacy.GROUPS.items()} for k,x in methods.items()}
            details[task] = dict(error=errors,rows=results,spectra=spectra)
        print("Rebuilt bounded recording",label,task,flush=True)
    return dict(episodes=np.unique(ids).tolist(),counts=np.unique(ids,return_counts=True)[1].tolist(),tasks=details)


def pool(panels: list, task: str) -> dict:
    """Do not infer content retention or structure just from lower forecast MSE."""
    stats = legacy.pool(panels,task)
    values = stats["groups"]["stream"]
    primary = values["ring"]
    criteria = stats["criteria"]
    criteria["pair_preserved"] = primary["pair"]>=values["ring_fixed"]["pair"]
    criteria["content"] = criteria["content"] and criteria["pair_preserved"]
    criteria["order_and_structure"] = (criteria["alternatives"] and criteria["content"]
                                       and primary["mse"]<values["reschedule"]["mse"])
    criteria["history_error_helped"] = primary["mse"]<values["no_error"]["mse"]
    if task!="policy":
        criteria["joint_prediction_helped"] = primary["mse"]<values["no_jepa"]["mse"]
    return stats


def audit(pilot: bool, verify_only: bool) -> None:
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    root,cache = (trial.CACHE/"pilot",trial.CACHE/"pilot") if pilot else (trial.OUT,trial.CACHE/"native")
    spec = trial.design(gpu)
    receipt = sha(root/"submitted.json")
    if not pilot:
        check(read(root/"submitted.verified.json")==dict(record=receipt),"Missing second submission")
    record = read(root/"submitted.json")
    check(record["pilot"]==pilot and record["design"]==sha(root/"design.json")
          and spec==read(root/"design.json"),"Changed configuration")
    sources,parent = trial.inventory(pilot)
    panels = {}
    # Reproduce the original camera-major reduction order for bitwise comparison.
    for view in old.prior.VIEWS:
        for w in TRAIN:
            label = f"{view}-s{w}"
            parts = old.prior.load(gpu,view,w,sources)
            panels[label] = score(label,parts,parent[label],record["cells"][label],cache,pilot)
            if pilot:
                check(set(record["cells"])=={label},"Unexpected pilot groups")
                print("Verified pilot bounded heads",label,flush=True)
                return
    check(panels.keys()==record["cells"].keys() and len(panels)==6 and
          all(p["episodes"]==list(range(80,136)) and p["counts"]==panels["image-s0"]["counts"]
              for p in panels.values()),"Unpaired UR5 slots")
    summary = {}
    previous = read(old.OUT/"scores.json")
    for view in ("both",*old.prior.VIEWS):
        values = [p for k,p in panels.items() if view=="both" or k.startswith(view+"-")]
        summary[view] = {}
        for task in old.HEADS:
            value = pool(values,task)
            for m in ("ring","none","ema"):
                check(value["groups"]["stream"]["unbounded_"+m]==
                      previous["summary"][view][task]["groups"]["stream"][m],
                      "The full-memory control changed")
            summary[view][task] = value
    check(spec==trial.design(gpu) and sha(root/"submitted.json")==receipt,"Study changed")
    output = root/"scores.json"
    trial.save(output,dict(submitted=receipt,panels=panels,summary=summary),verify_only)
    if verify_only:
        trial.save(output.with_suffix(".verified.json"),dict(record=sha(output)),False)
    print("Verified bounded heads",len(panels),flush=True)


if __name__=="__main__":
    args = trial.options()
    audit(args.pilot,args.verify)
