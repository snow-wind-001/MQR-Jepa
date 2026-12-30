"""Reconstruct object forecasts and score movement versus abstention by source."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_reference as ref
from analysis import mqr_jepa_object_fit as training
from analysis import mqr_jepa_patch_measure as spatial
from analysis.mqr_jepa_intact_audit import TRAIN,check,read
from analysis.mqr_jepa_observer_reference import match
from analysis.mqr_jepa_predictor_content import contrast
from experiments import mqr_jepa_object_predictions as run

trained,fit,tape,sha = run.trained,run.fit,run.tape,run.sha
OUT = run.OUT/"scores.json"
VIEWS = ("teacher","decoded")


def replacements(weight: int,checked: dict) -> np.ndarray:
    """Select exactly t5 to t25 from features decoded by the mask auditor."""
    rows = []
    for key in tape.keys("evaluation"):
        code = checked[str(weight)][key]["late_union"]
        features = fit.retrieve(spatial.CACHE/str(weight)/(key+"-late_union.npz"),code)
        rows.append(features["own_features"][:,1:6])
    result = np.concatenate(rows)
    check(result.shape==(371,5,2,9) and np.isfinite(result).all(),"Missing decoded initial frames")
    return result


def reproduce(saved: dict,x: dict,networks: dict,idle: np.ndarray) -> tuple:
    """Recreate all submitted times, including order, no-dream and wrong-source interventions."""
    values,errors = {},{}
    seen = ref.valid(x["initial"])
    check(saved["valid"].dtype==np.bool_ and np.array_equal(saved["valid"],seen),
          "Different initial coverage")
    names = ("pose","states","code")
    check(set(saved)=={"valid"}|{branch+"_"+k for branch in run.BRANCHES for k in names},
          "Unexpected forecast components")
    dz = x["increments"]
    shifted = np.concatenate((dz[-5:],dz[:-5]))
    no_motion = np.diff(np.concatenate([x["start"][:,None],idle.reshape(-1,5,192)],axis=1),axis=1)
    for key,(mode,method) in run.BRANCHES.items():
        difference = shifted if key=="wrong" else no_motion if key=="idle" else dz
        y = ref.forward(networks[mode],mode,x["geometry"],difference,method,x["start"])
        errors[key] = {k:match(a,saved[key+"_"+k],1.e-4) for k,a in zip(names,y,strict=True)}
        values[key] = saved[key+"_pose"].astype(float)
    check(np.array_equal(values["ring"][:,:2],values["ring_swap"][:,:2]),"Swap looked ahead")
    # A no-motion prediction gets precisely the same initial frame as each other predictor.
    values["stationary"] = np.zeros_like(values["ring"])
    return errors,values


def angles(y: np.ndarray) -> np.ndarray:
    return 1.+ref.pair(y[...,2:])


def moving(y: np.ndarray,valid: np.ndarray) -> np.ndarray:
    translation = np.linalg.norm(y[...,:2],axis=-1)*16.
    turn = np.abs(np.angle(angles(y),deg=True))
    return np.any(((translation>4.)|(turn>10.))&valid,axis=1)


def time_retrieval(p: np.ndarray,y: np.ndarray) -> np.ndarray:
    """Strict within-window retrieval. Ties at machine precision do not count."""
    dist = np.square(p[:,:,None]-y[:,None]).sum(3)
    ids = np.arange(p.shape[1])
    diagonal = dist[:,ids,ids].copy()
    dist[:,ids,ids] = np.inf
    return diagonal+1.e-12*np.maximum(1.,diagonal)<dist.min(2)


def evaluate(pred: np.ndarray,y: np.ndarray,stationary: np.ndarray) -> dict:
    check(pred.shape==y.shape==stationary.shape and pred.shape[1:]==(5,4)
          and np.isfinite([pred,y,stationary]).all(),"Bad forecast coordinates")
    mse = np.square(pred-y).mean(-1)
    base = np.square(stationary-y).mean(-1)
    norm = np.abs(angles(pred))
    defined = norm>1.e-12
    angle = abs(np.angle(angles(pred)*angles(y).conj(),deg=True))
    return dict(mse=mse,px=np.linalg.norm(pred[...,:2]-y[...,:2],axis=-1)*16.,
                yaw=np.where(defined,angle,180.),undefined=~defined,radius=abs(norm-1.),
                better=mse+1.e-12<base,tied=abs(mse-base)<=1.e-12,retrieval=time_retrieval(pred,y))


def per_source(scores: np.ndarray,mask: np.ndarray) -> np.ndarray:
    """First average at most five overlapping windows from each physical recording."""
    check(mask.shape==scores.shape and mask.dtype==np.bool_ and scores.ndim==2 and len(scores)%5==0,
          "Expected source-major batches of five")
    n = len(scores)//5
    valid = mask.reshape(n,5,-1)
    counts = valid.sum(1)
    sums = np.where(valid,scores.reshape(n,5,-1),0.).sum(1,dtype=float)
    return np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)


def summary(predictions: dict,truth: np.ndarray,available: np.ndarray) -> tuple:
    """Missing image moments are excluded, and retrieval requires all five real targets."""
    check(available.shape==truth.shape[:2] and available.dtype==np.bool_,"Missing target mask")
    active = moving(truth,available)&available.all(1)
    groups = {"all":available, "moving":available & active[:,None]}
    stats = {}
    rows = {}
    for label,mask in groups.items():
        row = stats[label] = dict(windows=mask.sum(0).tolist(),complete=int(mask.all(1).sum()),methods={})
        per = rows[label] = {}
        for key,estimate in predictions.items():
            metrics = evaluate(estimate,truth,predictions["stationary"])
            fields = row["methods"][key] = {}
            per[key] = {}
            for name,x in metrics.items():
                usable = mask.all(1)[:,None]&mask if name=="retrieval" else mask
                v = per_source(x,usable)
                per[key][name] = v
                fields[name] = [float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else None for a in v.T]
                if name=="undefined":
                    fields["missing_angles"] = (x&usable).sum(0).tolist()
                if name=="mse":
                    row["sources"] = np.isfinite(v).sum(0).tolist()
    return stats,rows


def paired(rows: list) -> dict:
    """Use the intersection of covered sources across all three fitted weights."""
    check(len(rows)==3,"Requires the full weight panel")
    result = {}
    for group in ("all","moving"):
        table = result[group] = {}
        for key in rows[0][group]:
            if key=="ring":
                continue
            record = table[key] = {}
            for q in ("mse","px","yaw","retrieval"):
                d = np.stack([case[group]["ring"][q][:,-1]-case[group][key][q][:,-1] for case in rows])
                usable = np.isfinite(d).all(0)
                record[q] = contrast(d[:,usable]) if usable.any() else None
    return result


def inventory() -> tuple:
    source = tape.inventory()
    book = trained.records(source["gpu"])
    check(read(training.OUT)["design"]==training.version(),"Unchecked learning inputs")
    masks = read(spatial.OUT)
    check(masks["inputs"]==sha(run.decoded.OUT) and set(masks["checked"])==set(map(str,TRAIN)),
          "Incorrect spatial decoding receipts")
    plans = read(run.OUT/"predictions.json")
    check(plans["gpu"]==source["gpu"] and plans["design"]==run.design()
          and set(plans["records"])==set(map(str,TRAIN))
          and all(set(r)==set(VIEWS) for r in plans["records"].values()),"Unpaired object forecasts")
    return source,book,masks,plans


def audit(verify: bool) -> None:
    source,book,masks,plans = inventory()
    result = dict(inputs=sha(run.OUT/"predictions.json"),masks=sha(spatial.OUT),weights={},comparisons={})
    coeff = trained.motion.inputs()["coefficients"]["boundary"]
    sources = {k:[] for k in VIEWS}
    for w in TRAIN:
        networks = {mode:trained.parameters(w,mode,book)[1] for mode in run.od.MODES}
        arrays = trained.episode_arrays(w,"evaluation",source)
        idle = np.concatenate([tape.counterfactual(w,k,source) for k in tape.keys("evaluation")])
        record = result["weights"][str(w)] = {}
        for view in VIEWS:
            images = replacements(w,masks["checked"]) if view=="decoded" else None
            x = ref.assemble(*arrays,coeff,images)
            outputs = fit.retrieve(run.path(w,view),plans["records"][str(w)][view])
            errors,values = reproduce(outputs,x,networks,idle)
            if view=="decoded":
                values = {k:ref.recenter(v,x["initial"],x["teacher"]) for k,v in values.items()}
            visible = outputs["valid"]
            ok = x["valid"]&visible[:,None]
            stats,rows = summary(values,x["truth"],ok)
            sources[view].append(rows)
            # Same inputs and targets also required when substituting only the start frame.
            if view=="teacher":
                teacher = values
                truth = x["truth"]
            else:
                check(np.array_equal(x["truth"],truth), "Decoder changed the supervision")
                stats["teacher_matched"] = summary({"stationary":teacher["stationary"],"ring":teacher["ring"]},
                                                    truth,ok)[0]["all"]
            record[view] = dict(agreement=errors,coverage=dict(total=len(ok),initial=int(visible.sum()),
                                teacher_initial=int(ref.valid(x["teacher"]).sum()),
                                targets=x["valid"].sum(0).tolist(),common=ok.sum(0).tolist()),summary=stats)
            print("Reconstructed object forecasts",w,view,flush=True)
    for view in VIEWS:
        result["comparisons"][view] = paired(sources[view])
    check(inventory()==(source,book,masks,plans),"Changed verification inputs")
    run.clips.save(OUT,result,verify)
    print("Verified object forecast diagnostics",len(TRAIN),len(run.BRANCHES),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
