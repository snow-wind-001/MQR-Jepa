"""Reconstruct global pose predictions in physical units and match them to patch scores."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_predictor_content import state_axes, contrast
from analysis.mqr_jepa_predictor_probe import independent
from experiments import mqr_jepa_patch_global as run

spatial, fit, stream, sha = run.spatial, run.fit, run.stream, run.sha
OUT = stream.OUT/"global_readout.json"


def labels(raw: np.ndarray) -> np.ndarray:
    """Reverse the sine and cosine columns of the older probe before comparison."""
    return state_axes(raw)[..., [0,1,2,3,5,4,6,7]]


def rebuild(x: np.ndarray, y: np.ndarray, query: dict, saved: dict, kernel: str) -> float:
    check(set(saved) == set(query) == set(run.CONDITIONS), "Missing global predictions")
    predict = independent(x.astype(float),y,kernel)
    worst = 0.
    for name,v in query.items():
        q = saved[name]
        reference = predict(v.astype(float))
        check(q.shape == reference.shape and np.isfinite(q).all() and np.isfinite(reference).all(),
              "Missing global labels or improper predictions")
        worst = max(worst,float(abs(q-reference).max()))
    check(worst < 1.e-6, f"Incompatible probe fit {worst}")
    return worst


def score(predicted: np.ndarray, target: np.ndarray, include_motion: bool) -> tuple[dict, dict]:
    check(predicted.shape == target.shape and predicted.shape[-1] == 8,"Misaligned episode prediction")
    visible = np.ones((*predicted.shape[:2],3),dtype=bool)
    visible[...,2] = np.linalg.norm(predicted[...,4:6],axis=-1)>1.e-12
    y,x = target[...,:6],predicted[...,:6]
    errors = spatial.probe.errors(x,y,visible)
    result = spatial.statistics(errors,visible)
    values = dict(valid=visible,**errors)
    if include_motion:
        motion,delta,found = spatial.motion(x,y,visible)
        result["motion"] = motion
        values.update(motion_valid=found,**{"motion_"+k:v for k,v in delta.items()})
    return result,values


def comparisons(scores: dict, masks: dict) -> dict:
    """Average over each source's images before drawing paired source clusters."""
    groups = {}
    for field in run.FIELDS:
        for kernel in run.KERNELS:
            tag = field+"-"+kernel
            rows = [scores[f"{w}-{tag}"] for w in TRAIN]
            def joined(arm):
                return np.stack([g[arm] for g in rows])
            target = joined("own")
            group = dict(correct_minus_wrong=contrast(target-joined("own_wrong")),
                         shift_minus_original25=contrast(joined("shift25")-joined("original25")))
            for k,v in masks.items():
                group[k+"_minus_global"] = contrast(np.stack(v)-target)
            groups[tag] = group
    return groups


def audit(verify: bool) -> None:
    report = read(run.OUT)
    receipt = spatial.inventory()
    _,_,tokens = stream.upstream.inputs()
    masks = read(spatial.OUT)
    check(report["design"]==run.design() and report["gpu"]==receipt["gpu"]==tokens["gpu"]
          and masks["inputs"]==sha(run.raw.OUT) and masks["labels"]==sha(stream.data.OUT/"score.json")
          and masks["recolored"]==stream.SETTINGS["evaluation"], "Wrong inputs or teacher")
    support,target = [labels(spatial.scoring(k)) for k in ("probe","evaluation")]
    check(report["support"]==digest(support), "Different label ordering")
    groups,rows,spatial_scores = {},{},{}
    for w in TRAIN:
        for rule in run.raw.teacher.RULES:
            tag = "late_"+rule
            fitted = masks["records"][str(w)][tag]
            scores = fit.retrieve(spatial.CACHE/str(w)/(tag+"-errors.npz"),fitted["arrays"])
            for method in ("centroid","offset"):
                hits = scores["own_"+method+"_joint"]
                check(hits.shape==target.shape[:2] and int(hits.sum())==fitted["summary"]["own"][method]["joint"],
                      "Mask score mismatch")
                spatial_scores.setdefault(tag+"_"+method,[]).append(hits.mean(1))
        for field in run.FIELDS:
            x,query = run.features(w,receipt["records"][str(w)],field,tokens)
            for kernel in run.KERNELS:
                tag = f"{w}-{field}-{kernel}"
                saved = fit.retrieve(run.CACHE/(tag+".npz"),report["records"][tag])
                worst = rebuild(x,support,query,saved,kernel)
                detail,raw,rows[tag] = {},{},{}
                for name,values in saved.items():
                    truth = target if name=="own" else target[:,5:6]
                    for i,suffix in enumerate(("","_wrong")):
                        label = name+suffix
                        summary,errors = score(values[:,:,i],truth,name=="own")
                        detail[label] = summary
                        rows[tag][label] = errors["joint"].mean(1)
                        raw.update({label+"_"+key:v for key,v in errors.items()})
                sig = fit.retain(run.CACHE/(tag+"-errors.npz"),raw,verify)
                groups[tag] = dict(summary=detail,arrays=sig,max_error=worst)
                print("Rebuilt global prediction",tag,flush=True)
    check(groups.keys()==report["records"].keys() and report["design"]==run.design(), "Unpaired probe")
    result = dict(source=sha(run.OUT), spatial=sha(spatial.OUT), records=groups,
                  contrasts=comparisons(rows,spatial_scores))
    run.clips.save(OUT,result,verify)
    print("Verified matched global probes",len(groups),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
