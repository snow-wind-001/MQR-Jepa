"""Independent scalar least-squares check, with clustered source-level uncertainty."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_patch_motion as study

OUT,sha = study.OUT,study.sha


def sample(actions: np.ndarray, points: np.ndarray, flags: np.ndarray, method: str) -> tuple:
    """Build each interval individually, without the accelerated cumulative block formula."""
    check(method in study.METHODS, "Unknown fit type")
    rows = []
    for i in range(5,26,5):
        parts = []
        for length in ((25,) if method in ("full","boundary25") else range(5,26,5)):
            j = i+length
            v = flags[:,i//5] & flags[:,j//5]
            y = points[:,j//5]-points[:,i//5]
            inputs = [actions[:,i:j].sum(1)]
            if method in ("boundary","boundary25"):
                inputs.append(actions[:,i-1]-actions[:,j-1])
            if method=="full":
                inputs.extend(actions[:,k] for k in (*range(i-5,i), *range(j-5,j)))
            parts.append((np.stack(inputs,-1),y,v))
        rows.append([np.stack(z,axis=1) for z in zip(*parts,strict=True)])
    return tuple(np.stack(z,axis=1) for z in zip(*rows,strict=True))


def aggregate(pred: np.ndarray, y: np.ndarray, v: np.ndarray) -> tuple:
    check(y.shape==pred.shape==(*v.shape,2) and v.dtype==bool and np.isfinite(pred).all()
          and np.isfinite(y[v]).all(), "Incorrect displacement panel")
    distance = np.linalg.norm(pred-y,axis=-1)
    count = v.sum((1,2))
    keep = count>0
    values = np.where(v,distance,0.).sum((1,2))/count.clip(min=1)
    check(bool(keep.any()), "No usable origin")
    return dict(measured=int(v.sum()), n=int(v.size), sources=int(keep.sum()),
                mean=float(values[keep].mean()),median=float(np.median(values[keep]))),values,keep


def paired(x: np.ndarray, valid: np.ndarray) -> dict:
    val = x[valid]
    check(len(val)>0 and np.isfinite(val).all(),"Empty paired comparison")
    rng = np.random.default_rng(38177)
    draws = val[rng.integers(len(val),size=(10000,len(val)))].mean(1)
    return dict(n=len(val),mean=float(val.mean()),interval=np.quantile(draws,[.025,.975]).tolist())


def audit(verify: bool) -> None:
    book = study.inputs()
    record = read(OUT/"submissions.json")
    check(record["fit"]==sha(OUT/"fit.json") and set(record["rows"])==set(study.METHODS),
          "Missing response estimates")
    raw = study.frozen.retrieve(study.CACHE/"predictions.npz", record["rows"])
    train,held = (study.dataset(p) for p in ("fit","evaluation"))
    reports,details,comparisons,raw_error = {},{},{},{}
    for method in study.METHODS:
        x,y,v = sample(*train,method)
        if method not in ("full","boundary25"):
            check(digest(v)==book["visible"],"Unmatched interval")
        coef = np.linalg.lstsq(x[v].reshape(-1,x.shape[-1]),y[v].ravel(),rcond=None)[0]
        delta = float(abs(coef-np.array(book["coefficients"][method])).max())
        x,y,v = sample(*held,method)
        worst = float(np.max(abs(x@coef-raw[method])))
        check(max(worst,delta)<1.e-8, "Independent numerical disagreement")
        details[method] = dict(coefficients=delta,predictions=worst)
        for k,pred in ((method,raw[method]),("zero",np.zeros_like(y))):
            if k=="zero" and method!="total":
                continue
            reports[k] = {}
            for name,index in (("all",slice(None)),("25",slice(-1,None))):
                data,err,keep = aggregate(pred[:,:,index],y[:,:,index],v[:,:,index])
                reports[k][name] = data
                raw_error[k+name] = err,keep
    for ref,t in (("total","all"),("zero","all"),("full","25"),("total","25")):
        a,ma = raw_error["boundary"+t]
        b,mb = raw_error[ref+t]
        check(np.array_equal(ma,mb),"Different visible episodes")
        comparisons["boundary_minus_"+ref+"_"+t] = paired(a-b,ma)
    for ref in ("boundary","full"):
        a,ma = raw_error["boundary2525"]
        b,mb = raw_error[ref+"25"]
        check(np.array_equal(ma,mb),"Different endpoint coverage")
        comparisons["boundary25_minus_"+ref] = paired(a-b,ma)
    result = dict(fit=record["fit"],inputs=sha(OUT/"submissions.json"),residual=details,
                  displacement=reports,paired=comparisons)
    study.clips.save(OUT/"motion.json",result,verify)
    print("Verified image displacement",len(train[0]),len(held[0]),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
