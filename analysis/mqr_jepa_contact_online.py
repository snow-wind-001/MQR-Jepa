"""Audit every forecast before updating from the next observed consequence of its own B path."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_contact_reference as reference
from analysis import mqr_jepa_object_content as content
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_contact_online as study

OUT = study.OUT/"scores.json"
fit,sha = study.fit,study.sha
EXTRA = ("double_masked","double_swapped","grow_masked","grow_swapped")


def variables(key: str, case: dict, archive, params: dict, coeff: list, signature: str) -> tuple:
    first = fit.retrieve(study.old.CACHE/key/"initial.npz",case["first"])
    previous = study.pilot.past(archive,case["origins"],case["call"]["issued"])
    issued = first["plan_b"]
    check(digest(issued)==signature and np.array_equal(issued[:,20:],first["nominal"][:,20:]),
          "Mismatched physical proposal")
    current = first["cls_late"]
    x = reference.variables(params,current,previous,issued,first["start"],first["path"],coeff)
    received = fit.retrieve(study.old.CACHE/key/"after_b.npz",case["groups"]["b"]["arrays"])
    actual = fit.retrieve(study.old.CACHE/key/"object.npz",case["arms"]["object"])
    slots = np.flatnonzero(actual["stops"]>25)
    check(np.array_equal(slots,received["slots"]) and digest(actual["sent"][slots,:25])==digest(issued[slots]),
          "Censored history misread")
    y,valid = reference.labels(current,slots,received["cls_late"])
    return x,y,valid


def check_cell(key: str, entry: dict, x: dict, y: np.ndarray, valid: np.ndarray, streams: dict) -> tuple:
    before = fit.retrieve(study.CACHE/key/"before.npz",entry["before"])
    after = fit.retrieve(study.CACHE/key/"after.npz",entry["after"])
    check(np.array_equal(valid,after["valid"]) and set(entry["rows"])==set(streams),"Different training rows")
    gap = reference.close(after["y"],y)
    for name in ("q","history","initial","pose","gru"):
        gap = max(gap,reference.close(before.pop(name),x[name]))
    result = {}
    for arm,s in streams.items():
        # Some names contain underscores. Only accept explicit suffixes.
        items = {name:before.pop(arm+"_"+name) for name in
                 ("forecast","base","second","shadow","masked","swapped") if arm+"_"+name in before}
        log = entry["rows"][arm]
        gap = max(gap,s.step(x,y,valid,log,items))
        result[arm] = items["forecast"]
        for k in ("masked","swapped"):
            if k in items:
                result[arm+"_"+k] = items[k]
    check(not before and set(result)==set(streams)|set(EXTRA),"Missing intervention")
    check(np.array_equal(result["frozen"],x["pose"]) or
          np.allclose(result["frozen"],x["pose"],rtol=0.,atol=1.e-10),"Baseline changed")
    for arm in ("plane","normalized"):
        reference.close(result[arm],result["single"])
    return gap,result


def metrics(actual: np.ndarray, forecasts: dict, geometry: np.ndarray) -> dict:
    """Within-stream retrieval at the same delay. The reference path never enters the readout."""
    check(len(actual)>=2 and len(geometry)==len(actual),"No observed trajectories")
    peers = content.pairing(geometry)
    denom = content.spectrum(actual)["variance"]
    result = {}
    for name,z in forecasts.items():
        pred = content.content(z,actual,peers)
        spectrum = content.spectrum(z)
        gap = z-actual
        result[name] = dict(mse=float(np.mean(gap**2)),px=float(np.linalg.norm(16.*gap[:,:2],axis=1).mean()),
                            matched=float(np.mean(pred["matched_pair_credit"])),
                            next=float(np.mean(pred["next_pair_credit"])),top1=float(np.mean(pred["top1"])),
                            ratio=spectrum["variance"]/denom if denom>1.e-24 else None,rank=spectrum["rank"])
    return result


def reduce(rows: list) -> dict:
    """Combine all eligible rows with each policy seen against the exact same targets."""
    predictions = {}
    for name in (*study.online.ARMS,*EXTRA):
        predictions[name] = np.concatenate([x[name] for _,_,x in rows])
    truth = np.concatenate([y for y,_,_ in rows])
    g = np.concatenate([v for _,v,_ in rows])
    return dict(n=len(truth),metrics=metrics(truth,predictions,g))


def summary(rows: list, logs: list) -> dict:
    check(len(rows)==len(logs)==6,"Missing complete batches")
    counts = [len(a) for a,_,_ in rows]
    growth = {}
    for name in study.online.GATED:
        path = [a[name] for a in logs]
        active = [i+1 for i,r in enumerate(path) if r["active"]]
        growth[name] = dict(activated=active,created=[i+1 for i,r in enumerate(path) if r["created"]],
                           bytes=[r["bytes"] for r in path],delta=[r["mse_advantage"] for r in path],
                           agreement=all(np.allclose(x[name],x["single"],rtol=0.,atol=1.e-12)
                                         for _,_,x in rows))
    return dict(counts=counts,growth=growth,all=reduce(rows),warm=reduce(rows[1:]))


def audit(verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    src = study.OUT/"forecasts.json"
    report = read(src)
    book,grids = study.sources()
    check(report["code"]==study.versions() and report["methods"]==list(study.online.ARMS)
          and set(report["cells"])==set(book),"Changed support stream")
    settings = study.old.study.records(report["gpu"])
    response = study.old.base.motion.inputs()["coefficients"]["boundary"]
    out = dict(receipt=sha(src),streams={},errors={})
    with h5py.File(study.clips.SOURCE,"r") as archive:
        for w in TRAIN:
            params = {m:study.old.study.parameters(w,m,settings)[1] for m in ("ring","gru")}
            for panel in study.PANELS:
                streams = {name:reference.Auditor(name) for name in study.online.ARMS}
                rows,logs = [],[]
                for key in grids[w,panel]:
                    entry = report["cells"][key]
                    original = study.pilot.original.case_receipt(key,book[key])
                    x,y,ok = variables(key,original,archive,params,response,entry["issued"])
                    gap,forecasts = check_cell(key,entry,x,y,ok,streams)
                    out["errors"][key] = gap
                    rows.append((y[ok],x["geometry"][ok],{name:q[ok] for name,q in forecasts.items()}))
                    logs.append(entry["rows"])
                out["streams"][panel+"_"+str(w)] = summary(rows,logs)
                print("Rebuilt causal B calibration",w,panel,flush=True)
    check(out["receipt"]==sha(src) and report["code"]==study.versions(),"Changed submissions")
    study.clips.save(OUT,out,verify)
    print("Verified contact calibration",len(out["streams"]),len(out["errors"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
