"""Recalculate sequential risk, images in the moving frame, readout histories and content."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_contact_confidence as replay
from analysis import mqr_jepa_contact_online as common
from analysis import mqr_jepa_state_reference as moving
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_contact_reliability as run

study,fit,sha = run.common,run.fit,run.sha


def check_batch(agents: dict, values: dict, log: dict, x: dict, predictions: dict,
                y: np.ndarray, valid: np.ndarray) -> float:
    fields = values.copy()
    check(set(agents)==set(log)==set(run.METHODS),"Missing causal reader")
    gap = 0.
    for k,reader in agents.items():
        if k in run.BLENDS:
            candidate = predictions[run.BLENDS[k][0]]
            diff = reader.step(x["pose"],candidate,y,valid,log[k],fields.pop(k))
        else:
            proposed = {"deployed":fields.pop(k)}
            for label in ("primary","raw","trial","challenger"):
                if k+"_"+label in fields:
                    proposed[label] = fields.pop(k+"_"+label)
            diff = reader.step(x,y,valid,log[k],proposed)
        gap = max(diff,gap)
    check(not fields,"Undeclared outputs")
    return gap


def reduce(rows: list) -> dict:
    y = np.vstack([r[0] for r in rows])
    geom = np.vstack([r[1] for r in rows])
    predictions = {k:np.vstack([r[2][k] for r in rows]) for k in run.METHODS}
    return dict(n=len(y),metrics=common.metrics(y,predictions,geom))


def exposure(logs: list, batches: list, name: str) -> dict:
    timeline = [entry[name] for entry in logs]
    check(len(batches)==len(logs)==6 and [r["batch"] for r in timeline]==list(range(1,7)),
          "Incorrect stream length")
    changes = []
    for batch in batches:
        other = batch["frozen"]
        changes.append(int((abs(batch[name]-other).max(axis=1)>1.e-12).sum()))
    trial = [i+1 for i,s in enumerate(timeline) if s.get("selected")=="trial"]
    return dict(changed=changes,trial=trial,gain=[r["gain"] for r in timeline],
                created=[i+1 for i,s in enumerate(timeline) if s.get("created")],
                selected=[r.get("selected","blend") for r in timeline],
                next=timeline[-1].get("following"),bytes=[r["bytes"] for r in timeline])


def collect(verify: bool, pilot: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    cache,out = run.paths(pilot)
    file = out/"forecasts.json"
    record = read(file)
    gpu = record["gpu"]
    previous = read(study.OUT/"forecasts.json")
    book,schedule = study.sources()
    check(record["code"]==({} if pilot else run.versions()) and record["methods"]==list(run.METHODS)
          and previous["gpu"]==gpu and previous["code"]==study.versions(),"Invalid archived configuration")
    response = study.old.base.motion.inputs()["coefficients"]["boundary"]
    training = study.old.study.records(gpu)
    states = run.state.records(gpu)
    result = dict(receipt=sha(file),streams={},errors={})
    with h5py.File(study.clips.SOURCE,"r") as archive:
        for w in TRAIN:
            net = {k:run.state.parameters(w,k,states)[1] for k in run.VARIANTS}
            params = {k:study.old.study.parameters(w,k,training)[1] for k in ("ring","gru")}
            for panel in study.PANELS:
                agents = {**{k:replay.Audit(k) for k in run.policy.ARMS},
                          **{k:replay.Blend(v) for k,(_,v) in run.BLENDS.items()}}
                rows,batches,logs = [],[],[]
                for key in schedule[w,panel]:
                    entry = record["cells"][key]
                    case = study.pilot.original.case_receipt(key,book[key])
                    x,y,ok = common.variables(key,case,archive,params,response,entry["issued"])
                    first = fit.retrieve(study.old.CACHE/key/"initial.npz",case["first"])
                    dz = np.diff(np.concatenate((first["start"][:,None],first["path"]),1),axis=1)
                    alternatives = {k:moving.forward(net[m],m,x["geometry"],dz,intervention)[0][:,-1]
                                    for k,(m,intervention) in run.STUDIES.items()}
                    saved = fit.retrieve(cache/key/"submitted.npz",entry["before"])
                    result["errors"][key] = check_batch(agents,saved,entry["logs"],x,alternatives,y,ok)
                    check(all(entry["before"][a]==previous["cells"][key]["before"][b+"_forecast"]
                              for a,b in (("frozen","frozen"),("raw","single"),("raw_double","double"))),
                          "Versions of raw baselines differ")
                    batches.append(saved)
                    logs.append(entry["logs"])
                    rows.append((y[ok],x["geometry"][ok],{k:saved[k][ok] for k in agents}))
                counts = [len(row[0]) for row in rows]
                stream = dict(counts=counts,all=reduce(rows),warm=reduce(rows[1:]),
                              exposure={k:exposure(logs,batches,k) for k in agents})
                result["streams"][panel+"_"+str(w)] = stream
                print("Rebuilt contact reliability",panel,w,flush=True)
                if pilot:
                    break
            if pilot:
                break
    check(set(record["cells"])==set(result["errors"]) and result["receipt"]==sha(file)
          and (pilot or (record["code"]==run.versions() and len(result["errors"])==36)),
          "Changed readouts or invalid schedule")
    if not pilot:
        study.clips.save(out/"scores.json",result,verify)
    print("Verified contact reliability independently",len(result["errors"]),len(run.METHODS),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--pilot",action="store_true")
    group.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    collect(args.verify,args.pilot)
