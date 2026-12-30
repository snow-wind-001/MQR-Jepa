"""Audit two-dimensional forward responses and history controls, then execute original physics."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_late_control as replay
from analysis import mqr_jepa_local_inverse as prior
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_local_response as trial
from experiments import mqr_jepa_pusht_arrivals as frames

OUTPUT = frames.OUT/"local_response_control.json"


def forward(x: np.ndarray, act: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Two damped SVD solves for the action response and the inverse goal readout."""
    u,s,v = np.linalg.svd(act,full_matrices=False)
    damp = .005*np.maximum((s*s).sum(1,keepdims=True),1.e-12)
    tangent = (x.transpose(0,2,1)@u)*(s/(s*s+damp))[:,None,:]
    tangent = tangent@v
    u,s,v = np.linalg.svd(tangent,full_matrices=False)
    damp = .005*np.maximum((s*s).sum(1,keepdims=True),1.e-12)
    return (((q[:,None]@u)*(s/(s*s+damp))[:,None,:])@v)[:,0]


def reconstruct(key: str, row: dict, meta: dict, config: dict) -> dict:
    slots, origin, goal, path, commands = trial.previous.visible(key,meta)
    table = trial.load(key,row["arrays"])
    check(np.array_equal(slots,table["slots"]),"Different origins")
    z = origin.astype(float)
    obs = z[:,1:]-z[:,:1]
    x = np.diff(np.concatenate((z[:,:,None],path),2),axis=2)
    y = commands.astype(float).reshape(len(z),2,5,5,2).sum(3)
    base = commands[:,1].astype(float)
    h = commands[:,0].astype(float).sum(1,keepdims=True)
    scale = np.sqrt(np.mean(np.square(meta["scaler"][1])))
    p = prior.options(x.reshape(-1,5,x.shape[-1]),y.reshape(-1,5,2),scale)
    check(np.array_equal(table["physical"][0],base) and not table["rank"][0].any()
          and not table["requested"][0].any(),"Unverified nominal action")
    delta = 0.
    clip = {}
    for i,name in enumerate(trial.ARMS[1:],1):
        cfg = config[name]
        selected = {"first":[0],"second":[1],"both":[0,1]}[cfg["part"]]
        projector = p[cfg["basis"]].reshape(-1,2,5,5)[:,selected]
        states = (projector@x[:,selected]).reshape(len(x),-1,x.shape[-1])
        actions = (projector@y[:,selected]).reshape(len(x),-1,2)
        if cfg["feedback"]:
            states,actions = np.concatenate((states,obs),axis=1),np.concatenate((actions,h),axis=1)
        rank = np.rint(np.trace(projector,axis1=2,axis2=3).sum(1)).astype(int)
        check(np.array_equal(rank,table["rank"][i]),"Row counts differ")
        query = goal.astype(float)-(path[:,1,-1] if cfg["endpoint_error"] else z[:,1])
        if cfg["forward"]:
            d = forward(states,actions,query)
        else:
            lam = .01*np.maximum(np.square(x[:,selected]).sum(3).mean((1,2)),1.e-12)
            d = prior.predict(states,actions,query,lam)
        if not cfg["endpoint_error"]:
            d -= base.sum(1)
        tail = cfg["tail"]
        size = np.linalg.norm(d,axis=1,keepdims=True)
        expect = base.copy()
        expect[:,-tail:] += (d/np.maximum(tail,size/scale))[:,None]
        err = float(np.abs(expect.astype(np.float32)-table["physical"][i]).max())
        residual = float(np.abs(d-table["requested"][i]).max())
        check(err<1.e-5 and residual<1.e-6,f"Mismatch {name} {err} {residual}")
        delta = max(delta,err,residual)
        clip[name] = int((size>scale*tail).sum())
    return dict(panel=meta["panel"],max_error=delta,clipped=clip,slots=len(slots))


def common(result: dict, records: dict) -> dict:
    """Compare motor inputs strictly up to the earlier physical stop of each pair."""
    lookup = {(r["weight"],r["draw"],r["slot"]):r for r in result["rows"]}
    out = {k:{m:[] for m in trial.ARMS} for k in ("validation","replication")}
    for key,row in records.items():
        plans = trial.load(key,row["arrays"])
        for j,s in enumerate(plans["slots"]):
            item = lookup[row["weight"],row["draw"],s]
            commands = plans["physical"][:,j].astype(float)
            for k,m in enumerate(trial.ARMS):
                stop = min(item["steps"],item["results"][m]["stop"])-25
                d = commands[k,:stop]-commands[0,:stop]
                if np.linalg.norm(d)>0.:
                    out[row["panel"]][m].append(float(np.linalg.norm(d)))
    return {panel:{m:dict(n=len(values),median=float(np.median(values)) if values else 0.)
                   for m,values in table.items()} for panel,table in out.items()}


def run(workers: int, verify: bool) -> None:
    record = read(trial.OUTPUT)
    inputs,_ = trial.previous.records.inputs()
    check(record["code"]==trial.versions() and
          record["config"]=={k:asdict(v) for k,v in trial.model.CONFIG.items()},"Unknown response")
    checked = {k:reconstruct(k,v,inputs[k],record["config"]) for k,v in record["panels"].items()}
    print("Rebuilt local responses",len(checked),flush=True)
    times = {"frozen":51,**{m:51-record["config"][m]["tail"] for m in trial.ARMS[1:]}}
    bases = ("frozen","response","both","second","first","both_feedback","second_feedback","action_two")
    result = replay.replay(trial,times,bases,workers)
    result.update(audit=checked, common=common(result,record["panels"]),
                  code=trial.previous.e1.sha256_file(Path(__file__)),parent=trial.previous.e1.sha256_file(trial.OUTPUT))
    frames.save(OUTPUT,result,verify)
    print("Verified local response",len(result["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    run(args.workers,args.verify)
