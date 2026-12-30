"""Submit simulated motion predictors on paired real PushT videos. Nothing is sent to a robot."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_motion_content as simulated
from experiments import mqr_jepa_predictor_real as prior
from mqr.jepa import motion_history as history

fit,sha = simulated.fit,simulated.sha
OUT,CACHE = prior.BASE/"motion",prior.CACHE/"motion"
VIEWS,SPLITS = prior.VIEWS,prior.SPLITS
Recall = history.Recall
PRIMARY = "ring"
COLD = {k:(simulated.VARIANTS[k].trained,Recall(intervention=simulated.VARIANTS[k].intervention))
        for k in simulated.MATCHED}
WARM = {"warm":("ring","all"),"warm_gru":("gru","all"),"reorder":("ring","swap"),
        "recent":("ring","recent"),"repeat":("ring","repeat")}
POLICY = {**COLD,**{k:(net,Recall(1,past)) for k,(net,past) in WARM.items()}}
PREDICT = {**COLD,**{k:(net,Recall(3,past)) for k,(net,past) in WARM.items()},
           **{"context_"+k:(k,Recall(3)) for k in ("frozen","ring","gru")}}
STIMULI = {k+"_"+setting:(k,setting) for k in ("frozen","ring") for setting in ("wrong","zero")}
PREDICTIONS = (*PREDICT,*STIMULI)


def design(gpu: str) -> dict:
    paths = (Path(__file__),Path(history.__file__),prior.OUT,ROOT/"analysis/mqr_jepa_motion_recordings.py",
             ROOT/"analysis/mqr_jepa_recording.py",ROOT/"analysis/mqr_jepa_predictor_real.py",
             ROOT/"analysis/mqr_jepa_motion_recordings_protocol.md",ROOT/"test_mqr_jepa_motion_history.py",
             ROOT/"test_mqr_jepa_motion_recordings.py")
    def plan(items):
        return {k:dict(net=name,rule=asdict(rule)) for k,(name,rule) in items.items()}
    return dict(code={**prior.versions(),**simulated.design()["code"],
                      **{str(f.relative_to(ROOT)):sha(f) for f in paths}},
                gpu=gpu,primary=PRIMARY,weights=list(TRAIN),views=list(VIEWS),
                scope="UR5 logs, first two command components, local support normalization, no control",
                visual=plan(PREDICT),actor=plan(POLICY),negative={k:list(v) for k,v in STIMULI.items()})


def groups(data: dict) -> dict:
    result = prior.regimes(data)
    if not result:
        result = {"support":data["starts"][:,0]<80}
    check(np.all(np.stack(list(result.values())).sum(0)==1),"Missing or repeated real trajectory")
    return result


def commands(data: dict) -> dict:
    actions = data["actions"]
    other = prior.negative_indices(data["starts"])
    avg,scale = data["statistics"]
    zero = np.tile((-avg/scale).astype(np.float32),5)
    return dict(actual=actions[:,5:].copy(),wrong=actions[other,5:].copy(),
                zero=np.broadcast_to(zero,actions[:,5:].shape).copy())


def tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x.copy()).to(fit.DEVICE)


def policy_batch(model, nets: dict, past: history.Prefix, goal: torch.Tensor) -> dict:
    """No future command argument. Future targets are only the intended goal representation."""
    nominal = history.observed(model,past)
    out = {}
    for key,(name,rule) in POLICY.items():
        plan = history.propose(model,nets[name],past,goal,rule,nominal if rule.past!="none" else None)
        out[key],out["path_"+key] = plan.actions,plan.prediction
    check(all(torch.equal(out[k][:,0],out["frozen"][:,0]) for k in POLICY) and
          torch.equal(out["ring_off"],out["frozen"]) and
          torch.equal(out["path_ring_off"],out["path_frozen"]) and
          torch.equal(out["ring_swap"][:,:3],out["ring"][:,:3]) and
          torch.equal(out["ring_reset"][:,:2],out["ring"][:,:2]),"Premature action effect")
    return out


def forecast_batch(model, nets: dict, past: history.Prefix, future: dict) -> dict:
    """No target image argument. Each query may see its own command prefix."""
    check(set(future)=={"actual","zero","wrong"},"Unmatched future conditions")
    nominal = history.observed(model,past)
    out = {"past":nominal}
    for key,(name,rule) in PREDICT.items():
        out[key] = history.predict(model,nets[name],past,future["actual"],rule,
                                   nominal if rule.past!="none" else None)
    for key,(name,stimulus) in STIMULI.items():
        out[key] = history.predict(model,nets[name],past,future[stimulus],Recall())
    check(torch.equal(out["ring_off"],out["frozen"]) and
          torch.equal(out["ring"][:,:2],out["ring_swap"][:,:2]) and
          torch.equal(out["ring"][:,:1],out["ring_reset"][:,:1]),"Incorrect forecast intervention")
    return out


def chunks(n: int):
    for i in range(0,n,prior.real.BATCH):
        yield slice(i,min(n,i+prior.real.BATCH))


def collect(model, nets: dict, data: dict, archive: dict) -> dict:
    result = {}
    # Commit all candidate plans before querying any continuation for conditional forecasting.
    for group,mask in groups(data).items():
        history_z,actions,goals = data["z"][mask,:6],data["actions"][mask,:5],data["z"][mask,10]
        parts = []
        for s in chunks(len(history_z)):
            past = prior.prefix(history_z[s],actions[s])
            plans = policy_batch(model,nets,past,tensor(goals[s]))
            parts.append({k:v.cpu().numpy() for k,v in plans.items()})
        for k in parts[0]:
            result[group+"__"+k] = np.concatenate([v[k] for v in parts])
        if group!="support":
            old = archive["proposals"][group]
            check(digest(result[group+"__frozen"])==old["nominal"] and
                  digest(data["starts"][mask])==old["ids"],"Different original Direct policy")
    future = commands(data)
    forecast = []
    for s in chunks(len(data["z"])):
        past = prior.prefix(data["z"][s,:6],data["actions"][s,:5])
        outputs = forecast_batch(model,nets,past,{k:tensor(v[s]) for k,v in future.items()})
        forecast.append({k:v.cpu().numpy() for k,v in outputs.items()})
    for k in forecast[0]:
        result[k] = np.concatenate([v[k] for v in forecast])
    for k,old in (("frozen","cold"),("context_frozen","context"),("past","one_step")):
        check(np.array_equal(result[k],data[old]),"Mismatch with original UR5 "+k)
    check(all(np.isfinite(v).all() for v in result.values()),"Non-finite submissions")
    return result


def options(description: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify",action="store_true")
    group.add_argument("--pilot",action="store_true")
    return p.parse_args()


@torch.inference_mode()
def run(args) -> None:
    gpu = prior.e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context

    manifest = simulated.trained(gpu)
    panels,_,_ = simulated.old.training()
    old = read(prior.signed.OUTPUT)
    check(old["gpu"]==gpu and old["code"]==prior.signed.versions(),"Changed archived UR5 plans")
    spec = design(gpu)
    folder = CACHE/"pilot" if args.pilot else OUT
    prior.signed.frames.save(folder/"design.json",spec,args.verify)
    reference = prior.signed.reference_data()
    logs = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            model = fit.checkpoint(w,panels["weights"][str(w)])
            nets = simulated.nets(w,manifest)
            before = [fit.hashes(m) for m in (model,*nets.values())]
            for view in VIEWS:
                parts = prior.load(gpu,view,w,reference)
                label = f"{view}-s{w}"
                logs[label] = {}
                for split in (("validation",) if args.pilot else SPLITS):
                    submitted = collect(model,nets,parts[split],old["cells"][label])
                    check(before==[fit.hashes(m) for m in (model,*nets.values())],"Unexpected real-data update")
                    path = prior.real.DEFAULT_DIR/f"{split}-{label}.json"
                    root = folder if args.pilot else CACHE
                    record = fit.retain(root/f"{split}-{label}.npz",submitted,args.verify)
                    logs[label][split] = dict(source=sha(path),arrays=record)
                    print("Submitted motion recordings",label,split,flush=True)
                if args.pilot:
                    break
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
            if args.pilot:
                break
    check(spec==design(gpu),"Changed transfer procedure")
    prior.signed.frames.save(folder/"submitted.json",dict(design=sha(folder/"design.json"),panels=logs),
                             args.verify)
    print("Verified motion recordings",len(logs),flush=True)


if __name__=="__main__":
    run(options(__doc__))
