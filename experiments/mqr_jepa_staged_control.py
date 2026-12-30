"""Test matched first-step predictor gradients and live second-step camera corrections."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_adjoint_control as previous
from experiments import mqr_jepa_patch_control as base
from mqr.jepa import staged_control as staged

physical, fit, clips, e1, sha = base.physical, base.fit, base.clips, base.e1, base.sha
OUT, CACHE = clips.OUT/"staged", clips.CACHE/"staged"
PREFIXES = ("frozen","multi_ring",*previous.ADJOINTS,"cut")
METHODS = {k+("_late" if enable else ""):(k,enable) for k in PREFIXES for enable in (False,True)}
PRIMARY = "adjoint_ring_late"
STAGES = ("late",)


def design(table: dict,gpu: str) -> dict:
    spec = base.design(table,gpu)
    adj = previous.design(table,read(clips.OUT/"clips.json")["windows"],gpu)
    files = (Path(__file__),ROOT/"analysis/mqr_jepa_staged_control.py",Path(staged.__file__),
             ROOT/"test_mqr_jepa_staged_control.py",ROOT/"test_mqr_jepa_staged_audit.py",
             ROOT/"analysis/mqr_jepa_staged_protocol.md",base.OUT/"paired_observer.json",
             previous.OUT/"receipts.json",previous.OUT/"outcomes.json",previous.OUT/"cost.json")
    spec.update(primary=PRIMARY,arms=list(METHODS),methods={k:list(v) for k,v in METHODS.items()},
                first={k:adj["methods"][k][0] for k in PREFIXES},stages=list(STAGES),
                code={**spec["code"],**adj["code"],**{str(f.relative_to(ROOT)):sha(f) for f in files}})
    return spec


def controllers(w: int, gpu: str) -> tuple:
    readers = base.networks(w,gpu)
    models = previous.forecast.networks(w)
    policies = {}
    for k in PREFIXES:
        net,rule = previous.setting(k,0)
        policies[k] = staged.StagedController(models[net],readers.pair,rule)
    return models,policies,readers


def check_budget(counts: dict, shared: dict) -> None:
    """Charge the shared encoders and the action embedding inside JEPA.encode once."""
    full = dict(counts,encoder=shared["encoder"],
                action_encoder=shared["action_encoder"][:1]+counts["action_encoder"])
    check(not counts["encoder"] and full==shared
          and [len(full[k]) for k in ("encoder","predictor","intent_actor","action_encoder")]==[2,5,5,11]
          and [x[0][1] for x in full["predictor"]]==[1,2,3,3,3], "Different solve budget")


def initial(model, policy: staged.StagedController, views: dict, scaled: np.ndarray, shared: dict) -> dict:
    """Use the actual frozen image codes, never outcomes or other arms' predictions."""
    z,g,past = (torch.as_tensor(x,device=fit.DEVICE) for x in (views["start"],views["goal"],scaled))
    counts,handles = physical.camera.actor.budget(model)
    try:
        plan = policy.first(model,z,g,past)
    finally:
        for h in handles:
            h.remove()
    check_budget(counts,shared)
    arrays = {"first_"+k:v for k,v in previous.values(plan).items()}
    return dict(arrays,first=plan.actions.cpu().numpy(),prediction=plan.prediction.cpu().numpy())


def prefix_check(view: dict, call: dict, proposed: dict, live: dict, old: dict) -> None:
    """Compare to the previous independent first decision, never use it to generate a plan."""
    record = old["receipt"]["calls"][0]
    path = np.concatenate((view["start"][:,None],view["goal"][:,None],proposed["prediction"]),1)
    check(digest(path)==record["latent"] and call["inputs"]==record["inputs"]
          and call["issued"]==record["preceding"] and call["calls"]==record["calls"]
          and all(call[k]==record[k] for k in ("rgb","goal")), "Different first computation")
    fields = {k:v for k,v in proposed.items() if k.startswith("first")}
    check(all(digest(v)==old["arrays"][k] for k,v in dict(fields,slots=live["slots"],prefix=live["prefix"]).items())
          and set(fields)=={k for k in old["arrays"] if k.startswith("first")}, "Different first execution")


def revised(policy: staged.StagedController, after: dict, past: np.ndarray, nominal: np.ndarray,
            limit: float, enabled: bool, device: str) -> np.ndarray:
    args = (torch.as_tensor(x,device=device) for x in (nominal,past,after["cls_late"],after["goal_cls_late"]))
    return policy.second(*args,limit,enabled).cpu().numpy()


def cell(model, processor, scaler, controllers: tuple, archive, pool, key: str, meta: dict,
         old: dict, pilot: bool, verify: bool) -> dict:
    _,policies,readers = controllers
    row = physical.baseline(key,meta)
    x,goal,private,history = physical.camera.inputs(archive,row["starts"])
    stats,limit = base.checked_input(row,scaler,history)
    check(old["origins"]==row["starts"] and np.array_equal(stats,old["scale"]), "Mismatched previous input")

    def store(k,v):
        return ({name:digest(a) for name,a in v.items()} if pilot else
                fit.retain(CACHE/key/(k+".npz"),v,verify))

    # The Direct call supplies the frozen D arm. Only its already computed
    # current/goal codes are shared with the other first-decision solvers.
    views,call = base.scene.observe(model,processor,scaler,x,goal,history,readers.readers,STAGES)
    scaled = scaler.transform(history.reshape(-1,2)).reshape(len(history),10)
    check(digest(scaled[:,None])==call["inputs"]["action"], "Scaled prefix drift")
    data = dict(origins=row["starts"],scale=stats.tolist(),limit=limit,call=call,
                initial=store("initial",views),prefixes={},arms={})
    for prefix,policy in policies.items():
        if prefix=="frozen":
            a = views["commands"]
            loss = .5*(torch.as_tensor(views["path"][:,-1],device=fit.DEVICE)
                       -torch.as_tensor(views["goal"],device=fit.DEVICE)).square().sum(1)
            proposal = dict(first=a,first_proposed=a,first_step=np.zeros_like(a),first_loss=loss.cpu().numpy(),
                            prediction=views["path"])
        else:
            proposal = initial(model,policy,views,scaled,call["calls"])
        issued = inverse_transform(proposal["first"],stats)
        stage,slots,states = base.active(private,meta["draw"],issued,pool)
        after = dict(prefix=states,slots=slots)
        prefix_check(views,call,proposal,after,old["arms"][prefix])
        calls = [call]
        if len(slots):
            rgb = np.stack([stage[i][3] for i in slots])
            past = issued[slots,-5:].copy()
            next_fields,info = base.scene.observe(model,processor,scaler,rgb,goal[slots],past,readers.readers,STAGES)
            after.update(next_fields)
            calls.append(info)
            nominal = inverse_transform(after["commands"],stats)
        data["prefixes"][prefix] = dict(first=store("first_"+prefix,proposal),
                                        after=store("after_"+prefix,after),calls=calls)
        for name,(kind,enabled) in METHODS.items():
            if prefix!=kind:
                continue
            plan = (revised(policy,after,past,nominal,limit,enabled,fit.DEVICE)
                    if len(slots) else np.empty_like(issued[:0]))
            result = base.observer.continue_from(private,meta["draw"],issued,plan,stage,slots,pool)
            if name=="frozen":
                physical.check_baseline(row,dict(calls=calls),dict(result,slots=slots,prefix=states))
            data["arms"][name] = store(name,result)
    check(set(data["arms"])==set(METHODS),"Missing stage")
    return data


def fingerprints(model,nets: tuple) -> list:
    models,_,readers = nets
    return base.fingerprints(model,readers)+[fit.hashes(m) for m in models.values()]


@torch.no_grad()
def run(verify: bool, pilot: bool, workers: int) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    cv2.setNumThreads(1)
    table = base.observer.frames.groups()
    spec = design(table,gpu)
    check(1<=workers<=8,"Wrong worker count")
    if not pilot:
        clips.save(OUT/"design.json",spec,verify)
    prior = read(previous.OUT/"receipts.json")
    check(prior["design"]==sha(previous.OUT/"design.json") and len(prior["cells"])==36,
          "Changed adjoint prefix library")
    inventory,_,_ = previous.forecast.training()
    scales = base.observer.cached.scaling(None,table)
    _,processor = fit.tokens.preprocess()
    cells = {}
    with h5py.File(clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for w in TRAIN:
            model = fit.checkpoint(w,inventory["weights"][str(w)])
            nets = controllers(w,gpu)
            before = fingerprints(model,nets)
            for k,m in sorted(table.items()):
                if m["weight"]!=w or m["panel"] not in physical.PANELS:
                    continue
                data = cell(model,processor,scales[m["panel"]],nets,archive,pool,k,m,prior["cells"][k],pilot,verify)
                if pilot:
                    print("Verified staged pilot",len(data["origins"]),len(METHODS),flush=True)
                    return
                file = OUT/"cells"/(k+".json")
                clips.save(file,data,verify)
                cells[k] = sha(file)
                print("Checked staged controller",k,flush=True)
            check(fingerprints(model,nets)==before,"Changed deployment parameters")
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
    check(len(cells)==36 and design(base.observer.frames.groups(),gpu)==spec,"Panel or method drift")
    clips.save(OUT/"receipts.json",dict(design=sha(OUT/"design.json"),cells=cells),verify)
    print("Verified staged controls",len(cells),len(METHODS),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    args = cli.add_mutually_exclusive_group()
    args.add_argument("--verify",action="store_true")
    args.add_argument("--pilot",action="store_true")
    ns = cli.parse_args()
    run(ns.verify,ns.pilot,ns.workers)
