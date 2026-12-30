"""On-policy contact learning and frozen moving-coordinate control in native E1 PushT."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_contact_online as common
from experiments import mqr_jepa_state_fit as state

old, fit, base, clips, sha = common.old, common.fit, common.old.base, common.clips, common.sha
online, cp = common.online, common.online.cp
OUT, CACHE = common.OUT/"live",common.CACHE/"live"
PROTOCOL = ROOT/"analysis/mqr_jepa_contact_live_protocol.md"
WEIGHTS = ("global_ring","global_gru","local_ring","local_gru","local_last","local_plane",
           "local_sum","local_tangent","local_open","path_ring","path_gru")
READERS = {**{k:(k,"keep") for k in WEIGHTS},**{"local_ring_"+v:("local_ring",v)
           for v in ("reset","swap","current","no_dream")}}
FORKS = {k+"_"+v:(k,v) for k in ("grow","double") for v in ("masked","swapped")}
NAMES = ("direct","late",*online.ARMS,*FORKS,*READERS)


def versions() -> dict:
    files = (PROTOCOL,Path(__file__),ROOT/"analysis/mqr_jepa_contact_live.py",
             ROOT/"analysis/mqr_jepa_contact_linearization.py",ROOT/"analysis/mqr_jepa_state_reference.py",
             ROOT/"analysis/mqr_jepa_object_reference.py",ROOT/"test_mqr_jepa_contact_live.py",
             ROOT/"test_mqr_jepa_contact_live_audit.py",ROOT/"test_mqr_jepa_contact_linearization.py",
             common.OUT/"scores.json",common.OUT/"forecasts.json",state.OUT/"scores.json",
             state.OUT/"training.json",base.OUT/"receipts.json",ROOT/"analysis/mqr_jepa_state_rotation_results.md")
    return {**common.versions(),**state.design()["code"],**{str(p.relative_to(ROOT)):sha(p) for p in files}}


def fork(readout: online.Readout, operation: str) -> online.Readout:
    """One batch with the same fitted coefficients. This arm never supplies feedback."""
    check(readout.kind in ("single","double") and operation in ("masked","swapped"),"Unknown fork")
    if readout.kind=="single":
        return readout
    return online.Readout("single",readout.weight[:53]) if operation=="masked" else (
        online.Readout("swap",readout.weight))


def streams(device: str) -> dict:
    return {name:online.Stream(name,device) for name in online.ARMS}


def cpu(items: dict) -> dict:
    return {k:v.detach().cpu().numpy().copy() for k,v in items.items()}


def proposal(plan: online.Plan, motion, nets: dict, readout: online.Readout) -> tuple:
    reader = online.Calibrated(nets["ring"],readout,nets.get("gru"))
    issued,encoding,linear,step = online.act(plan,motion,reader)
    return dict(issued=issued,**linear._asdict(),**step._asdict()),encoding


def state_plan(plan: online.Plan, motion, nets: dict, name: str) -> dict:
    variant,method = READERS[name]
    model = nets[variant]
    dz = cp.od.increments(plan.initial,plan.path)
    linear = cp.linearize(model,plan.image,plan.goal,plan.previous[:,-1],plan.nominal,plan.initial,
                          dz,motion,plan.limit,method)
    step = cp.adjust(linear,plan.nominal,plan.actuator(motion),plan.limit)
    issued = cp.combine(plan.nominal,step.command)
    path,context = online.geometry(plan,issued,motion)
    arrival = model(path,context,method=method).pose[:,-1]
    return dict(issued=issued,forecast=arrival,**linear._asdict(),**step._asdict())


def incoming(p: online.Plan, motion, nets: dict, learners: dict) -> tuple:
    """No environment handles or terminal outcomes are available to this routine."""
    pending,proposals = {},{}
    for k,s in learners.items():
        readout = s.snapshot()
        record,x = proposal(p,motion,nets,readout)
        submission = pending[k] = s.submit(x)
        record.update(forecast=submission.deployed,base=s.base.weight)
        if s.candidate is not None:
            record.update(shadow=submission.candidate,second=s.candidate.weight)
        if k in ("double","grow"):
            for mode in ("masked","swapped"):
                record[mode] = fork(readout,mode)(x)
        proposals[k] = cpu(record)
    for name,(source,mode) in FORKS.items():
        readout = fork(learners[source].snapshot(),mode)
        record,x = proposal(p,motion,nets,readout)
        proposals[name] = cpu(dict(record,forecast=readout(x)))
    for k in READERS:
        proposals[k] = cpu(state_plan(p,motion,nets,k))
    return pending,proposals


def groups(nominal: np.ndarray, proposals: dict) -> dict:
    """Share physics only for byte-identical full prefixes within this input batch."""
    check(set(proposals)==set(NAMES)-{"direct","late"},"Missing proposed controller")
    branches = {}
    unique = {}
    for name in NAMES:
        plan = nominal if name in ("direct","late") else proposals[name]["issued"]
        identity = digest(plan)
        if identity in unique:
            first,members = unique[identity]
            check(np.array_equal(first,plan),"Unequal plans under one signature")
            members.append(name)
        else:
            unique[identity] = (plan,[name])
    for first,names in unique.values():
        branches[names[0]] = (first,names)
    return branches


@dataclass
class Context:
    model: torch.nn.Module
    processor: object
    sensor: base.Models
    nets: dict
    w: int
    panel: str
    keys: tuple
    scale: object


def fingerprints(model, sensor, nets: dict) -> list:
    return base.fingerprints(model,sensor)+[fit.hashes(n) for n in nets.values()]


def batches(gpu: str, pilot: bool, audit: bool=False) -> Iterator[Context]:
    book,plan = common.sources()
    check(len(book)==36 and read(common.OUT/"forecasts.json")["code"]==common.versions(),"Changed predictions")
    table = old.observer.frames.groups()
    scales = old.observer.cached.scaling(None,table)
    _,processor = fit.tokens.preprocess()
    _,_,inventory = old.observer.study.inputs()
    trained = state.records(gpu)
    for w in TRAIN:
        model = fit.checkpoint(w,inventory["weights"][str(w)])
        sensor = base.networks(w,gpu)
        nets = {} if audit else {**common.models(w,gpu),
                **{k:state.restore(w,k,trained).double() for k in WEIGHTS}}
        before = fingerprints(model,sensor,nets)
        for panel in common.PANELS:
            keys = plan[w,panel]
            yield Context(model,processor,sensor,nets,w,panel,keys[:2] if pilot else keys,scales[panel])
            check(before==fingerprints(model,sensor,nets),"Changed frozen weights")
            if pilot:
                return
        del nets,sensor,model
        gc.collect()
        torch.cuda.empty_cache()


def references(key: str, case: dict, previous: dict, patch: dict) -> None:
    before = common.pilot.original.case_receipt(key,previous[key])
    file = base.OUT/"cells"/(key+".json")
    check(sha(file)==patch[key],"Changed prior camera reference")
    earlier = read(file)
    check(case["origins"]==before["origins"] and case["scale"]==before["scale"]
          and case["initial"]["nominal"]==before["first"]["nominal"]
          and case["initial"]["adjusted"]==before["first"]["adjusted"]
          and case["proposals"]["frozen"]["issued"]==before["first"]["plan_b"]
          and case["arms"]["direct"]==earlier["arms"]["frozen"]
          and case["arms"]["late"]==earlier["arms"]["late_second"],"Unpaired controls")
    check(set(case["arms"])==set(NAMES) and set(case["stats"])==set(online.ARMS),"Missing control arm")


def locations(pilot: bool) -> tuple[Path,Path]:
    return (CACHE/"pilot",OUT/"pilot") if pilot else (CACHE,OUT)


def delivery(p: online.Plan, slots: np.ndarray, observed: np.ndarray) -> tuple:
    device = p.nominal.device
    return online.labels(p,torch.as_tensor(slots,device=device),torch.as_tensor(observed,device=device))


@torch.no_grad()
def cell(c: Context, archive, pool, key: str, meta: dict, learners: dict, cache: Path,
         verify: bool) -> dict:
    """First commit every policy. Only after executing all arms can feedback change a model."""
    def retain(tag: str, arrays: dict) -> dict:
        check(all(np.isfinite(v).all() for v in arrays.values()),"Non-finite contact record")
        return fit.retain(cache/key/(tag+".npz"),arrays,verify)

    row = base.physical.baseline(key,meta)
    x,goal,private,history = base.physical.camera.inputs(archive,row["starts"])
    stats,limit = base.checked_input(row,c.scale,history)
    first,call = base.scene.observe(c.model,c.processor,c.scale,x,goal,history,c.sensor.readers,old.STAGES)
    nominal = inverse_transform(first["commands"],stats)
    fields = (first["cls_late"],first["goal_cls_late"],history,nominal,first["start"],first["path"])
    p = online.Plan(*(torch.as_tensor(t,device=fit.DEVICE) for t in fields),limit)
    adjusted = p.actuator(c.sensor.pair).cpu().numpy()
    initial = retain("initial",dict(first,nominal=nominal,adjusted=adjusted))
    pending,proposals = incoming(p,c.sensor.pair,c.nets,learners)
    submitted = {k:retain("proposal_"+k,v) for k,v in proposals.items()}
    case = dict(origins=row["starts"],scale=stats.tolist(),limit=limit,call=call,initial=initial,
                proposals=submitted,groups={},arms={},stats={})
    observations = {}
    for name,(issued,members) in groups(nominal,proposals).items():
        stage,slots,prefix = base.active(private,meta["draw"],issued,pool)
        after = dict(slots=slots,prefix=prefix)
        calls = [call]
        if len(slots):
            y = np.stack([stage[i][3] for i in slots])
            previous = issued[slots,-5:].copy()
            second,next_call = base.scene.observe(c.model,c.processor,c.scale,y,goal[slots],previous,
                                                   c.sensor.readers,old.STAGES)
            after.update(second)
            calls.append(next_call)
            original = inverse_transform(second["commands"],stats)
            revised = base.commands(c.sensor,second,previous,original,"late",limit,fit.DEVICE)
        else:
            original = revised = np.empty_like(issued[:0])
        group = dict(members=members,calls=calls,arrays=retain("after_"+name,after))
        case["groups"][name] = group
        observations[name] = (slots,after.get("cls_late",first["cls_late"][:0]))
        # Reuse a continuation only within this identical prefix and with the same late policy.
        continuations = {}
        for arm in members:
            mode = "direct" if arm=="direct" else "late"
            plan = original if mode=="direct" else revised
            if mode not in continuations:
                result = base.observer.continue_from(private,meta["draw"],issued,plan,stage,slots,pool)
                if mode=="direct":
                    base.physical.check_baseline(row,dict(calls=calls),dict(result,slots=slots,prefix=prefix))
                continuations[mode] = result
            case["arms"][arm] = retain("result_"+arm,continuations[mode])
    check(set(case["arms"])==set(NAMES),"Incomplete executions")
    for name,group in case["groups"].items():
        names = [k for k in group["members"] if k in learners]
        if not names:
            continue
        y,valid = delivery(p,*observations[name])
        group["labels"] = retain("targets_"+name,cpu(dict(y=y,valid=valid)))
        for k in names:
            case["stats"][k] = learners[k].observe(pending[k],y,valid)
    check(all(s.pending is None for s in learners.values()),"Missing observation")
    return case


@torch.no_grad()
def run(verify: bool, pilot: bool, workers: int) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    check(1<=workers<=8 and not (pilot and verify),"Invalid pilot or pool")
    gpu = base.e1.bind_gpu()
    cache,out = locations(pilot)
    table = old.observer.frames.groups()
    patch = read(base.OUT/"receipts.json")["cells"]
    previous = read(common.FACTS)["cells"]
    entries = dict(gpu=gpu,code={} if pilot else versions(),methods=list(NAMES),cells={})
    with h5py.File(clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for c in batches(gpu,pilot):
            learners = streams(fit.DEVICE)
            for key in c.keys:
                record = cell(c,archive,pool,key,table[key],learners,cache,verify)
                references(key,record,previous,patch)
                file = out/"cells"/(key+".json")
                clips.save(file,record,verify)
                entries["cells"][key] = sha(file)
                print("Submitted live contact",c.panel,key,flush=True)
    check(len(entries["cells"])==(2 if pilot else 36) and (pilot or entries["code"]==versions()),
          "Incomplete or changed contact collection")
    clips.save(out/"receipts.json",entries,verify)
    print("Verified live contact",len(entries["cells"]),len(NAMES),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    options = parser.parse_args()
    run(options.verify,options.pilot,options.workers)
