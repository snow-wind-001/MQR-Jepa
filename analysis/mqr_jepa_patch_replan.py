"""Reconstruct fixed-prefix PushT replanning, actual first hits and paired effects."""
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
from analysis import mqr_jepa_patch_control as manual
from analysis import mqr_jepa_predictor_confirmation as pairing
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_predictor_source_signs import flips
from experiments import mqr_jepa_patch_replan as trial
from experiments import mqr_jepa_patch_world as upstream

base, fit, sha, replay = trial.base, trial.fit, trial.sha, manual.replay
METHODS, PRIMARY = trial.METHODS, trial.PRIMARY


def ordered(rows: list, spec: dict) -> list:
    data = sorted(rows,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    grid = [(r["weight"],r["draw"],r["slot"],r["source"],r["start"]) for r in data]
    expected = [(w,d,i,e,t) for w in sorted(spec["weights"]) for d in sorted(spec["draws"])
                for i,(e,t) in enumerate(spec["inputs"][str(d)]["starts"])]
    check(grid == expected and spec["weights"] == list(TRAIN)
          and len(data) == 3*len(spec["draws"])*spec["n"]
          and all(set(r["arms"]) == set(METHODS) for r in data), "Missing or duplicated combination")
    return data


def score(rows: list, spec: dict) -> dict:
    """Every contrast is method minus reference. Weights are repeated on each source."""
    data = ordered(rows,spec)
    n = len(data)//3
    source = np.array([r["source"] for r in data[:n]])
    ids, inverse = np.unique(source,return_inverse=True)
    check(len(ids) == spec["origins"],"Source grid drift")
    comparisons = {}
    for ref in ("frozen", PRIMARY):
        report = comparisons[ref] = {}
        for method in METHODS:
            values = [r["arms"][method] for r in data]
            baseline = [r["arms"][ref] for r in data]
            wins = np.array([r["success"] for r in values],dtype=int).reshape(3,n)
            stops = np.array([r["stop"] for r in values],dtype=int)
            delta = wins-np.array([r["success"] for r in baseline],dtype=int).reshape(3,n)
            changed = np.array([r["first" if ref=="frozen" else "first_to_primary"] for r in values])
            check(np.array_equal(changed>0,[r["issued"]!=b["issued"] for r,b in zip(values,baseline,strict=True)])
                  and ((changed == 0) | ((changed>25) & (changed<=stops))).all()
                  and all(min(26,a["stop"]) == min(26,b["stop"]) for a,b in zip(values,baseline,strict=True))
                  and not ((delta.ravel()!=0) & (changed==0)).any(), "Inconsistent plan change or stop")
            effects = pairing.clustered(delta,source)
            signed = flips(np.bincount(inverse,weights=delta.sum(0)).astype(int).tolist())
            check(sum(effects["net"]) == signed["net"] == int(delta.sum()),"Sign orientation drift")
            record = report[method] = dict(successes=int(wins.sum()), by_weight=wins.sum(1).tolist(),
                by_draw=delta.reshape(3,-1,spec["n"]).sum(2).tolist(),
                saved=int((delta>0).sum()),lost=int((delta<0).sum()),steps=int(stops.sum()),
                early=int((stops<=25).sum()),replan=int((stops>25).sum()),changed=int((changed>0).sum()),
                first={str(x):int((changed==x).sum()) for x in np.unique(changed)},contrast=effects,
                source_signs=signed, clipped=sum(int(r["clipped"]) for r in values),
                live_clipped=sum(int(r["live_clipped"]) for r in values),
                missing=sum(int(r["missing"]) for r in values))
            if spec["group"] == "novel":
                record["halves"] = [int(x.sum()) for x in np.split(delta,2,axis=1)]
    check(not comparisons["frozen"]["bypass"]["changed"], "Different bypass")
    main = comparisons["frozen"][PRIMARY]
    return dict(comparisons=comparisons, positive=main["contrast"]["mean"]>0,
                weights_and_interval=min(main["contrast"]["net"])>0 and main["contrast"]["interval"][0]>0,
                both_halves=min(main["halves"])>0 if "halves" in main else None,
                short_history=sum(r["start"]<5 for r in data))


def decision(summary: dict) -> dict:
    check(set(summary)==set(trial.PARENTS), "Incomplete comparison")
    published, prior = summary["published"], summary["novel"]
    evidence = {k:t["comparisons"]["frozen"][PRIMARY]["source_signs"]["p"] for k,t in summary.items()}
    return dict(source_holm=pairing.holm(evidence),
                repeat=all((published["positive"],prior["positive"],prior["weights_and_interval"],prior["both_halves"])),
                public_strict=published["weights_and_interval"])


def world_checks(key: str, w: int, draw: int, data: dict, reports: dict) -> None:
    direct = read(trial.prior.E1/trial.prior.public_name(w,draw))
    for arm in upstream.ARMS:
        file = key+"-"+arm+".json"
        path = trial.OUT/"upstream"/file
        check(sha(path)==reports["cells"][file], "Changed World output")
        record = read(path)
        upstream.reset.validate(record)
        check((record["weight"],record["eval_seed"],record["model"]) == (w,draw,direct["checkpoint"]["sha256"]),
              "Unpaired World or wrong checkpoint")
        upstream.verify(record,direct,data,arm)


def cell(model, processor, nets, archive, pool, spec: dict, reference: dict, w: int, d: int,
         signature: str, reports: dict, coeff: dict) -> tuple:
    group,key = spec["group"],trial.name(w,d)
    file = trial.OUT/group/(key+".json")
    check(sha(file)==signature, "Changed submission")
    info = read(file)
    fact = spec["inputs"][str(d)]
    scale = trial.scaler(fact,reference)
    limit = float(np.sqrt(np.square(scale.scale_).mean()))
    check(info["origins"]==fact["starts"] and info["scale"]==reference["scale"] and info["limit"]==limit
          and info["weight"]==w and info["draw"]==d and set(info["arms"])==set(METHODS)
          and info["arms"]["frozen"]==info["arms"]["bypass"],"Unpaired run")
    if group=="published":
        world_checks(key,w,d,info,reports)
    folder = trial.CACHE/group/key
    x,goal,private,history = replay.reconstruct(archive,info["origins"])
    check(digest(history)==fact["initial_history_sha256"],"Different initial history")
    first = fit.retrieve(folder/"initial.npz",info["first"])
    after = fit.retrieve(folder/"after.npz",info["second"])
    slots = after["slots"]
    calls = info["calls"]
    check(len(calls)==1+bool(len(slots)), "Extra or missing replanning call")
    issued = manual.vision.verify_direct(model,processor,scale,x,goal,history,calls[0],first)
    basis = fit.state(nets.coordinates)
    saved,errors,changes = {},{},{}
    worst = masks = 0.
    original = None
    for arm,mode in METHODS.items():
        item = saved[arm] = fit.retrieve(folder/(arm+".npz"),info["arms"][arm])
        images,errors[arm] = manual.delivery(private,d,pool,issued,after,item)
        if mode=="off":
            trial.check_direct(group,w,d,reference,calls,first,after,item)
        if len(slots):
            past = issued[slots,-5:].copy()
            if original is None:
                original = images
                nominal,masks = manual.vision.verify(model,processor,scale,images,goal[slots],past,calls[1],
                                                    after,nets.readers,base.rp.STAGES)
            check(np.array_equal(images,original),"Changed actual camera despite identical prefix")
            diff,changes[arm] = manual.validate_plan(after,mode,past,nominal,item["plan"],coeff,basis,limit)
            worst = max(worst,diff)
    rows = [dict(weight=w,draw=d,slot=i,source=e,start=t,arms={})
            for i,(e,t) in enumerate(info["origins"])]
    for arm,item in saved.items():
        changed,peak,_ = replay.difference(item,saved["frozen"])
        when,_,_ = replay.difference(item,saved[PRIMARY])
        for i,row in enumerate(rows):
            stop = int(item["stops"][i])
            row["arms"][arm] = dict(stop=stop,success=int(item["success"][i]),first=int(changed[i]),
                                    peak=float(peak[i]),first_to_primary=int(when[i]),
                                    issued=digest(item["sent"][i,:stop]),final_error=errors[arm][i].tolist())
    positions = {i:j for j,i in enumerate(slots)}
    for i,row in enumerate(rows):
        for arm,mode in METHODS.items():
            fields = row["arms"][arm]
            if i in positions:
                n = fields["stop"]-25
                status = manual.delivered(changes[arm],positions[i],n,mode)
                check(status["touched"]==(fields["first"]>0), "False delivered change")
                fields.update(clipped=status["clipped"],live_clipped=status["live_clipped"],
                              missing=status["visible"] is False)
            else:
                fields.update(clipped=False,live_clipped=False,missing=False)
    return rows,dict(plan=worst,moments=masks)

@torch.inference_mode()
def audit(selection: str, workers: int, verify: bool) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    gpu = trial.e1.bind_gpu()
    trial.bind(selection)
    native,world = trial.OUT/"receipts.json",trial.OUT/"world.json"
    sources = dict(native=sha(native),world=sha(world))
    book,reports = read(native),read(world)
    check(book["selection"]==reports["selection"]==selection and set(book["cells"])==set(trial.PARENTS)
          and len(reports["cells"])==18 and 1<=workers<=8, "Incomplete or unregistered trial")
    _,_,inventory = trial.observer.study.inputs()
    _,processor = fit.tokens.preprocess()
    coeff = base.motion.inputs()["coefficients"]
    summary,records,checks = {},{},{}
    with h5py.File(trial.clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for group in trial.PARENTS:
            spec,original = trial.audited(group)
            check(set(book["cells"][group])==set(original),"Changed native receipt grid")
            rows,errors = [],{}
            for w in TRAIN:
                model = fit.checkpoint(w,inventory["weights"][str(w)])
                nets = base.networks(w,gpu)
                initial = base.fingerprints(model,nets)
                for d in spec["draws"]:
                    key = trial.name(w,d)
                    result,errors[key] = cell(model,processor,nets,archive,pool,spec,original[key],w,d,
                                              book["cells"][group][key],reports,coeff)
                    rows.extend(result)
                    print("Reconstructed replanning",group,key,flush=True)
                check(initial==base.fingerprints(model,nets),"Weights changed in verification")
                del model,nets
                gc.collect()
                torch.cuda.empty_cache()
            records[group],checks[group],summary[group] = rows,errors,score(rows,spec)
    trial.bind(selection)
    check(sources==dict(native=sha(native),world=sha(world)),"Modified receipts")
    result = dict(selection=selection,receipts=sources,checks=checks,summary=summary,
                  decision=decision(summary),records=records)
    trial.clips.save(trial.OUT/"outcomes.json",result,verify)
    print("Verified fixed-prefix controls",sum(map(len,records.values())),len(METHODS),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selection",required=True)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    audit(args.selection,args.workers,args.verify)
