"""Run post-projector motion memories inside the released PushT Direct planning loop."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gc
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_development_scale as cached
from experiments import mqr_jepa_motion_content as forecast
from experiments import mqr_jepa_predictor_control as physical
from mqr.jepa import intact_motion

fit,clips,e1,sha = forecast.fit,physical.clips,physical.e1,forecast.sha
frames,camera = physical.frames,physical.camera
OUT,CACHE = forecast.train.OUT/"control",forecast.train.CACHE/"control"
PRIMARY,ARMS,PANELS = "ring",forecast.MATCHED,physical.PANELS
COMPARISONS = ("frozen","gru","instant","plain_ring")


def design(gpu: str, table: dict, windows: list) -> dict:
    from stable_worldmodel.envs.pusht import env

    paths = (Path(__file__),Path(intact_motion.__file__),ROOT/"test_mqr_jepa_intact_motion.py",
             ROOT/"analysis/mqr_jepa_motion_control.py",ROOT/"test_mqr_jepa_motion_control.py",
             ROOT/"analysis/mqr_jepa_predictor_source_signs.py",
             ROOT/"analysis/mqr_jepa_predictor_confirmation.py")
    code = {**physical.versions(),**forecast.design()["code"],**cached.provenance(),
            **{str(p.relative_to(ROOT)):sha(p) for p in paths}}
    return dict(gpu=gpu,code=code,scope="PushT development, one native simulation per policy",
                origins=physical.coverage(table,windows),table=table,simulator=version("stable-worldmodel"),
                environment=sha(Path(env.__file__)),arms=list(ARMS),primary=PRIMARY,comparisons=list(COMPARISONS),
                variants={k:asdict(forecast.VARIANTS[k]) for k in ARMS})


def validate(comparison: str, item: dict, receipt: dict, others: dict, reports: dict) -> None:
    """Test temporal invariants only on matching policy inputs and equal batch shapes."""
    check(comparison in ARMS and "frozen" in others,"Missing Direct reference")
    control = others["frozen"]
    if comparison=="ring_off":
        check(receipt==reports["frozen"]["receipt"] and item.keys()==control.keys()
              and all(digest(item[k])==digest(v) for k,v in control.items()),"Off did not restore Direct")
    prefixes = [("frozen",1)]
    if comparison in ("ring_swap","ring_reset"):
        prefixes.append(("ring",3 if comparison=="ring_swap" else 2))
    for ref,n in prefixes:
        old = others[ref]
        first,second = (v["calls"] for v in (receipt,reports[ref]["receipt"]))
        check(first[0]["inputs"]==second[0]["inputs"] and
              np.array_equal(item["first"][:,:n],old["first"][:,:n]) and
              np.array_equal(item["prefix"][:2+5*n],old["prefix"][:2+5*n]),"Earlier change than permitted")
        if (len(first)==len(second)==2 and np.array_equal(item["slots"],old["slots"])
                and first[1]["inputs"]==second[1]["inputs"]):
            check(np.array_equal(item["second"][:,:n],old["second"][:,:n]),"Changed identical replan prefix")


@torch.inference_mode()
def solve(model, net, spec, processor, scaler, rgb: np.ndarray, goal: np.ndarray,
          preceding: np.ndarray) -> tuple[dict,np.ndarray]:
    """The same two images and previous five physical commands as upstream Direct."""
    n = len(rgb)
    check(n>0 and rgb.shape==goal.shape==(n,224,224,3) and rgb.dtype==goal.dtype==np.uint8
          and preceding.shape==(n,5,2) and preceding.dtype==np.float32 and np.isfinite(preceding).all(),
          "Invalid live prefix")
    info = {k:processor._prepare_info({"pixels":v[:,None]})["pixels"]
            for k,v in (("pixels",rgb),("goal",goal))}
    info["action"] = torch.from_numpy(scaler.transform(preceding.reshape(-1,2)).reshape(n,1,10))
    signatures = {k:e1.array_digest(v) for k,v in info.items()}
    counts,hooks = camera.actor.budget(model)
    try:
        item = intact_motion.direct_plan(model,net,info,method=spec.intervention)
    finally:
        for hook in hooks:
            hook.remove()
    check([len(counts[k]) for k in ("encoder","predictor","intent_actor","action_encoder")]==[2,5,5,11]
          and [v[0][1] for v in counts["predictor"]]==[1,2,3,3,3]
          and model.last_direct_diagnostics["candidate_sequences"]==0,"Wrong call budget")
    path = torch.cat([item.start[:,None],item.goal[:,None],item.prediction],dim=1)
    commands = item.actions.cpu().numpy()
    check(commands.shape==(n,5,10) and commands.dtype==np.float32 and np.isfinite(commands).all()
          and path.shape==(n,7,192) and torch.isfinite(path).all(),"Invalid Direct plan")
    return dict(inputs=signatures,preceding=digest(preceding),rgb=digest(rgb),goal=digest(goal),
                calls=counts,latent=e1.array_digest(path),plan=digest(commands)),commands


def collect(model, nets: dict, processor, scaler, archive, pool, key: str, meta: dict,
            verify: bool, pilot: bool) -> dict:
    row = physical.baseline(key,meta)
    source = camera.inputs(archive,row["starts"])
    stats = np.stack([scaler.mean_,scaler.scale_])
    check(digest(source[-1])==row["trace"]["initial_history_sha256"] and
          digest(stats)==row["trace"]["action_statistics_sha256"],"Preprocessing drift")
    reports,arrays = {},{}
    for name in ARMS:
        spec = forecast.VARIANTS[name]
        net = nets[spec.trained]
        def solver(rgb,goal,previous):
            return solve(model,net,spec,processor,scaler,rgb,goal,previous)
        receipt,item = physical.fork(solver,source,meta["draw"],stats,pool)
        if name=="frozen":
            physical.check_baseline(row,receipt,item)
        arrays[name] = item
        reports[name] = dict(receipt=receipt)
        validate(name,item,receipt,arrays,reports)
        folder = CACHE/"pilot" if pilot else CACHE/"native"
        reports[name]["arrays"] = fit.retain(folder/key/(name+".npz"),item,verify)
        if not pilot:
            clips.save(OUT/key/(name+".json"),reports[name],verify)
        print("Submitted motion plan",key,name,flush=True)
    return dict(arms=reports,scale=stats.tolist(),origins=row["starts"])


def launch(mode: str) -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=mode)
    cli.add_argument("--workers",type=int,default=6)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--pilot",action="store_true")
    group.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    check(1<=args.workers<=12,"Invalid worker count")
    return args


def keys(table: dict, pilot: bool) -> list:
    batches = [k for w in TRAIN for k,x in sorted(table.items()) if x["weight"]==w and x["panel"] in PANELS]
    check(len(batches)==36 and len(ARMS)==17,"Wrong physical scope")
    return batches[:1] if pilot else batches


@torch.inference_mode()
def run(args) -> None:
    gpu = e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    table = frames.groups()
    manifest = forecast.trained(gpu)
    inventory,_,windows = forecast.old.training()
    config = design(gpu,table,windows["windows"])
    folder = CACHE/"pilot" if args.pilot else OUT
    clips.save(folder/"design.json",config,args.verify)
    batches = keys(table,args.pilot)
    _,processor = forecast.old.tokens.preprocess()
    results = {}
    with h5py.File(clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        scalers = cached.scaling(None,table)
        for w in TRAIN:
            panel = inventory["weights"][str(w)]
            model = fit.checkpoint(w,panel)
            nets = forecast.nets(w,manifest)
            old = [fit.hashes(net) for net in (model,*nets.values())]
            for key in batches:
                meta = table[key]
                if meta["weight"]!=w:
                    continue
                check(physical.baseline(key,meta)["checkpoint"]["sha256"]==panel["weights"],
                      "Wrong public checkpoint")
                results[key] = collect(model,nets,processor,scalers[meta["panel"]],archive,pool,key,meta,
                                       args.verify,args.pilot)
                check(old==[fit.hashes(net) for net in (model,*nets.values())],"Control updated the model")
            del nets,model
            gc.collect()
            torch.cuda.empty_cache()
            if args.pilot:
                break
    check(set(results)==set(batches) and config==design(gpu,frames.groups(),windows["windows"]),
          "Changed physical inputs")
    clips.save(folder/"receipts.json",dict(design=sha(folder/"design.json"),cells=results),args.verify)
    print("Verified motion executions",len(results),len(ARMS),flush=True)


if __name__=="__main__":
    run(launch(__doc__))
