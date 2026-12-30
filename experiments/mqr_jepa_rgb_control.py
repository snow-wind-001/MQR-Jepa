"""Run all small-sample RGB models on paired native PushT tasks without published checkpoints."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
import sys
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_motion_control as motion
from experiments import mqr_jepa_rgb_content as forecast
from experiments import mqr_jepa_staged_clear as restricted

physical,Variant = motion.physical,motion.forecast.old.Variant
fit,storage,sha = forecast.fit,forecast.storage,forecast.sha
OUT,CACHE = fit.inputs.OUT/"control",fit.inputs.CACHE/"control"
PRIMARY = fit.PRIMARY
SPECS = {**{k:Variant(k) for k in fit.RECIPES},
         **{PRIMARY+"_"+m:Variant(PRIMARY,m) for m in forecast.MEMORY},
         "ring_off":Variant("ring","off")}
BASE = "intact"
N = 128


def scale_stats(normalization: dict) -> np.ndarray:
    """Use the original fp32 fit-source statistics, stored exactly as fp64."""
    values = np.array([normalization["mean"],normalization["std"]],dtype=np.float64)
    check(values.shape==(2,2) and normalization["ddof"]==1 and normalization["finite"]>4096*40
          and np.isfinite(values).all() and (values[1]>0.).all()
          and np.array_equal(values,values.astype(np.float32)),"Wrong training scale")
    return values


def design(gpu: str, table: dict, plan: dict) -> dict:
    from stable_worldmodel.envs.pusht import env

    files = (Path(__file__),Path(motion.__file__),Path(motion.intact_motion.__file__),Path(restricted.__file__),
             Path(forecast.__file__),Path(motion.cached.__file__),fit.OUT/"training.json",forecast.audit.OUT,
             ROOT/"analysis/mqr_jepa_rgb_control.py",ROOT/"analysis/mqr_jepa_rgb_control_protocol.md",
             ROOT/"analysis/mqr_jepa_motion_control.py",ROOT/"analysis/mqr_jepa_motion_training.py",
             ROOT/"analysis/mqr_jepa_motion_reference.py",ROOT/"analysis/mqr_jepa_predictor_confirmation.py",
             ROOT/"analysis/mqr_jepa_predictor_source_signs.py",ROOT/"test_mqr_jepa_rgb_control.py")
    settings = {k:[v.trained,v.intervention] for k,v in SPECS.items()}
    checks = {**physical.versions(),**fit.design(gpu)["code"],
              **{str(p.relative_to(ROOT)):sha(p) for p in files}}
    return dict(gpu=gpu,table=table,coverage=physical.coverage(table,plan["windows"]),
                training=plan["normalization"],index=N,variants=settings,primary=PRIMARY,base=BASE,code=checks,
                simulator=version("stable-worldmodel"),environment=sha(Path(env.__file__)))


def groups(table: dict, pilot: bool) -> dict[int,list[str]]:
    batches = {w:sorted(k for k,d in table.items() if d["weight"]==w and d["panel"] in physical.PANELS)
               for w in TRAIN}
    check(all(len(x)==12 for x in batches.values()),"Incomplete development draws")
    return {TRAIN[0]:batches[TRAIN[0]][:1]} if pilot else batches


def models(w: int, book: dict) -> Iterator[tuple]:
    """Keep a single ViT in memory and apply all interventions on that very same instance."""
    for name in fit.RECIPES:
        model,net,_ = fit.restore(w,name,N,book,fit.DEVICE)
        before = [storage.hashes(m) for m in (model,net)]
        for k,spec in SPECS.items():
            if spec.trained==name:
                yield k,model,net
                check(before==[storage.hashes(m) for m in (model,net)],"Policy updated during testing")
        del model,net
        gc.collect()
        torch.cuda.empty_cache()


def same_inputs(reports: dict) -> None:
    """Call 1 sees exactly the same images and expert action history. Call 2 uses each own prefix."""
    check(set(reports)==set(SPECS),"Missing policy")
    first = reports[BASE]["receipt"]["calls"][0]
    for name,spec in SPECS.items():
        current = reports[name]["receipt"]["calls"][0]
        reference = reports[spec.trained]["receipt"]["calls"][0]
        check(current["inputs"]==first["inputs"] and current["preceding"]==first["preceding"]
              and current["rgb"]==first["rgb"] and current["goal"]==first["goal"],"Changed policy inputs")
        if name!=spec.trained:
            check(current["calls"]==reference["calls"],"Changed inference budget")


def folders(pilot: bool) -> tuple:
    return (CACHE/"pilot",CACHE/"pilot") if pilot else (CACHE/"native",OUT)


@torch.inference_mode()
def collect(args) -> None:
    gpu = fit.bind()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    book = forecast.trained(gpu)
    table = motion.frames.groups()
    plan,_ = forecast.registered(gpu)
    config = design(gpu,table,plan)
    cache,out = folders(args.pilot)
    fit.clips.save(out/"design.json",config,args.verify)
    print("Locked RGB controls",sha(out/"design.json"),flush=True)
    stats = scale_stats(config["training"])
    scaler = motion.cached.restore(stats,digest(stats))
    _,processor = storage.tokens.preprocess()
    cells = {}
    with h5py.File(fit.clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        for w,keys in groups(table,args.pilot).items():
            inputs = {}
            for key in keys:
                source = physical.baseline(key,table[key])
                starts = source["starts"]
                records = physical.camera.inputs(restricted.selected(archive,starts),starts)
                check(digest(records[-1])==source["trace"]["initial_history_sha256"],"Changed first actions")
                inputs[key] = records
                cells[key] = dict(weight=w,origins=starts,arms={})
            for name,model,net in models(w,book):
                def solver(rgb,goal,previous):
                    return motion.solve(model,net,SPECS[name],processor,scaler,rgb,goal,previous)
                for key in keys:
                    receipt,item = physical.fork(solver,inputs[key],table[key]["draw"],stats,pool)
                    record = storage.retain(cache/key/(name+".npz"),item,args.verify)
                    cells[key]["arms"][name] = dict(receipt=receipt,arrays=record)
                    print("Submitted RGB control",key,name,flush=True)
                del model,net
            for key in keys:
                same_inputs(cells[key]["arms"])
            del inputs
    check(book==forecast.trained(gpu) and config==design(gpu,motion.frames.groups(),plan),
          "Different weights or simulator during evaluation")
    record = dict(design=sha(out/"design.json"),cells=cells)
    if args.pilot:
        fit.clips.save(out/"receipts.json",record,args.verify)
    else:
        forecast.seal(out/"receipts.json",record,args.verify)
    print("Verified RGB controls",len(cells),len(SPECS),flush=True)


if __name__=="__main__":
    collect(motion.launch(__doc__))
