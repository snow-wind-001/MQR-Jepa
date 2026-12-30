"""Cross per-block memory retention and JEPA motion input in a frozen native PushT controller."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,read
from experiments import mqr_jepa_contact_live as live

base,fit,sha,clips = live.base,live.fit,live.sha,live.clips
cp,online = live.cp,live.online
OUT,CACHE = live.OUT/"factors",live.CACHE/"factors"
MODELS = ("ring","gru","local_ring","local_gru")
CELLS = ("K","R","N","X")
SPECS = {k+"_"+c:(k,c) for k in MODELS for c in CELLS}
ARMS = ("direct","late",*SPECS)
PRIOR = dict(direct="direct",late="late",ring_K="frozen",local_ring_K="local_ring",
             local_gru_K="local_gru",local_ring_R="local_ring_reset",local_ring_N="local_ring_no_dream")


def locations(pilot: bool) -> tuple[Path,Path]:
    return (CACHE/"pilot",OUT/"pilot") if pilot else (CACHE,OUT)


def design(gpu: str) -> dict:
    paths = (Path(__file__),Path(live.__file__),live.OUT/"receipts.json",live.OUT/"outcomes.json",
             ROOT/"analysis/mqr_jepa_contact_live.py",ROOT/"analysis/mqr_jepa_contact_factors.py",
             ROOT/"analysis/mqr_jepa_contact_factors_protocol.md",ROOT/"test_mqr_jepa_contact_factors.py",
             ROOT/"analysis/mqr_jepa_predictor_source_signs.py",ROOT/"analysis/mqr_jepa_predictor_confirmation.py")
    files = {**live.versions(),**{str(f.relative_to(ROOT)):sha(f) for f in paths}}
    return dict(gpu=gpu,code=files,arms=list(ARMS),prior=PRIOR,primary="local_ring")


@torch.no_grad()
def branch(plan: online.Plan, motion, model: torch.nn.Module, condition: str) -> dict:
    """Suppress future-latent differences only at the contact network, after Direct planned."""
    if condition not in CELLS:
        raise ValueError("Unknown contact condition")
    method = "reset" if condition in ("R","X") else "keep"
    dz = cp.od.increments(plan.initial,plan.path)
    if condition in ("N","X"):
        dz = torch.zeros_like(dz)
    linear = cp.linearize(model,plan.image,plan.goal,plan.previous[:,-1],plan.nominal,plan.initial,
                          dz,motion,plan.limit,method)
    step = cp.adjust(linear,plan.nominal,plan.actuator(motion),plan.limit)
    issued = cp.combine(plan.nominal,step.command)
    path,_ = online.geometry(plan,issued,motion)
    arrival = model(path,dz.double(),method=method).pose[:,-1]
    return live.cpu(dict(issued=issued,forecast=arrival,**linear._asdict(),**step._asdict()))


def incoming(plan: online.Plan, motion, nets: dict, learners: dict) -> tuple:
    check(not learners and set(MODELS)<=set(nets),"Frozen factorial comparison required")
    return {},{name:branch(plan,motion,nets[net],cell) for name,(net,cell) in SPECS.items()}


def match(key: str, record: dict, past: dict) -> None:
    path = live.OUT/"cells"/(key+".json")
    check(sha(path)==past[key],"Changed earlier controller")
    old = read(path)
    check(set(record["arms"])==set(ARMS) and set(record["proposals"])==set(SPECS) and not record["stats"]
          and all(record[k]==old[k] for k in ("origins","scale","limit","call","initial")),
          "Changed public prefix or methods")
    for k,v in PRIOR.items():
        check(record["arms"][k]==old["arms"][v],"Changed old physical trajectory "+k)


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    check(1<=args.workers<=8,"Invalid pool")
    return args


@torch.no_grad()
def collect(args) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = base.e1.bind_gpu()
    cv2.setNumThreads(1)
    cache,out = locations(args.pilot)
    config = design(gpu)
    clips.save(out/"design.json",config,args.verify)
    print("Locked contact factors",sha(out/"design.json"),flush=True)
    table = live.old.observer.frames.groups()
    prior = read(live.OUT/"receipts.json")["cells"]
    book = dict(design=sha(out/"design.json"),cells={})
    with h5py.File(clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        for c in live.batches(gpu,args.pilot):
            for key in c.keys:
                # Restrict the substitution to this single-process caller of the existing native runner.
                with patch.object(live,"NAMES",ARMS),patch.object(live,"incoming",incoming):
                    record = live.cell(c,archive,pool,key,table[key],{},cache,args.verify)
                match(key,record,prior)
                path = out/"cells"/(key+".json")
                clips.save(path,record,args.verify)
                book["cells"][key] = sha(path)
                print("Submitted contact factors",key,flush=True)
    check(len(book["cells"])==(2 if args.pilot else 36) and config==design(gpu),"Changed contact grid")
    clips.save(out/"receipts.json",book,args.verify)
    print("Verified contact factors",len(book["cells"]),len(ARMS),flush=True)


if __name__=="__main__":
    collect(options())
