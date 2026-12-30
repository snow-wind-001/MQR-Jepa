"""Commit online bounded forecasts and the unmodified actor's responses before scoring."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_causal_rotation as backend
from mqr.jepa import trajectory_guard as guard

old = backend.old
OUTPUT = old.frames.OUT/"trajectory_guard.json"
CACHE = old.enc.HOME/"cache/pusht-trajectory-guard"
PROTOCOL = ROOT/"analysis/mqr_jepa_trajectory_guard_protocol.md"


def versions() -> dict:
    files = (Path(__file__),Path(guard.__file__),PROTOCOL,ROOT/"test_mqr_jepa_trajectory_guard.py",
             ROOT/"analysis/mqr_jepa_causal_rotation.py")
    return {**backend.versions(),**{str(p.relative_to(ROOT)):old.e1.sha256_file(p) for p in files}}


@torch.inference_mode()
def predict(model, example: dict, base: np.ndarray) -> tuple:
    def tensor(v):
        return torch.as_tensor(v,device=old.metric.DEVICE)
    z,g,u = [tensor(example[k][100:]) for k in ("start","goal","commands")]
    check(np.array_equal(base[:,:,0],example["path"][100:]),"Distorted initial reference")
    forecast,status,cost = guard.sequence(z,tensor(base),old.NAMES)
    actions = []
    for i in range(4):
        block = old.prior.actor(model,forecast[:,i].transpose(0,1),g,u[:,i],i+1)
        check(float((block[0]-u[:,i+1]).abs().max())<1.e-4,"Original actor drift")
        actions.append(block.transpose(0,1))
    return dict(forecast=forecast.cpu().numpy(),action=torch.stack(actions,1).cpu().numpy(),
                status=status.cpu().numpy()),cost


def run(verify: bool) -> None:
    gpu = old.e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context
    import stable_worldmodel as swm

    setup = versions()
    receipt = read(old.OUTPUT)
    check(receipt["code"]==old.versions() and receipt["gpu"]==gpu and receipt["methods"]==list(old.NAMES)
          and len(receipt["records"])==36,"Unexpected parent input")
    table = old.prior.inputs()[0]
    records = {}
    CACHE.mkdir(exist_ok=True,parents=True)
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            policy = old.e1.checkpoint(old.enc.HOME,"pusht",weight)
            sha = old.e1.sha256_file(old.enc.HOME/"checkpoints"/policy)
            model = swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to(old.metric.DEVICE)
            for key,meta in sorted(table.items()):
                if meta["weight"]!=weight or meta["panel"]=="source":
                    continue
                check(meta["checkpoint"]==sha,"Different actor")
                obs = backend.cached(old.enc.CACHE,key,meta["sha256"],("start","goal","commands","path"))
                p = backend.cached(old.CACHE,key,receipt["records"][key]["arrays"],("forecast",))
                arrays,sizes = predict(model,obs,p["forecast"])
                check(all(np.isfinite(v).all() for v in arrays.values()),"Nonfinite forecast")
                hashes = backend.archive.store(CACHE/(key+".npz"),arrays,verify)
                records[key] = dict(panel=meta["panel"],weight=weight,draw=meta["draw"],sizes=sizes,arrays=hashes)
                print("Committed trajectory guard",key,flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(setup==versions() and set(records)==set(receipt["records"]),"Incomplete trajectories")
    old.frames.save(OUTPUT,dict(code=setup,methods=list(guard.NAMES),records=records,gpu=gpu),verify)
    print("Verified trajectory guard",len(records))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    run(p.parse_args().verify)
