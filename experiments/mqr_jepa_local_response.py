"""Submit matched first and second imagination/feedback variants for local PushT replay."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_local_inverse as previous
from experiments import mqr_jepa_pusht_arrivals as frames
from mqr.jepa import local_response as model

CACHE = previous.CACHE.with_name("pusht-local-response")
OUTPUT = frames.OUT/"local_response_plans.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_local_response_protocol.md"
ARMS = ("frozen",*model.CONFIG)


def versions() -> dict:
    extra = (Path(__file__),Path(model.__file__),previous.OUTPUT,PROTOCOL,ROOT/"analysis/mqr_jepa_local_inverse.py")
    return {**previous.versions(),**{str(p.relative_to(ROOT)):previous.e1.sha256_file(p) for p in extra}}


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"),allow_pickle=False) as f:
        values = {k:f[k] for k in f.files}
    check({k:digest(v) for k,v in values.items()}==hashes,"Different local response plans")
    return values


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = previous.e1.bind_gpu()
    setup = versions()
    inputs, parent = previous.records.inputs()
    old = read(previous.OUTPUT)
    check(old["code"]==previous.versions() and old["parent"]==parent and old["gpu"]==gpu,"Unverified original")
    CACHE.mkdir(parents=True,exist_ok=True)
    mapping = dict(frozen="frozen",both="imagined",both_feedback="adaptive",first_feedback="first",second="second")
    panels = {}
    for key,row in old["panels"].items():
        old_array = previous.load(key,row["arrays"])
        meta = inputs[key]
        slots, start, goal, path, commands = previous.visible(key,meta)
        scale = float(np.sqrt(np.square(meta["scaler"][1]).mean()))
        trial = model.Episode(*(torch.as_tensor(a,device="cuda:0") for a in (start,goal,path,commands)),scale)
        arrays = {k:v.cpu().numpy() for k,v in model.all_plans(trial).items()}
        arrays["slots"] = slots
        for name,ref in mapping.items():
            i,j = ARMS.index(name),previous.ARMS.index(ref)
            check(np.array_equal(arrays["physical"][i],old_array["physical"][j]) and
                  np.array_equal(arrays["requested"][i],old_array["requested"][j]),"Prior formula changed "+name)
        y = arrays["physical"]
        for i,cfg in enumerate(model.CONFIG.values(),1):
            check((y[i,:,:25-cfg.tail]==y[0,:,:25-cfg.tail]).all(),"Early modification")
        check(np.linalg.norm(y.astype(float)-y[0],axis=3).max()<scale+1.e-6
              and all(np.isfinite(v).all() for v in arrays.values()),"Unbounded correction")
        hashes = {k:digest(v) for k,v in arrays.items()}
        target = CACHE/(key+".npz")
        if verify or target.exists():
            load(key,hashes)
        else:
            with target.open("xb") as f:
                np.savez_compressed(f,**arrays)
        panels[key] = dict(row,arrays=hashes)
    check(len(panels)==36 and versions()==setup,"Incomplete study")
    frames.save(OUTPUT,dict(code=setup,gpu=gpu,arms=list(ARMS),panels=panels,
                            config={k:asdict(v) for k,v in model.CONFIG.items()}),verify)
    print("Frozen local response",len(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args().verify)
