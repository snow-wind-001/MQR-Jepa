"""Freeze local inverse controls from already observed per-slot Direct plans."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest
from experiments import mqr_jepa_arrival_memory as records
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_signed_stream as history
from mqr.jepa import local_inverse as model

CACHE = e1.DEFAULT_HOME/"cache/pusht-local-inverse"
OUTPUT = frames.OUT/"local_inverse_plans.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_local_inverse_protocol.md"
ARMS = model.MODES


def versions() -> dict:
    files = (Path(__file__), Path(model.__file__), PROTOCOL, Path(records.__file__), records.enc.OUTPUT,
             Path(history.__file__), Path(history.old.__file__), ROOT/"mqr/jepa/arrival_memory.py",
             ROOT/"mqr/jepa/temporal_planes.py", ROOT/"mqr/jepa/signed_control.py",
             ROOT/"analysis/mqr_jepa_temporal_planes.py", ROOT/"analysis/mqr_jepa_actor_control.py",
             ROOT/"analysis/mqr_jepa_intact_guarded.py", ROOT/"analysis/mqr_jepa_late_control.py",
             ROOT/"analysis/mqr_jepa_intact_recovery.py")
    return {str(f.resolve().relative_to(ROOT)): e1.sha256_file(f) for f in files}


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"),allow_pickle=False) as f:
        values = {k:f[k] for k in f.files}
    check({k:digest(v) for k,v in values.items()} == hashes, "Revised episode commands")
    return values


def visible(key: str, meta: dict) -> tuple[np.ndarray, ...]:
    fields = history.source(key,meta)
    slots, commands = history.old.before(key,fields,meta)
    start, path, goal = (fields[s] for s in ("start","path","goal"))
    check(np.allclose(goal[slots],goal[100:],rtol=1.e-4,atol=1.e-4), "Different goals")
    return (slots, np.stack((start[slots],start[100:]),1), goal[100:],
            np.stack((path[slots],path[100:]),1),np.stack((commands[slots],commands[100:]),1))


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    setup = versions()
    CACHE.mkdir(parents=True,exist_ok=True)
    inputs, parent = records.inputs()
    panels = {}
    for panel,weight,keys in history.batches(inputs):
        for key in keys:
            meta = inputs[key]
            slots, start, goal, path, commands = visible(key,meta)
            scale = float(np.sqrt(np.square(meta["scaler"][1]).mean()))
            trial = model.Episode(*(torch.as_tensor(a,device="cuda:0") for a in (start,goal,path,commands)),scale)
            arrays = {k:v.cpu().numpy() for k,v in model.plans(trial).items()}
            arrays["slots"] = slots
            y = arrays["physical"]
            check(np.array_equal(y[0],commands[:,1]) and (y[:,:,:10]==y[0,:,:10]).all() and
                  np.linalg.norm(y.astype(float)-y[0],axis=-1).max() < scale+1.e-6
                  and all(np.isfinite(v).all() for v in arrays.values()), "Illegal adjustment")
            hashes = {k:digest(v) for k,v in arrays.items()}
            target = CACHE/(key+".npz")
            if verify or target.exists():
                load(key,hashes)
            else:
                with target.open("xb") as f:
                    np.savez_compressed(f,**arrays)
            panels[key] = dict(arrays=hashes,weight=weight,draw=meta["draw"],panel=panel,replanned=len(slots))
    check(setup==versions() and len(panels)==36,"Missing or stale plans")
    frames.save(OUTPUT, dict(code=setup,gpu=gpu,panels=panels,arms=list(ARMS),parent=parent),verify)
    print("Checked local controllers",len(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args().verify)
