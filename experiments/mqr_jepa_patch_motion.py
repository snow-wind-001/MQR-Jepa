"""Fit the image-plane actuator response without any pose or reward labels."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_region_union as rgb
from experiments import mqr_jepa_predictor_fusion as frozen
from mqr.jepa import patch_motion as pm

data, clips, sha = rgb.data, rgb.data.clips, rgb.sha
PROTOCOL = ROOT/"analysis/mqr_jepa_patch_motion_protocol.md"
OUT, CACHE = data.OUT/"spatial"/"motion",data.CACHE/"spatial"/"motion"
METHODS = ("total","boundary","boundary25","full")


def version() -> dict:
    files = (Path(__file__),Path(pm.__file__),PROTOCOL,ROOT/"test_mqr_jepa_patch_motion.py",
             ROOT/"analysis/mqr_jepa_patch_motion.py",data.OUT/"clips.json",data.OUT/"raw.json",
             rgb.OUT/"design.json",rgb.OUT/"measurements.json")
    return {str(f.relative_to(ROOT)):sha(f) for f in files}


def dataset(part: str) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Only designated episode numbers, preserving each source's full trajectory."""
    check(part in ("fit","evaluation"), "Unexpected input group")
    config,raw = rgb.inputs()
    design = read(data.OUT/"clips.json")
    masks = read(rgb.OUT/"measurements.json")
    check(config==read(rgb.OUT/"design.json") and masks["source"]==sha(rgb.OUT/"design.json"),
          "Changed teacher")
    cmd,features = [],[]
    for k,sl in data.batches():
        if not k.startswith(part+"-"):
            continue
        a = clips.load(data.CACHE/"command"/(k+".npy"),raw[k]["command"])
        m = clips.load(rgb.CACHE/(k+".npy"),masks["samples"][k])
        check(len(a)==len(m)==sl.stop-sl.start and np.isfinite(m).all(), "Misaligned sources")
        cmd.append(a)
        features.append(m[:,:,0])
    x = np.concatenate(cmd).reshape(-1,50,2).astype(float)
    mean,std = (np.array(design["normalization"][k]) for k in ("mean","std"))
    u = x*std+mean
    p = np.concatenate(features)
    check(len(p)==len(u)==data.PARTS[part] and p.shape[1:]==(11,9) and np.isfinite(u).all(),
          "Incomplete input")
    return u,p[:,:,:2].copy(),p[:,:,7].astype(bool)


def examples(part: str,device: str) -> pm.Examples:
    return pm.examples(*(torch.from_numpy(v).to(device) for v in dataset(part)))


def inputs() -> dict:
    settings = read(OUT/"fit.json")
    check(settings["version"]==version() and set(settings["coefficients"])==set(METHODS),
          "Unverified response")
    return settings


def fit(verify: bool) -> None:
    gpu = frozen.bind()
    spec = version()
    train = examples("fit",frozen.DEVICE)
    weights = {k:pm.fit(train,k) for k in METHODS}
    pm.Motion(*weights["boundary"].tolist())
    book = dict(version=spec,gpu=gpu,coefficients={k:v.tolist() for k,v in weights.items()},
                visible=digest(train.valid.cpu().numpy()),sources=len(train.total))
    clips.save(OUT/"fit.json",book,verify)
    held = examples("evaluation",frozen.DEVICE)
    outputs = {}
    for method,theta in weights.items():
        x,y,v = pm.design(held,method)
        pred = x@theta
        check(pred.shape==y.shape and torch.isfinite(pred).all(), "Mismatched outputs")
        outputs[method] = pred.cpu().numpy()
    check(version()==spec, "Changed inputs")
    record = frozen.retain(CACHE/"predictions.npz",outputs,verify)
    clips.save(OUT/"submissions.json",dict(fit=sha(OUT/"fit.json"),rows=record),verify)
    print("Verified displacement submissions",len(train.total),len(held.total),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    fit(cli.parse_args().verify)
