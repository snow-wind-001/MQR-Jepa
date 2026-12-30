"""Supply the frozen JEPA trajectory of five distinct 25-action windows per source."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_arrival_observer as old

data,fit,clips,tokens = old.data,old.fit,old.clips,old.tokens
OUT,CACHE = data.OUT/"object",data.CACHE/"object"
PROTOCOL = ROOT/"analysis/mqr_jepa_object_forecast_protocol.md"
PARTS = ("fit","evaluation")
MICRO = 64
sha = old.e1.sha256_file


def version() -> dict:
    files = (Path(__file__),Path(tokens.__file__),Path(fit.__file__),Path(fit.pf.__file__),
             Path(data.__file__),PROTOCOL,ROOT/"test_mqr_jepa_object_windows.py",
             data.OUT/"clips.json",data.OUT/"raw.json",tokens.OUT)
    return {str(k.relative_to(ROOT)):sha(k) for k in files}


def keys(part: str) -> list[str]:
    check(part in PARTS,"Undeclared diagnostic sources")
    return [k for k,_ in data.batches() if k.startswith(part+"-")]


def pack(z: np.ndarray,u: np.ndarray) -> tuple:
    """Select z(t) and only u[t:t+25] at t=5,10,15,20,25 in source-major order."""
    check(z.shape==(len(z),11,192) and u.shape==(len(z),10,10) and z.dtype==u.dtype==np.float32,
          "Incorrect episode structure")
    windows = np.stack([u[:,t:t+5] for t in range(1,6)],axis=1)
    return z[:,1:6].copy().reshape(-1,192),windows.reshape(-1,5,10)


def source(w: int,key: str,raw: dict,panel: dict) -> tuple[np.ndarray,np.ndarray]:
    check(w in TRAIN and any(key in keys(part) for part in PARTS),"Unknown source or weight")
    stored = fit.retrieve(data.CACHE/str(w)/(key+".npz"),panel["samples"][key]["values"])
    u = clips.load(data.CACHE/"command"/(key+".npy"),raw["samples"][key]["command"])
    return stored["original"],u


def path(w: int,key: str) -> Path:
    return CACHE/"prefix"/str(w)/(key+".npy")


def inventory() -> dict:
    book = read(OUT/"windows.json")
    check(book["design"]==version() and set(book["records"])==set(map(str,TRAIN)) and book["micro"]==MICRO
          and all(set(v)==set(keys("fit")+keys("evaluation")) for v in book["records"].values()),
          "Missing or changed contact windows")
    return book


@torch.inference_mode()
def predict(model,reference,z: np.ndarray,u: np.ndarray,probe: bool) -> np.ndarray:
    """Cross-check all forecast contexts and the absence of future action leakage."""
    x,a = pack(z,u)
    results = []
    for i in range(0,len(x),MICRO):
        start,prefix = [torch.from_numpy(t[i:i+MICRO]).to(fit.DEVICE) for t in (x,a)]
        rollout = tokens.forecast(model,start,prefix)
        check(torch.equal(rollout,reference.imagine(model,start,prefix)), "Independent rollout disagreement")
        if probe and not i:
            changed = prefix.clone()
            changed[:,1:] = -prefix[:,1:]+1.
            check(torch.equal(rollout[:,0],tokens.forecast(model,start,changed)[:,0]),
                  "First JEPA output depends on later actions")
            changed = prefix.clone()
            changed[:,-1].add_(.25)
            other = tokens.forecast(model,start,changed)
            check(torch.equal(rollout[:,:4],other[:,:4]) and not torch.equal(rollout[:,4],other[:,4]),
                  "Incorrect action alignment")
        results.append(rollout.cpu().numpy())
    values = np.concatenate(results).reshape(len(z),5,5,192)
    check(np.isfinite(values).all() and values.dtype==np.float32,"Invalid forecast")
    return values


def restore(w: int,key: str,book: dict,z: np.ndarray,u: np.ndarray) -> np.ndarray:
    x,a = pack(z,u)
    record = book["records"][str(w)][key]
    check(record["initial"]==digest(x) and record["commands"]==digest(a),"Forecast misalignment")
    values = clips.load(path(w,key),record["rollout"])
    check(values.shape==(len(z),5,5,192) and values.dtype==np.float32,"Incorrect trajectory")
    return values


def zero_command(u: np.ndarray,scale: dict) -> np.ndarray:
    """Zero in physical units, not a zero vector in normalized coordinates."""
    raw = -np.asarray(scale["mean"],dtype=float)/np.asarray(scale["std"],dtype=float)
    check(raw.shape==(2,) and np.isfinite(raw).all(),"Missing normalization")
    return np.broadcast_to(np.tile(raw.astype(np.float32),5),u.shape).copy()


def counterfactual(w: int,key: str,book: dict) -> np.ndarray:
    check(key in keys("evaluation"),"Counterfactual is diagnostic only")
    record = book["records"][str(w)][key]
    v = clips.load(path(w,key+"-idle"),record["idle"])
    check(v.dtype==np.float32 and v.shape[1:]==(5,5,192) and np.isfinite(v).all(),"Corrupt idle trajectory")
    return v


def run(verify: bool,pilot: bool) -> None:
    from sdpa_policy import sdpa_kernel_context

    gpu = fit.bind()
    cfg,raw,tape = old.inputs()
    check(tape["gpu"]==gpu,"Unexpected GPU")
    book = dict(design=version(),gpu=gpu,micro=MICRO,records={})
    reference = tokens.PredictorFusion("frozen").eval().to(fit.DEVICE)
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            panel = tape["weights"][str(w)]
            model = fit.checkpoint(w,panel)
            initial = fit.hashes(model)
            records = book["records"][str(w)] = {}
            for part in PARTS:
                total = 0
                for key in keys(part):
                    z,u = source(w,key,raw,panel)
                    v = predict(model,reference,z,u,key=="fit-000")
                    if pilot:
                        print("Verified contact prefix pilot",w,len(v)*5,flush=True)
                        return
                    x,a = pack(z,u)
                    records[key] = dict(initial=digest(x),commands=digest(a),
                                        rollout=clips.array(path(w,key),v,verify))
                    if part=="evaluation":
                        empty = zero_command(u,cfg["normalization"])
                        idle = predict(model,reference,z,empty,False)
                        records[key]["idle"] = clips.array(path(w,key+"-idle"),idle,verify)
                    total += len(z)
                    print("Checked object forecasts",w,key,flush=True)
                check(total==data.PARTS[part],"Incomplete times")
            check(initial==fit.hashes(model),"Frozen model updated")
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(version()==book["design"],"Changed frozen model inputs")
    clips.save(OUT/"windows.json",book,verify)
    print("Verified object conditions",len(TRAIN),sum(data.PARTS[p]*5 for p in PARTS),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot)
