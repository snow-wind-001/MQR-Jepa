"""Offline, matched global feature probes. Never expose fitted readers to the policy."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_patch_measure as spatial
from analysis.mqr_jepa_intact_audit import TRAIN, check, read, digest
from mqr.jepa import content_probe

raw, fit, stream, clips = spatial.run, spatial.fit, spatial.stream, spatial.clips
sha = raw.sha
OUT, CACHE = stream.OUT/"global_predictions.json", stream.CACHE/"global"
FIELDS = ("z", "cls")
KERNELS = ("linear", "quadratic")
CONDITIONS = ("own", "original25", "shift25")


def design() -> dict:
    files = (Path(__file__), Path(spatial.__file__), raw.PROTOCOL, raw.OUT, stream.upstream.tokens.OUT,
             stream.data.OUT/"score.json", Path(content_probe.__file__), ROOT/"mqr/jepa/arrival_memory.py",
             ROOT/"analysis/mqr_jepa_patch_global.py", ROOT/"test_mqr_jepa_patch_global.py",
             ROOT/"analysis/mqr_jepa_predictor_probe.py", ROOT/"analysis/mqr_jepa_region.py")
    return {str(f.relative_to(ROOT)):sha(f) for f in files}


def labels(states: np.ndarray) -> np.ndarray:
    """Order directions as (cos, sin), consistent with the paired spatial measurement."""
    check(states.ndim == 3 and states.shape[2] == 7 and np.isfinite(states).all(),"Invalid pose labels")
    x = states.astype(np.float64)
    return np.concatenate((spatial.probe.axes(x), x[:,:,5:]),axis=-1)


def features(w: int, record: dict, field: str, registered: dict) -> tuple[np.ndarray,dict]:
    check(field in FIELDS and w in TRAIN, "Unknown feature or encoder")
    batches = registered["weights"][str(w)]["samples"]
    output = {}
    for part in ("probe","evaluation"):
        arrays = {k:[] for k in (CONDITIONS if part=="evaluation" else ("own",))}
        for key in stream.keys(part):
            original = fit.retrieve(stream.data.CACHE/str(w)/(key+".npz"),batches[key]["values"])
            v = original["original" if field=="z" else "cls"]
            arrays["own"].append(v)
            if part=="evaluation":
                ref = raw.filename(w,key,"reference").with_suffix(".npz")
                extra = fit.retrieve(ref,record[key]["reference"])
                for k in CONDITIONS[1:]:
                    arrays[k].append(extra[k+"_"+field])
        output[part] = {k:np.concatenate(v) for k,v in arrays.items()}
        for k,values in output[part].items():
            check(values.shape == (stream.SETTINGS[part],11 if k=="own" else 1,192)
                  and values.dtype==np.float32 and np.isfinite(values).all(), "Wrong global inputs")
    return output["probe"]["own"], output["evaluation"]


def train(x: np.ndarray, y: np.ndarray, test: dict, method: str, device: str) -> dict:
    """One normal-layout fit for all conditions, with simultaneous wrong-label predictions."""
    check(method in KERNELS and set(test)==set(CONDITIONS), "Changed measurement family")
    def tensor(v):
        return torch.as_tensor(v,dtype=torch.float64,device=device)
    probe = content_probe.Probe.fit(tensor(x), tensor(y),method)
    return {k:probe.predict(tensor(v)).cpu().numpy() for k,v in test.items()}


def collect(verify: bool) -> None:
    gpu = fit.bind()
    receipt = spatial.inventory()
    _,_,tokens = stream.upstream.inputs()
    check(receipt["gpu"] == gpu == tokens["gpu"], "Wrong GPU")
    support = labels(spatial.scoring("probe"))
    report = dict(gpu=gpu,design=design(),support=digest(support),records={})
    for w in TRAIN:
        for name in FIELDS:
            x,query = features(w,receipt["records"][str(w)],name,tokens)
            for method in KERNELS:
                tag = f"{w}-{name}-{method}"
                predictions = train(x,support,query,method,fit.DEVICE)
                report["records"][tag] = fit.retain(CACHE/(tag+".npz"),predictions,verify)
                print("Submitted global probe", tag, flush=True)
    check(design()==report["design"], "Changed offline probe inputs")
    clips.save(OUT,report,verify)
    print("Verified global predictions",len(report["records"]),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    collect(cli.parse_args().verify)
