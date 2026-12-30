"""Read only the previously selected PushT image clips. Compute fixed RGB references on fit."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.fft import dctn
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_predictor_fusion as fit
from mqr.jepa import visual_content as visual

clips,e1,sha = fit.clips,fit.e1,fit.e1.sha256_file
OUT,CACHE = clips.OUT/"rgb",clips.CACHE/"rgb"
FILES = ("pixels","command","previous")


def signature(x: np.ndarray) -> str:
    """Match the existing shape-aware signature without copying a multi-GB RGB array."""
    h = sha256(f"{x.dtype.str}:{x.shape}:".encode())
    h.update(memoryview(np.ascontiguousarray(x)).cast("B"))
    return h.hexdigest()


def sources() -> dict:
    paths = [Path(__file__),Path(visual.__file__),ROOT/"test_mqr_jepa_visual_content.py",
             clips.OUT/"clips.json",clips.OUT/"raw.json",Path(fit.tokens.__file__),
             ROOT/"mqr/jepa/predictive_memory.py"]
    return {**fit.sources(),**{str(p.relative_to(ROOT)):sha(p) for p in paths}}


def reference(x: np.ndarray) -> np.ndarray:
    """Check the spatial projection by direct integer block sums and SciPy."""
    blocks = x.reshape(-1,16,14,16,14,3).sum((2,4))/(14.*14.*255.)
    z = dctn(blocks,axes=(1,2),norm="ortho")[:,:8,:8].transpose(0,3,1,2)
    return z.reshape(*x.shape[:2],192)


def raw_part(raw: dict, split: str, first_only: bool=False) -> dict:
    check(split in clips.PARTS and (not first_only or split=="fit"),"Unexpected training source")
    n = clips.BATCH if first_only else clips.PARTS[split]
    arrays = {}
    at = 0
    for key,section in clips.batches():
        if not key.startswith(split+"-"):
            continue
        count = section.stop-section.start
        for field in FILES:
            value = clips.load(clips.CACHE/field/(key+".npy"),raw["samples"][key][field])
            check(len(value)==count and (field=="pixels" or np.isfinite(value).all()),"Changed image batch")
            if field not in arrays:
                arrays[field] = np.empty((n,*value.shape[1:]),value.dtype)
            arrays[field][at:at+count] = value
        at += count
        if first_only:
            break
    check(at==n and arrays["pixels"].shape==(n,8,224,224,3) and arrays["pixels"].dtype==np.uint8
          and arrays["command"].shape==arrays["previous"].shape==(n,8,10)
          and np.array_equal(arrays["command"][:,:-1],arrays["previous"][:,1:]),"Broken image alignment")
    return arrays


def normalize(x: np.ndarray) -> torch.Tensor:
    """CPU ImageNet transform for native-resolution frames, checked against both upstream paths."""
    import stable_pretraining as spt
    stat = spt.data.dataset_stats.ImageNet
    source = torch.from_numpy(x).permute(0,1,4,2,3).float()
    mean,std = [torch.tensor(stat[k]).view(1,1,3,1,1) for k in ("mean","std")]
    return (source.mul_(1./255.).sub_(mean).div_(std)).contiguous()


def build(verify: bool) -> None:
    plan,raw = fit.tokens.records()
    config = sources()
    data = raw_part(raw,"fit")
    pixels = data["pixels"]
    transform,processor = fit.tokens.preprocess()
    error,values = 0.,[]
    for i in range(0,len(pixels),clips.BATCH):
        images = pixels[i:i+clips.BATCH]
        x = visual.image_code(images)
        error = max(error,float(np.max(abs(x-reference(images)))))
        values.append(x)
        check(torch.equal(normalize(images[:1]),fit.tokens.images(images[:1],transform,processor)),
              "Mismatched upstream normalization")
    code = np.concatenate(values)
    scale = visual.ImageScale.fit(code)
    target = scale.transform(code)
    check(error<2.e-12 and abs((target.astype(float)**2).mean()-1.)<1.e-6,"Incorrect spatial transform")
    save = fit.retain(CACHE/"references.npz",dict(center=scale.center,denominator=scale.denominator,
                                                target=target),verify)
    check(config==sources(),"Data processing changed")
    clips.save(OUT/"references.json",dict(code=config,training=plan["windows"][:4096],arrays=save,
               inputs={k:signature(v) for k,v in data.items()},max_error=error),verify)
    print("Verified raw training clips",len(target),target.shape[1],flush=True)


def load(pilot: bool=False) -> dict:
    record = read(OUT/"references.json")
    plan,raw = fit.tokens.records()
    check(record["code"]==sources() and record["training"]==plan["windows"][:4096],"Changed training records")
    arrays = raw_part(raw,"fit",pilot)
    labels = fit.retrieve(CACHE/"references.npz",record["arrays"])
    if not pilot:
        check({k:signature(v) for k,v in arrays.items()}==record["inputs"],"Changed fitting data")
    arrays["target"] = labels["target"][:len(arrays["pixels"])]
    return arrays


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    build(cli.parse_args().verify)
