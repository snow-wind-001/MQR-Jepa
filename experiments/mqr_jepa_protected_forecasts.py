"""Submit image codes and command-conditioned forecasts before accessing physical labels."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_protected_training as fit
from experiments import mqr_jepa_spatial_content as spatial

rgb, storage, sha = fit.rgb, fit.storage, fit.sha
OUT, CACHE = fit.proof.OUT/"forecasts", fit.CACHE.parent/"forecasts"
BASES, PRIMARY = spatial.BASES, fit.PRIMARY


def design(gpu: str) -> dict:
    files = (Path(__file__), Path(spatial.__file__), fit.OUT/"checks.json", fit.OUT/"training.json",
             ROOT/"analysis/mqr_jepa_protected_forecasts.py", ROOT/"test_mqr_jepa_protected_forecasts.py",
             ROOT/"analysis/mqr_jepa_protected_forecasts_protocol.md", ROOT/"analysis/mqr_jepa_rgb_content.py",
             ROOT/"analysis/mqr_jepa_spatial_content.py", ROOT/"analysis/mqr_jepa_predictor_content.py",
             ROOT/"analysis/mqr_jepa_predictor_forecasts.py", ROOT/"analysis/mqr_jepa_projection_precision.py")
    return dict(code={**fit.design(gpu)["code"], **{str(p.relative_to(ROOT)):sha(p) for p in files}},
                training=sha(fit.OUT/"design.json"), original=spatial.FROZEN, weights=list(TRAIN),
                methods=list(fit.RECIPES), primary=PRIMARY, baselines=list(BASES), step=128,
                inputs=list(rgb.PARTS), arms=list(rgb.ARMS), interventions=list(rgb.MEMORY), micro=rgb.MICRO)


def trained(gpu: str) -> dict:
    book = rgb.verified(fit.OUT/"training.json")
    audit = rgb.verified(fit.OUT/"checks.json")
    check(book["design"]==sha(fit.OUT/"design.json") and read(fit.OUT/"design.json")==fit.design(gpu)
          and audit["training"]==sha(fit.OUT/"training.json")
          and set(audit["checks"])==set(book["receipts"])==set(map(str, TRAIN))
          and all(set(r)==set(fit.RECIPES) for r in (*book["receipts"].values(), *audit["checks"].values())),
          "Incomplete or unverified protected models")
    return book


def normalization() -> dict:
    source = read(fit.inputs.OUT/"references.json")
    arrays = storage.retrieve(fit.inputs.CACHE/"references.npz", source["arrays"])
    return {k:arrays[k] for k in ("center","denominator")}


def path(w: int, name: str) -> Path:
    return CACHE/f"s{w}-{name}.npz"


def inputs(samples: dict) -> dict:
    return {part:{k:digest(x) for k,x in values.items()} for part,values in samples.items()}


def initial(data: dict, reference: dict) -> None:
    """Pilot only. No action or initial memory may affect the neutral predictor."""
    z = data["evaluation_h"]
    hold = np.repeat(z[:,:1],7,axis=1)
    for k,v in data.items():
        if k in (*rgb.ARMS,*rgb.MEMORY):
            check(np.array_equal(v,hold),"Untrained prediction changed")
        else:
            check(np.array_equal(v,data[k.split("_")[0]+"_h"]) and
                  digest(v)==reference.setdefault(k,digest(v)),"Different initial image codes")


@torch.inference_mode()
def collect(args) -> None:
    check(not args.resume,"Whole panels only")
    gpu = fit.old.bind()
    from sdpa_policy import sdpa_kernel_context

    plan,raw = rgb.registered(gpu)
    if not args.pilot:
        book,spec = trained(gpu),design(gpu)
        fit.clips.save(OUT/"design.json",spec,args.verify)
    data = normalization()
    samples = rgb.probe_inputs(raw,args.pilot)
    record = dict(inputs=inputs(samples),models={})
    if not args.pilot:
        record.update(design=sha(OUT/"design.json"),origins=plan["windows"][4096:])
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if args.pilot else TRAIN:
            panel = record["models"][str(w)] = {}
            start = {}
            for name in fit.RECIPES:
                if args.pilot:
                    model,net,_ = fit.build(w,name,data,fit.DEVICE)
                    model.eval().requires_grad_(False)
                    net.eval().requires_grad_(False)
                else:
                    model,net,_ = fit.restore(w,name,data,book)
                values = rgb.collect(model,net,samples,plan["normalization"],name==PRIMARY,fit.DEVICE)
                if args.pilot:
                    initial(values,start)
                else:
                    panel[name] = storage.retain(path(w,name),values,args.verify)
                print("Submitted protected forecasts",w,name,flush=True)
                del model,net,values
            gc.collect()
            torch.cuda.empty_cache()
    if not args.pilot:
        check(spec==design(gpu) and book==trained(gpu),"Changed inputs during prediction")
        rgb.seal(OUT/"receipts.json",record,args.verify)
    print("Verified protected forecasts",len(record["models"]),flush=True)


if __name__=="__main__":
    collect(fit.baseline.options())
