"""Audit and cache spatial outputs of the original frozen PushT encoder."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read, digest
from experiments import mqr_jepa_arrival_observer as upstream
from mqr.jepa import region_patches as rp

data, fit, e1, clips = upstream.data, upstream.fit, upstream.e1, upstream.clips
PROTOCOL = ROOT/"analysis/mqr_jepa_patch_content_protocol.md"
OUT, CACHE = data.OUT/"spatial", data.CACHE/"spatial"
SETTINGS = dict(fit=256, probe=381, evaluation=371)


def keys(part: str) -> list:
    check(part in SETTINGS, "Invalid partition")
    entries = [(k, group) for k,group in data.batches() if k.startswith(part+"-")]
    offset = entries[0][1].start
    selected = [k for k,group in entries if group.stop-offset <= SETTINGS[part]]
    check(entries[len(selected)-1][1].stop == offset+SETTINGS[part], "Partition is not shard-aligned")
    return selected


def versions() -> dict:
    files = (PROTOCOL, Path(__file__), Path(rp.__file__), ROOT/"test_mqr_jepa_patch_tokens.py",
             Path(upstream.tokens.__file__), Path(fit.__file__), upstream.tokens.OUT)
    return {str(p.relative_to(ROOT)):e1.sha256_file(p) for p in files}


def filename(w: int, name: str, stage: str) -> Path:
    return CACHE/str(w)/(name+"-"+stage+".npy")


@torch.inference_mode()
def geometry(encoder, batch: torch.Tensor, early: torch.Tensor) -> dict:
    """Check raw tensor layout and token index without inverting a dimension reduction."""
    pixel = batch[:1]
    parts = rp.patchify(pixel)
    check(torch.equal(rp.fold(parts), pixel), "Patch index error")
    conv = encoder.embeddings.patch_embeddings.projection
    check(tuple(conv.stride) == tuple(conv.kernel_size) == (14,14)
          and tuple(conv.padding) == (0,0), "Unsupported input projection")
    other = parts.double() @ conv.weight.flatten(1).double().T
    if conv.bias is not None:
        other += conv.bias.double()
    difference = float((other-early[:1]).abs().max())
    check(difference < 1.e-4, "Independent input projection mismatch")
    impulse = torch.zeros((2,3,224,224), device=pixel.device, dtype=pixel.dtype)
    impulse[1,1,8*14+2,3*14+9] = 1.
    result = encoder.embeddings.patch_embeddings(impulse)
    changed = torch.nonzero((result[0] != result[1]).any(-1)).flatten().tolist()
    check(changed == [8*16+3], "Physical and sequence indices differ")
    return dict(error=difference, observed=changed, rgb=digest(pixel.cpu().numpy()))


@torch.inference_mode()
def encode(model, batch: torch.Tensor, projection: torch.Tensor, test: bool) -> tuple:
    """Run only one upstream encoding and capture all three reference coordinates."""
    n, frames = batch.shape[:2]
    image = batch.flatten(0,1)
    with rp.capture(model.encoder) as calls:
        z = model.encode(dict(pixels=batch))["emb"]
    check(len(calls["early"]) == len(calls["late"]) == 1, "Extra image forward")
    a, b, c = rp.strip(calls, 0, n*frames)
    check(z.shape == (n,frames,192) and torch.equal(model.projector(c).reshape_as(z), z),
          "Wrong upstream projector inputs")
    pixels = rp.patchify(image)
    check(torch.equal(image, rp.fold(pixels)), "Loss of physical pixels")
    random = pixels @ projection
    tokens = {name:tensor.half().reshape(n,frames,256,192).cpu().numpy()
              for name,tensor in zip(rp.STAGES, (a,b,random), strict=True)}
    alignment = geometry(model.encoder, image, a) if test else None
    return tokens, c.reshape_as(z).cpu().numpy(), z.cpu().numpy(), alignment


def get(w: int, name: str, signature: dict, stage: str) -> np.ndarray:
    values = clips.load(filename(w, name, stage), signature[stage])
    check(values.ndim == 4 and values.dtype == np.float16 and values.shape[2:] == (256,192)
          and np.isfinite(values).all(), "Invalid cache")
    return values


@torch.inference_mode()
def collect(model, w: int, name: str, source: dict, previous: dict, processor, pre, projection,
            pilot: bool, verify: bool) -> dict:
    key = name.removesuffix("_shift")
    shifted = name != key
    x = clips.load(data.CACHE/"pixels"/(key+".npy"), source["pixels"])
    baseline = fit.retrieve(data.CACHE/str(w)/(key+".npz"), previous["values"])
    n = upstream.tokens.MICRO
    rows, alignment = [], None
    for i in range(0, len(x), n):
        sl = slice(i, i+n)
        if shifted:
            image = x[sl, 5:6][..., [2,0,1]].copy()
            batch = processor._prepare_info({"pixels":image})["pixels"].to(fit.DEVICE)
        else:
            batch = upstream.tokens.images(x[sl],pre,processor).to(fit.DEVICE)
        tokens, cls, z, layout = encode(model, batch, projection, i==0 and key=="fit-000")
        if not shifted:
            check(np.array_equal(cls, baseline["cls"][sl]) and np.array_equal(z, baseline["original"][sl]),
                  "Different CLS or z after adding a passive hook")
        if layout is not None:
            alignment = layout
        if pilot:
            return dict(geometry=alignment)
        rows.append(tokens)
    signatures = {}
    for stage in rp.STAGES:
        values = np.concatenate([a[stage] for a in rows])
        check(np.isfinite(values).all() and values.shape == (len(x),1 if shifted else 11,256,192),
              "Non-finite or incomplete spatial stream")
        signatures[stage] = clips.array(filename(w,name,stage),values,verify)
    return dict(geometry=alignment, signatures=signatures, n=len(x), frames=values.shape[1])


@torch.inference_mode()
def run(verify: bool, pilot: bool) -> None:
    from sdpa_policy import sdpa_kernel_context

    gpu = fit.bind()
    plan, raw, manifest = upstream.inputs()
    check(manifest["gpu"] == gpu, "Wrong device")
    report = dict(gpu=gpu, code=versions(), stages=list(rp.STAGES), sizes=SETTINGS, records={})
    pre, processor = fit.tokens.preprocess()
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            panel = manifest["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            before = fit.hashes(model)
            matrix = rp.projection(w, fit.DEVICE)
            record = report["records"][str(w)] = dict(weights=panel["weights"],
                projection=digest(matrix.cpu().numpy()), samples={})
            for part, size in SETTINGS.items():
                total = 0
                for key in keys(part):
                    for name in ([key, key+"_shift"] if part=="evaluation" else [key]):
                        row = collect(model,w,name,raw["samples"][key],panel["samples"][key],processor,
                                      pre,matrix,pilot,verify)
                        if pilot:
                            print("Verified spatial token pilot", w, row["geometry"], flush=True)
                            return
                        record["samples"][name] = row
                        if name==key:
                            total += row["n"]
                        print("Checked spatial tokens", w, name, flush=True)
                check(total == size, "Unpaired sources")
            check(fit.hashes(model) == before, "Frozen encoder changed")
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(report["code"] == versions() and plan["splits"] == data.PARTS, "Inputs changed")
    clips.save(OUT/"tokens.json", report, verify)
    print("Verified spatial tokens", len(TRAIN), sum(SETTINGS.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot)
