"""Submit spatial masks and global visual features before reading simulation labels."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_patch_decoder as trained

stream, teacher, fit, rp = trained.stream, trained.teacher, trained.fit, trained.rp
clips, sha = stream.clips, stream.e1.sha256_file
OUT, CACHE = stream.OUT/"measurements.json", stream.CACHE/"masks"
PROTOCOL = ROOT/"analysis/mqr_jepa_patch_scoring_protocol.md"
LAYOUTS = (*rp.LAYOUTS, "original25", "shift25")


def design() -> dict:
    paths = (Path(__file__), Path(trained.__file__), PROTOCOL, stream.OUT/"decoders.json",
             ROOT/"test_mqr_jepa_patch_measure.py", ROOT/"analysis/mqr_jepa_patch_measure.py")
    return {str(k.relative_to(ROOT)):sha(k) for k in paths}


def filename(w: int, key: str, name: str) -> Path:
    return CACHE/str(w)/key/(name+".npy")


def squash(masks: torch.Tensor) -> np.ndarray:
    check(masks.ndim == 4 and masks.shape[1:] == (2,224,224) and masks.dtype == torch.bool,
          "Invalid paired masks")
    return np.packbits(rp.patchify(masks).cpu().numpy(),axis=-1,bitorder="little")


def foreground(net: rp.RegionDecoder, x: torch.Tensor, mode: str) -> torch.Tensor:
    """Avoid decoding duplicate patches in the spatial-mean and reverse controls."""
    if mode == "reverse":
        block = rp.patchify(net.masks(x))
        return rp.fold(block.flip(1))
    if mode == "average":
        # Preserve the same matrix multiplication shape as the original layout.
        output = net.masks(x, mode)
        flat = rp.patchify(output)
        check(torch.equal(flat[:, :1].expand_as(flat),flat), "Different masks for repeated patch")
        return output
    check(mode == "own", "Unexpected image intervention")
    return net.masks(x)


@torch.no_grad()
def t25(model, w: int, processor, raw: dict, panel: dict, key: str) -> tuple[dict, dict]:
    """Keep re-colored and original inputs in exactly the same batch shapes."""
    x = teacher.union.rgb.image_block(key,raw["samples"][key]["pixels"])
    previous = fit.retrieve(stream.data.CACHE/str(w)/(key+".npz"),panel["samples"][key]["values"])
    randomized = rp.projection(w,fit.DEVICE)
    base = {k:[] for k in rp.STAGES}
    global_features = {}
    for mode in ("original25","shift25"):
        z, cls = [], []
        for i in range(0,len(x),stream.upstream.tokens.MICRO):
            pixels = x[i:i+stream.upstream.tokens.MICRO,5:6].copy()
            if mode == "shift25":
                pixels = pixels[..., [2,0,1]].copy()
            batch = processor._prepare_info({"pixels":pixels})["pixels"].to(fit.DEVICE)
            parts, c, latent, _ = stream.encode(model,batch,randomized,False)
            if mode == "original25":
                for k,v in parts.items():
                    base[k].append(v)
            else:
                for k,v in parts.items():
                    archived = panel["shifted"][k]
                    check(np.array_equal(v,archived[i:i+len(v)]), "Changed color intervention")
            cls.append(c)
            z.append(latent)
        global_features[mode+"_cls"] = np.concatenate(cls)
        global_features[mode+"_z"] = np.concatenate(z)
    delta = float(abs(global_features["original25_z"]-previous["original"][:,5:6]).max())
    check(delta < 1.e-4, "Unexpected batching sensitivity")
    return {k:np.concatenate(v) for k,v in base.items()}, dict(global_features=global_features, batch_error=delta)


@torch.inference_mode()
def submit(net: rp.RegionDecoder, tokens: np.ndarray, variant: str, device: str) -> np.ndarray:
    """The deployed spatial head receives no RGB, action history, truth or teacher."""
    check(tokens.dtype == np.float16 and tokens.ndim == 4 and tokens.shape[2:] == (256,192),
          "Invalid inference source")
    tensors = torch.from_numpy(tokens.reshape(-1,256,192))
    groups = []
    for j,x in enumerate(tensors.split(24)):
        visible = x.to(device)
        masks = foreground(net,visible,variant)
        if j==0 and variant=="reverse":
            check(torch.equal(net.masks(visible,"reverse"),masks), "Patch readout is not pointwise")
        groups.append(squash(masks))
    return np.concatenate(groups).reshape(*tokens.shape[:2],256,49)


def cell(model, processor, w: int, nets: dict, key: str, part: str, raw: dict, frozen: dict, features: dict,
         verify: bool, pilot: bool) -> dict:
    samples = features["records"][str(w)]["samples"]
    record = {}
    if part=="evaluation":
        shifted = {k:stream.get(w,key+"_shift",samples[key+"_shift"]["signatures"],k) for k in rp.STAGES}
        original, facts = t25(model,w,processor,raw,dict(frozen,shifted=shifted),key)
        record.update(batch_error=facts["batch_error"], reference=fit.retain(
            filename(w,key,"reference").with_suffix(".npz"),facts["global_features"],verify))
    for stage in rp.STAGES:
        normal = stream.get(w,key,samples[key]["signatures"],stage)
        for name in (LAYOUTS if part=="evaluation" else ("own",)):
            inputs = (original[stage] if name=="original25" else shifted[stage] if name=="shift25" else normal)
            for rule in teacher.RULES:
                arm = stage+"_"+rule+"_"+name
                values = submit(nets[stage,rule],inputs,name if name in rp.LAYOUTS else "own",fit.DEVICE)
                if not pilot:
                    record[arm] = clips.array(filename(w,key,arm),values,verify)
    return record


@torch.inference_mode()
def run(verify: bool, pilot: bool) -> None:
    from sdpa_policy import sdpa_kernel_context

    gpu = fit.bind()
    book = trained.records(gpu)
    _, raw, inventory = stream.upstream.inputs()
    _, features = trained.sources(gpu)
    _, processor = fit.tokens.preprocess()
    report = dict(design=design(), gpu=gpu, records={})
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            panel = inventory["weights"][str(w)]
            model = fit.checkpoint(w,panel)
            nets = {(s,r):trained.restore(w,s,r,book) for s in rp.STAGES for r in teacher.RULES}
            original = [fit.hashes(v) for v in (model,*nets.values())]
            report["records"][str(w)] = {}
            for part in (("fit",) if pilot else ("probe","evaluation")):
                for key in stream.keys(part):
                    record = cell(model,processor,w,nets,key,part,raw,panel,features,verify,pilot)
                    if pilot:
                        print("Verified spatial inference pilot", w, key)
                        return
                    report["records"][str(w)][key] = record
                    print("Submitted spatial masks", w,key, flush=True)
            check(original==[fit.hashes(v) for v in (model,*nets.values())], "Changed encoder or masks")
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
    check(report["design"]==design(), "Changed measurement implementation")
    clips.save(OUT,report,verify)
    print("Verified spatial submissions",len(report["records"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot)
