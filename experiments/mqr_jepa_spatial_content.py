"""Commit spatial RGB representations and autoregressions before accessing physical probes."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_spatial_training as fit

rgb, storage, sha = fit.inputs, fit.storage, fit.sha
OUT, CACHE = fit.OUT / "content", fit.CACHE / "content"
BASES = ("intact", "content_ring", "sadl")
PARTS, MICRO = rgb.PARTS, rgb.MICRO
FROZEN = "ab650139d311adc35e118e693019c30a192116680212f12ed18cc4580d0749d2"
CHANNELS = ("h", "z", "cls", "mean", "mirror")


def design(gpu: str) -> dict:
    paths = [Path(__file__), fit.OUT / "checks.json", fit.OUT / "training.json",
             ROOT / "analysis/mqr_jepa_spatial_content.py", ROOT / "analysis/mqr_jepa_spatial_content_protocol.md",
             ROOT / "analysis/mqr_jepa_rgb_content.py", ROOT / "analysis/mqr_jepa_predictor_content.py",
             ROOT / "analysis/mqr_jepa_predictor_forecasts.py", ROOT / "test_mqr_jepa_spatial_content.py"]
    return dict(code={**fit.design(gpu)["code"], **{str(p.relative_to(ROOT)): sha(p) for p in paths}},
                training=sha(fit.OUT / "design.json"), weights=list(TRAIN), snapshots=list(fit.SNAPSHOTS),
                rgb=FROZEN, baselines=list(BASES), methods=list(fit.RECIPES), primary=fit.PRIMARY,
                inputs=list(PARTS), images=list(CHANNELS), arms=list(rgb.ARMS), memory=list(rgb.MEMORY))


def trained(gpu: str) -> dict:
    book = rgb.verified(fit.OUT / "training.json")
    proof = rgb.verified(fit.OUT / "checks.json")
    check(read(fit.OUT / "design.json") == fit.design(gpu) and
          book["design"] == sha(fit.OUT / "design.json") and proof["fit"] == sha(fit.OUT / "training.json")
          and set(proof["grid"]) == set(book["receipts"]) == set(map(str, TRAIN)) and
          all(set(x) == set(fit.RECIPES) for x in (*proof["grid"].values(), *book["receipts"].values())),
          "Spatial fits must be complete and verified")
    return book


def path(w: int, name: str, index: int) -> Path:
    return CACHE / f"s{w}-{name}-{index:03}.npz"


def reversed_tokens(x: torch.Tensor) -> torch.Tensor:
    """Keep the class token and flip the horizontal axis of each patch row, never the input image."""
    if x.ndim != 3 or x.shape[1:] != (257, 192):
        raise ValueError("Bad spatial grid")
    patches = x[:, 1:].reshape(len(x), 16, 16, 192).flip(2).flatten(1, 2)
    return torch.cat((x[:, :1], patches), 1)


def capture(model, images: np.ndarray, device: str) -> tuple[dict, np.ndarray]:
    """Use the previous image path exactly. Observe hidden tokens only for separate diagnostics."""
    cls, mean, mirrored, examples = [], [], [], []

    def store(module, args, output):
        x = output.last_hidden_state
        check(x.shape == (MICRO, 257, 192) and x.dtype == torch.float32, "Unexpected ViT call")
        cls.append(x[:, 0].contiguous())
        mean.append(x[:, 1:].mean(1))
        mirrored.append(model.encoder.pool(reversed_tokens(x)))
        if not examples:
            examples.append(x.cpu().numpy().copy())

    handle = model.encoder.vit.register_forward_hook(store)
    try:
        values = rgb.image_features(model, images, device)
    finally:
        handle.remove()
    check(len(cls)*MICRO == len(images)*8, "Hidden tokens omitted")
    reverse = torch.cat([model.projector(block) for block in torch.cat(mirrored).split(MICRO*8)])
    for label, data in (("cls", torch.cat(cls)), ("mean", torch.cat(mean)), ("mirror", reverse)):
        values[label] = data.reshape(len(images), 8, 192).cpu().numpy()
    if not model.encoder.pool.spatial:
        check(np.array_equal(values["mirror"], values["z"]), "Class-only features depend on unused patches")
    return values, examples[0]


def forecast(model, net, samples: dict, scale: dict, primary: bool, device: str) -> dict:
    before = [storage.hashes(m) for m in (model, net)]
    result = {}
    for part in PARTS:
        values, tokens = capture(model, samples[part]["pixels"], device)
        result.update({part+"_"+k: v for k, v in values.items()})
        if part == "evaluation":
            result["tokens"] = tokens
    plans = rgb.commands(samples["evaluation"]["command"], scale)
    result.update(rgb.predict(model, net, result["evaluation_z"][:, 0], plans, primary, device))
    rgb.causal_images(model, net, samples["evaluation"]["pixels"], plans["keep"], result, device)
    check(before == [storage.hashes(m) for m in (model, net)] and
          all(v.dtype == np.float32 and np.isfinite(v).all() for v in result.values()), "Changed model or inputs")
    return result


def initial(values: dict, spatial: bool, groups: dict) -> None:
    """For each pooling path, zero step is the exact hold for any command or memory control."""
    hold = np.repeat(values["evaluation_z"][:, :1], 7, axis=1)
    check(all(np.array_equal(values[k+"_h"], values[k+"_z"]) for k in PARTS)
          and all(np.array_equal(values[k], hold) for k in (*rgb.ARMS, *rgb.MEMORY) if k in values),
          "Untrained model not neutral")
    signature = {k: digest(v) for k, v in values.items() if k not in rgb.MEMORY}
    check(groups.setdefault(spatial, signature) == signature, "Same pooling did not start identically")
    table = {k: signature[k] for k in ("tokens", "evaluation_cls", "probe_cls", "probe_mean", "evaluation_mean")}
    check(groups.setdefault("vit", table) == table, "Initial ViT changed")


@torch.inference_mode()
def collect(args) -> None:
    check(not args.resume, "No partial scoring of RGB submissions")
    gpu = fit.old.bind()
    from sdpa_policy import sdpa_kernel_context

    plan, raw = rgb.registered(gpu)
    if not args.pilot:
        book, setting = trained(gpu), design(gpu)
        rgb.clips.save(OUT / "design.json", setting, args.verify)
        print("Locked spatial content", sha(OUT / "design.json"), flush=True)
    samples = rgb.probe_inputs(raw, args.pilot)
    receipt = dict(inputs={k: {f: digest(v) for f, v in part.items()} for k, part in samples.items()}, models={})
    if not args.pilot:
        receipt.update(design=sha(OUT / "design.json"), origins=plan["windows"][4096:])
    with sdpa_kernel_context("math"):
        for w in (TRAIN[:1] if args.pilot else TRAIN):
            panel = receipt["models"][str(w)] = {}
            groups = {}
            for idx in (fit.SNAPSHOTS[:1] if args.pilot else fit.SNAPSHOTS):
                items = panel[str(idx)] = {}
                for name, rule in fit.RECIPES.items():
                    if args.pilot:
                        model, net, _ = fit.build(w, name, fit.DEVICE)
                        model.eval().requires_grad_(False)
                        net.eval().requires_grad_(False)
                    else:
                        model, net, _ = fit.restore(w, name, idx, book)
                    x = forecast(model, net, samples, plan["normalization"], name == fit.PRIMARY, fit.DEVICE)
                    if not idx:
                        initial(x, rule.spatial, groups)
                    if not args.pilot:
                        items[name] = storage.retain(path(w, name, idx), x, args.verify)
                    print("Submitted spatial content", w, idx, name, flush=True)
                    del model, net, x
                gc.collect()
                torch.cuda.empty_cache()
    if not args.pilot:
        check(setting == design(gpu) and trained(gpu) == book, "Changed study")
        rgb.seal(OUT / "receipts.json", receipt, args.verify)
    print("Verified spatial content", len(receipt["models"]), flush=True)


if __name__ == "__main__":
    collect(fit.options())
