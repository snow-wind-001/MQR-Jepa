"""Recompute INTACT running statistics from the fixed PushT training clips only."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_rgb_content as old
from mqr.jepa import rgb_calibration as bn

fit, storage, sha = old.fit, old.storage, old.sha
OUT, CACHE = fit.inputs.OUT / "calibration", fit.inputs.CACHE / "calibration"
N = 128
WIDTH = 2048
KEYS = ("new_z", "p_given_old", "p_given_new")
FIELDS = tuple(a + "." + b for a in KEYS for b in bn.FIELDS)


def roots(pilot: bool) -> tuple[Path, Path]:
    return (CACHE / "pilot", CACHE / "pilot") if pilot else (OUT, CACHE / "train")


def design(gpu: str) -> dict:
    sources = (Path(__file__), Path(bn.__file__), ROOT / "analysis/mqr_jepa_rgb_calibration.py",
               ROOT / "test_mqr_jepa_rgb_calibration.py", ROOT / "analysis/mqr_jepa_rgb_calibration_protocol.md")
    return dict(gpu=gpu, code={**old.design(gpu)["code"], **{str(f.relative_to(ROOT)): sha(f) for f in sources}},
                index=N, weights=list(TRAIN), recipes=fit.RECIPES, widths=WIDTH, micro=old.MICRO,
                parameters=list(FIELDS), modes=list(bn.MODES), batch=fit.BATCH, fitting=fit.N)


def training(raw: dict, pilot: bool) -> dict:
    """The only function that loads image or action rows during calibration."""
    data = old.inputs.raw_part(raw, "fit", pilot)
    if not pilot:
        signatures = read(fit.inputs.OUT / "references.json")["inputs"]
        check({k: old.inputs.signature(v) for k, v in data.items()} == signatures, "Changed fit rows")
    return {k: data[k] for k in ("pixels", "command")}


def features(model, pixels: np.ndarray) -> np.ndarray:
    check(pixels.shape[1:] == (8, 224, 224, 3) and pixels.dtype == np.uint8, "Bad training images")
    output = []
    for i in range(0, len(pixels), old.MICRO):
        x = old.inputs.normalize(pixels[i:i + old.MICRO]).to(fit.DEVICE)
        y = torch.cat([fit.visual.extract(model.encoder, t) for t in x.flatten(0, 1).split(old.MICRO)])
        output.append(y.reshape(len(x), 8, 192).cpu().numpy())
    return np.concatenate(output)


def source(cache: Path, w: int, name: str) -> Path:
    return cache / f"s{w}-{name}.npz"


def archive(cache: Path, w: int, name: str, cell: dict, n: int = fit.N) -> dict:
    values = storage.retrieve(source(cache, w, name), cell["arrays"])
    check(set(values) == {*FIELDS, "h"} and values["h"].shape == (n, 8, 192)
          and all(values[k].shape == (WIDTH,) for k in FIELDS)
          and all(v.dtype == np.float32 and np.isfinite(v).all() for v in values.values())
          and all((v >= 0).all() for k, v in values.items() if k.endswith("running_var")), "Bad moments")
    return values


def moments(w: int, name: str, cell: dict) -> dict:
    values = archive(roots(False)[1], w, name, cell)
    return {k: torch.from_numpy(values[k]) for k in FIELDS}


def selected(pilot: bool) -> list[tuple[int, str]]:
    return [(TRAIN[0], fit.PRIMARY)] if pilot else [(w, k) for w in TRAIN for k in fit.RECIPES]


def validate(gpu: str, pilot: bool, plan: dict) -> dict:
    out, _ = roots(pilot)
    receipt = (read if pilot else old.verified)(out / "receipts.json")
    n = fit.clips.BATCH if pilot else fit.N
    check(receipt["design"] == sha(out / "design.json") and design(gpu) == read(out / "design.json")
          and receipt["origins"] == plan["windows"][:n] and len(set(e for e, _ in receipt["origins"])) == n
          and {(int(w), k) for w, group in receipt["models"].items() for k in group} == set(selected(pilot)),
          "Changed training assignment or missing calibration")
    return receipt


def approved(gpu: str) -> dict:
    plan, _ = old.registered(gpu)
    receipt = validate(gpu, False, plan)
    audit = old.verified(OUT / "checks.json")
    check(audit["receipt"] == sha(OUT / "receipts.json") and
          {(int(w), k) for w, group in audit["models"].items() for k in group} == set(selected(False)),
          "Missing independent calibration")
    return receipt


@torch.inference_mode()
def run(args) -> None:
    gpu = fit.bind()
    import train
    from sdpa_policy import sdpa_kernel_context

    plan, raw = old.registered(gpu)
    book = old.trained(gpu)
    out, cache = roots(args.pilot)
    spec = design(gpu)
    fit.clips.save(out / "design.json", spec, args.verify)
    print("Locked calibration", sha(out / "design.json"), flush=True)
    data = training(raw, args.pilot)
    u = torch.from_numpy(data["command"]).to(fit.DEVICE)
    result = dict(design=sha(out / "design.json"), origins=plan["windows"][:len(u)], models={})
    with sdpa_kernel_context("math"):
        for w, name in selected(args.pilot):
            model, net, _ = fit.restore(w, name, N, book, fit.DEVICE)
            old_state = [storage.hashes(x) for x in (model, net)]
            h = features(model, data["pixels"])
            stats = bn.estimate(model, torch.from_numpy(h).to(fit.DEVICE), u, train.predict_adjacent_latents,
                                fit.BATCH)
            values = {"h": h, **{k: v.cpu().numpy() for k, v in stats.items()}}
            check(old_state == [storage.hashes(x) for x in (model, net)], "Model changed during calibration")
            result["models"].setdefault(str(w), {})[name] = dict(
                arrays=storage.retain(source(cache, w, name), values, args.verify))
            print("Submitted calibration", w, name, flush=True)
            del model, net, h, values, stats
            gc.collect()
            torch.cuda.empty_cache()
    check(book == old.trained(gpu) and spec == design(gpu), "Changed calibration job")
    old.seal(out / "receipts.json", result, args.verify)
    print("Verified calibration", len(selected(args.pilot)), len(u), flush=True)


def parser() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    return cli.parse_args()


if __name__ == "__main__":
    run(parser())
