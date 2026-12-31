"""Verify the deployment inputs, original JEPA gradients and shared initialization across views."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_protected_training as previous
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_shape_training as run

fit, rgb, sha = run.fit, run.rgb, run.sha


def signature(entry: dict) -> dict:
    """Compare parameters and temporal inputs, not outputs of different image maps."""
    model, memory = entry["initial"]
    return dict(model={k:v for k,v in model.items() if not k.startswith("encoder.")},
                memory=memory, parameters=entry["trainable"],
                command=entry["inputs"]["command"], previous=entry["inputs"]["previous"],
                order=[[s["ids"], s["seed"]] for s in entry["history"]])


def scale(x: np.ndarray) -> dict:
    f = x.astype(float)
    return dict(rms=float(np.sqrt(np.square(f).mean())),
                motion=float(np.square(np.diff(f, axis=1)).mean()),
                tail_motion=float(np.square(np.diff(f[...,128:], axis=1)).mean()))


def coverage(entry: dict) -> dict:
    steps = entry["history"]
    return dict(first=steps[0]["stats"], last=steps[-1]["stats"],
                clipped=sum(s["norm"] > 1. for s in steps), updates=len(steps))


@torch.inference_mode()
def verify_pixels(data: dict, gpu: str, view: str, pilot: bool) -> dict:
    _, raw = rgb.registered(gpu)
    _, _, calibration = run.release(gpu)
    image = run.front(calibration, view).to(fit.DEVICE).eval()
    target = data["target"]
    errors, count = [], 0
    for _, pixels in run.chart.batches("fit", raw, int(pilot)):
        for i in range(0, len(pixels), 8):
            images = fit.inputs.normalize(pixels[i:i+8]).flatten(0, 1).to(fit.DEVICE)
            h = image(images).last_hidden_state[:,0].cpu().numpy().reshape(-1,8,192)
            ref = target[count:count+len(h)]
            check(h.shape == ref.shape and np.isfinite(h).all(), "Incorrect deployment dimensions")
            errors.append(float(np.max(np.abs(h-ref))))
            count += len(h)
    check(count == (64 if pilot else 4096) and max(errors) < 3.e-6, "Training and deployed features differ")
    return dict(clips=count, frames=8*count, maximum=max(errors), h=digest(target),
                front=run.storage.hashes(image), scale=scale(target))


def confirmed(gpu: str, marker: dict) -> dict:
    """Link both views to the checks, fitted models, design, and pre-registered selection."""
    view, _, _ = run.release(gpu)
    check(marker["selection"] == view and marker["scores"] == sha(run.chart.OUT/"scores.json")
          and set(marker["views"]) == set(run.VIEWS), "Bad shape training receipt")
    for name, item in marker["views"].items():
        folder = run.OUT/name/"training"
        book = rgb.verified(folder/"training.json")
        checked = rgb.verified(folder/"checks.json")
        check(item["training"] == sha(folder/"training.json") == checked["training"]
              and item["checks"] == sha(folder/"checks.json")
              and book["design"] == sha(folder/"design.json") == item["design"]
              and set(item["runs"]) == set(map(str, TRAIN))
              and item["images"]["frames"] == 32768
              and item["images"]["maximum"] < 3.e-6, "Incomplete training verification")
    return marker


def audit(args) -> None:
    gpu = fit.old.bind()
    selection, _, _ = run.release(gpu)
    report = dict(selection=selection, scores=sha(run.chart.OUT/"scores.json"), views={})
    common = {}
    for group in run.VIEWS:
        with run.scope(group, gpu) as view:
            data = fit.samples(gpu)
            pixels = verify_pixels(data, gpu, view, args.pilot)
            expected = run.paired_input_signature(data, view)
            del data
            previous.audit(args)
            if args.pilot:
                continue
            records = {}
            for w in TRAIN:
                panel = records[str(w)] = {}
                for name in fit.RECIPES:
                    row = read(fit.OUT/f"s{w}-{name}.json")
                    check(row["view"] == view and row["inputs"] == expected["inputs"]
                          and {k.removeprefix("encoder."):v for k,v in row["initial"][0].items()
                               if k.startswith("encoder.")} == pixels["front"], "Changed training input")
                    other = signature(row)
                    check(other == common.setdefault((w, name), other), "Unmatched initial weights or history")
                    panel[name] = coverage(row)
            report["views"][group] = dict(images=pixels, runs=records, design=sha(fit.OUT/"design.json"),
                                           checks=sha(fit.OUT/"checks.json"), training=sha(fit.OUT/"training.json"))
    if not args.pilot:
        if args.verify:
            confirmed(gpu, report)
        rgb.seal(run.OUT/"paired.json", report, args.verify)
    print("Verified paired shape training", len(common), flush=True)


if __name__ == "__main__":
    audit(fit.baseline.options())
