"""Run the controlled short INTACT fit with one admitted RGB view and a rotated control."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from typing import Iterator
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_protected_training as fit
from experiments import mqr_jepa_shape_lift as chart
from mqr.jepa import shape_encoder as encoder

rgb, storage, sha = fit.rgb, fit.storage, fit.sha
OUT, CACHE = chart.OUT/"jepa", chart.CACHE/"jepa"
VIEWS = ("rotated", "chosen")
NAMES = dict(rotated=("bounded", "bounded_ring"),
             chosen=("bounded", "bounded_gru", "bounded_instant", "bounded_ring"))
# Retain the existing optimizer, actor, ordering, RNG and deployment exactly.
_original_design, _samples, _build = fit.design, fit.samples, fit.build
_fit_one, _restore = fit.fit_one, fit.restore


def release(gpu: str) -> tuple:
    """Resolve a view only after all three upstream dual-pass receipts are consistent."""
    folder, cache = chart.paths(0)
    inputs, probes, scores = [rgb.verified(folder/(key+".json"))
                               for key in ("encoded", "readouts", "scores")]
    check(read(folder/"design.json") == chart.design(gpu, 0)
          and inputs["design"] == probes["design"] == sha(folder/"design.json")
          and scores["inputs"] == probes["parent"] == sha(folder/"encoded.json")
          and scores["submission"] == sha(folder/"readouts.json"), "Stale shape measurements")
    chosen = encoder.choose(scores)
    check(chosen in ("low_full", "raw_full"), "No eligible shape features")
    params = storage.retrieve(cache/"calibration.npz", inputs["parameters"])
    return chosen, inputs, params


def recipes(view: str) -> dict:
    check(view in VIEWS, "Unknown training view")
    return {name: fit.protected.RECIPES[name] for name in NAMES[view]}


def target(view: str, original: np.ndarray, lifted: dict | None) -> np.ndarray:
    """Prepare exactly the FP32 [clip,8,192] inputs seen by the deployed image encoder."""
    check(original.ndim == 3 and original.shape[1:] == (8,192) and original.dtype == np.float32
          and np.isfinite(original).all(), "Bad low-pass reference")
    if view == "rotated":
        matrix = chart.shape.Charts.build(torch.device("cpu"))
        result = matrix.rotate(torch.from_numpy(original).reshape(-1,192).double())
        y = result.float().numpy().reshape(original.shape)
    else:
        check(view in ("low_full", "raw_full") and lifted is not None and view in lifted
              and lifted[view].dtype == np.float64 and lifted[view].shape == original.shape,
              "Not the registered fit features")
        y = lifted[view].astype(np.float32)
    check(np.isfinite(y).all(), "Invalid training coordinates")
    return y


def calibration(data: dict, params: dict) -> None:
    check(np.array_equal(data["center"], params["center"])
          and np.array_equal(data["denominator"], params["scale"]), "Changed low-pass statistics")


def scoped_inputs(gpu: str, view: str) -> dict:
    admitted, source, params = release(gpu)
    check(view in (admitted, "rotated"), "Unadmitted front end")
    samples = _samples(gpu)
    calibration(samples, params)
    codes = (None if view == "rotated" else
             storage.retrieve(chart.paths(0)[1]/"fit.npz", source["files"]["fit"]))
    samples["target"] = target(view, samples["target"], codes)
    return samples


def front(params: dict, view: str) -> encoder.ShapeEncoder:
    import stable_pretraining as spt
    stats = spt.data.dataset_stats.ImageNet
    return encoder.ShapeEncoder(params, stats["mean"], stats["std"], view)


def manifest(gpu: str, group: str, view: str) -> dict:
    check(view == ("rotated" if group == "rotated" else release(gpu)[0]), "View change")
    files = (Path(__file__), Path(encoder.__file__), Path(fit.__file__), Path(chart.__file__),
             ROOT/"analysis/mqr_jepa_shape_training.py", ROOT/"analysis/mqr_jepa_shape_training_protocol.md",
             ROOT/"test_mqr_jepa_shape_encoder.py", ROOT/"test_mqr_jepa_shape_training.py",
             chart.OUT/"design.json", chart.OUT/"scores.json", chart.OUT/"encoded.json")
    spec = _original_design(gpu)
    check(set(spec["methods"]) == set(NAMES[group]), "Mismatched training methods")
    spec["code"].update({str(p.relative_to(ROOT)): sha(p) for p in files})
    spec.update(group=group, view=view, input_encoding="fp32", fit_sources=4096)
    return spec


def paired_input_signature(data: dict, view: str) -> dict:
    return dict(view=view, inputs={k: digest(data[k]) for k in ("target", "command", "previous")})


@contextmanager
def scope(group: str, gpu: str) -> Iterator[str]:
    """Isolate the earlier immutable runner's module-level paths in this serial process."""
    names = recipes(group)
    admitted, _, params = release(gpu)
    view = "rotated" if group == "rotated" else admitted
    folder = OUT/group/"training"

    def design(device: str) -> dict:
        check(gpu == device, "Changed device")
        return manifest(gpu, group, view)

    def bound() -> str:
        # bind_gpu may run only once, before either view initializes CUDA.
        check(os.environ["CUDA_VISIBLE_DEVICES"] == gpu and torch.cuda.device_count() == 1
              and torch.cuda.current_device() == 0 and torch.are_deterministic_algorithms_enabled(),
              "Lost GPU binding")
        return gpu

    def build(w: int, name: str, data: dict, device: str) -> tuple:
        calibration(data, params)
        model, net, cfg = _build(w, name, data, "cpu")
        model.encoder = front(params, view)
        return model.to(device), net.to(device), cfg

    def train(w: int, name: str, data: dict, *args) -> dict:
        item = _fit_one(w, name, data, *args)
        item.update(paired_input_signature(data, view))
        return item

    def restore(w: int, name: str, data: dict, book: dict, device: str = fit.DEVICE) -> tuple:
        check(read(folder/f"s{w}-{name}.json")["view"] == view, "Wrong checkpoint view")
        modules = _restore(w, name, data, book, device)
        image = modules[0].encoder
        check(image.view == view and storage.hashes(image) == storage.hashes(front(params, view)),
              "Changed front-end buffers")
        return modules

    with patch.object(fit.old, "bind", bound), patch.multiple(
                        fit, OUT=folder, CACHE=CACHE/group/"training", RECIPES=names,
                        samples=lambda key: scoped_inputs(key, view), build=build, design=design,
                        fit_one=train, restore=restore):
        yield view


def run(args) -> None:
    gpu = fit.old.bind()
    for group in VIEWS:
        with scope(group, gpu) as view:
            print("Short fit", group, view, flush=True)
            fit.run(args)


if __name__ == "__main__":
    run(fit.baseline.options())
