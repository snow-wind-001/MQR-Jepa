"""Fit held-out physical probes after the arrival and control proposals have been fixed."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_observer_predictions as submitted
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from mqr.jepa import content_probe

experiment, e1, fit, data = submitted.experiment, submitted.e1, submitted.fit, submitted.data
OUT = submitted.study.OUT/"probe_submissions.json"
LEVELS = ("projected", "cls", "joint")
KERNELS = ("linear", "quadratic")
MODES = ("ring", "ring_reset", "forecast_only")


def design() -> dict:
    paths = (Path(__file__), Path(submitted.__file__), Path(content_probe.__file__),
             ROOT/"analysis/mqr_jepa_observer_vision.py", ROOT/"analysis/mqr_jepa_predictor_probe.py",
             ROOT/"test_mqr_jepa_observer_vision.py", experiment.PROTOCOL, experiment.OUT, submitted.OUT,
             data.OUT/"score.json")
    return {str(p.relative_to(ROOT)):e1.sha256_file(p) for p in paths}


def states(part: str) -> np.ndarray:
    """Take only the six designated training times, or the single target time."""
    if part not in ("probe", "evaluation"):
        raise ValueError("No scoring states on the observer fit split")
    book = read(data.OUT/"score.json")
    check(book["design"] == e1.sha256_file(data.OUT/"clips.json")
          and set(book["states"]) == {k for k, _ in data.batches() if not k.startswith("fit-")},
          "Invalid scorer records")
    values = [data.clips.load(data.CACHE/"score"/(key+".npy"), book["states"][key])
              for key, _ in data.batches() if key.startswith(part+"-")]
    full = np.concatenate(values)
    check(full.shape == (data.PARTS[part], 11, 7) and np.isfinite(full).all(), "Unaligned score frames")
    times = slice(0, 6) if part == "probe" else slice(5, 6)
    return submitted.metric.state_axes(full[:, times])


def sequences(x: dict, basis: dict, forecasts: dict | None = None) -> dict:
    """Re-use one joint reader for all counterfactual replacements at t25."""
    if x["original"].ndim != 3 or x["original"].shape != x["cls"].shape or x["cls"].shape[1] < 6:
        raise ValueError("Need a visual sequence through t25")
    z, cls = (x[k][:, :6].astype(float) for k in ("original", "cls"))
    y = submitted.manual.encode(z, cls, basis)
    if forecasts is None:
        return dict(projected=z, cls=cls, joint=y)
    width = z.shape[2]
    current = y[:, -1:]
    a = current[:, :, :width]
    predicted = {"actual":current, "zero":np.concatenate((a, np.zeros_like(a)), 2),
                 "start":np.concatenate((a, y[:, :1, width:]), 2)}
    for name in MODES:
        forecast = forecasts[name+"_forecast"]
        check(forecast.shape == y[:, 1:].shape, "Different forecast or time")
        endpoint = forecast[:, -1:].astype(float)
        predicted[name+"_r"] = np.concatenate((a, endpoint[:, :, width:]), 2)
        predicted[name+"_full"] = endpoint
    return dict(projected={"actual":z[:, -1:]}, cls={"actual":cls[:, -1:]}, joint=predicted)


def inventory() -> tuple:
    book, plans, (_, raw, manifest) = submitted.verify_inputs()
    reviewed = read(submitted.OUT)
    check(reviewed["inputs"] == e1.sha256_file(experiment.OUT)
          and set(reviewed["records"]) == set(map(str, TRAIN)), "Unconfirmed predictions")
    return book, plans, raw, manifest


def inputs(w: int, bundle: tuple) -> tuple:
    book, plans, raw, manifest = bundle
    basis, _ = submitted.parameters(w, book)
    support, test = [submitted.numpy_features(w, part, raw, manifest) for part in ("probe", "evaluation")]
    reference = plans["records"][str(w)]["evaluation"]
    cache = fit.retrieve(experiment.filename(w, "evaluation"), reference["signatures"])
    return sequences(support, basis), sequences(test, basis, cache)


def filename(w: int, level: str, kernel: str) -> Path:
    return submitted.study.CACHE/f"probe-{w}-{level}-{kernel}.npz"


def predict(support: np.ndarray, query: dict, target: np.ndarray, method: str, device: str) -> dict:
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.double, device=device)
    reader = content_probe.Probe.fit(tensor(support), tensor(target), method)
    result = {}
    for name, values in query.items():
        y = reader.predict(tensor(values)).cpu().numpy()
        check(np.isfinite(y).all(), "Non-finite diagnostic")
        result[name] = y[:, :, 0]
        if name == "actual":
            result["shifted_labels"] = y[:, :, 1]
    return result


def run(verify: bool) -> None:
    gpu = fit.bind()
    bundle = inventory()
    check(bundle[0]["gpu"] == gpu, "Training GPU differs")
    targets = states("probe")
    report = dict(gpu=gpu, code=design(), records={})
    for w in TRAIN:
        support, queries = inputs(w, bundle)
        record = report["records"][str(w)] = {}
        for level in LEVELS:
            record[level] = {}
            for method in KERNELS:
                outputs = predict(support[level], queries[level], targets, method, fit.DEVICE)
                record[level][method] = fit.retain(filename(w, level, method), outputs, verify)
                print("Checked content probe", w, level, method, flush=True)
        del support, queries
        gc.collect()
        torch.cuda.empty_cache()
    data.clips.save(OUT, report, verify)
    print("Verified readout submissions", len(TRAIN)*len(KERNELS)*len(LEVELS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
