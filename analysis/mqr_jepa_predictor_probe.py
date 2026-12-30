"""Rebuild offline feature readouts with independent primal and kernel solves."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_predictor_probe as run

e1 = run.e1
OUT = run.OUT/"content.json"


def kernel(x: np.ndarray, y: np.ndarray, kind: str) -> np.ndarray:
    d = x.shape[1]
    if kind == "rbf":
        return np.exp(cdist(x, y, "sqeuclidean")/(-2.*d))
    k = x@y.T/d
    check(kind == "quadratic", "Wrong nonlinear kernel")
    return k*(1.+k)


def design(z: np.ndarray, mode: str, replacement: str = "own") -> np.ndarray:
    current = z[:, 1:]
    if mode == "frame":
        return current
    delta = np.diff(z, axis=1)
    if replacement == "wrong":
        delta = current-z[np.arange(len(z))-1, :-1]
    if replacement == "same":
        delta = np.zeros_like(current)
    return np.concatenate([current, delta], axis=2) if mode == "history" else delta


def independent(x: np.ndarray, y: np.ndarray, method: str):
    """Check fitted coefficients via reconstruction in physical units on new samples."""
    x = x.reshape(-1, x.shape[-1])
    n,d = x.shape
    loc = x.mean(0)
    sig = np.std(x, axis=0).clip(1.e-10)
    x = (x-loc)/sig
    truth = np.concatenate([y, np.roll(y, 1, axis=0)], 2).reshape(n, -1)
    offset = truth.mean(0)
    residual = truth-offset
    if method == "linear":
        # Equivalent primal ridge in the standardized coordinate system.
        beta = solve(x.T@x+.01*n*np.eye(d), x.T@residual, assume_a="pos")
    else:
        # Ridge with an unpenalized intercept using the Schur complement.
        k = kernel(x, x, method)
        k.flat[::n+1] += .01*n/d
        joined = solve(k, np.column_stack([truth, np.ones(n)]), assume_a="pos")
        offset = joined[:, :-1].sum(0)/joined[:, -1].sum()
        beta = joined[:, :-1]-joined[:, -1:]*offset

    def predict(data: np.ndarray) -> np.ndarray:
        q = (data.reshape(-1, d)-loc)/sig
        raw = q@beta if method == "linear" else kernel(q, x, method)@beta
        return (offset+raw).reshape(*data.shape[:2], 2, 8)
    return predict


def errors(p: np.ndarray, y: np.ndarray, scale: np.ndarray) -> dict:
    """Score orientation after restoring unstandardized sine and cosine coordinates."""
    check(p.shape == y.shape and np.isfinite(p).all(), "Misaligned predictions")
    a = np.arctan2(p[:, :, 4], p[:, :, 5])
    b = np.arctan2(y[:, :, 4], y[:, :, 5])
    invalid = np.linalg.norm(p[:, :, 4:6], axis=2) <= 1.e-12
    angle = np.where(invalid, 180., np.abs(np.rad2deg(np.arctan2(np.sin(a-b), np.cos(a-b)))))
    xy = np.linalg.norm(p[:, :, :4]-y[:, :, :4], axis=2)
    fields = np.square((p-y)/scale).reshape(*p.shape[:2], 4, 2).mean(3)
    return dict(yaw_deg=angle, undefined=invalid, location=xy, accurate=(angle < 20.) & (xy < 20.),
                **{k: fields[:, :, i] for i,k in enumerate(("pusher", "object", "yaw", "speed"))})


def rebuild(label: str, train: np.ndarray, z: dict, support: np.ndarray, rec: dict) -> tuple:
    _, _, mode, kind = label.split("-")
    saved = run.fit.retrieve(run.path(label), rec["forecasts"])
    expected = set(z).union({"shifted_labels"})
    if mode != "frame":
        expected.update(("wrong","same"))
    check(expected == set(saved), "Changed history or labels")
    predict = independent(design(train, mode), support, kind)
    worst = 0.
    for k, pred in saved.items():
        if k == "shifted_labels":
            continue
        source = z[k] if k in z else z["actual"]
        x = design(source, mode, k if k not in z else "own")
        y = predict(x)
        worst = max(worst, float(np.max(abs(y[:, :, 0]-pred))))
        if k == "actual":
            worst = max(worst, float(np.max(abs(y[:, :, 1]-saved["shifted_labels"]))))
    check(worst < 1.e-6, f"Probe predictions drifted {label} {worst}")
    return saved, worst


def aggregate(all_rows: dict[str, dict], verify: bool) -> dict:
    counts, raw = {}, {}
    for reader, methods in all_rows.items():
        counts[reader] = {}
        for method, metrics in methods.items():
            row = {}
            for k, data in metrics.items():
                value = np.stack(data).astype(float)
                check(value.shape == (3, 372, 7), "Unbalanced episode arrays")
                row[k] = dict(mean=float(value.mean()), weights=value.mean((1,2)).tolist(),
                              times=value.mean((0,1)).tolist(), count=int(value.sum()) if k=="undefined" else None)
                raw[reader+"__"+method+"__"+k] = value.mean(2)
            counts[reader][method] = row
    first = "projected-frame-quadratic__actual__yaw"
    second = "projected-history-quadratic__actual__speed"
    contrast = run.scored.metric.contrast
    comparisons = dict(yaw=contrast(raw[first]-raw[first.replace("quadratic", "linear")]),
                       speed=contrast(raw[second]-raw[second.replace("history", "frame")]))
    for k in ("yaw", "speed", "yaw_deg", "accurate"):
        for mode in ("frame", "history"):
            key = f"projected-{mode}-quadratic__multi_ring__{k}"
            for ref in ("actual","frozen","multi_ring_reset","multi_ring_swap","multi_linear"):
                comparisons[f"{mode}-{k}-vs-{ref}"] = contrast(raw[key]-raw[key.replace("multi_ring",ref)])
    return dict(summary=counts, comparisons=comparisons, rows=run.fit.retain(run.CACHE/"scores.npz", raw, verify))


def audit(verify: bool) -> None:
    spec = read(run.OUT/"design.json")
    result = read(run.OUT/"predictions.json")
    source = e1.sha256_file(run.OUT/"predictions.json")
    keys = {f"{w}-{f}-{m}-{k}" for w in TRAIN for f in run.NAMES for m in run.probe.MODES for k in run.probe.KERNELS}
    check(spec == run.schema(os.environ["CUDA_VISIBLE_DEVICES"]) and
          result["design"] == e1.sha256_file(run.OUT/"design.json") and keys == set(result["records"]),
          "Incomplete or changed probe models")
    panels, forecasts, raw = run.receipts()
    support, actual = (run.scored.target(k, raw)[:, 1:] for k in ("probe", "evaluation"))
    scale = support.std(axis=(0,1)).clip(1.e-10)
    base = np.broadcast_to(support.mean((0,1)), actual.shape)
    rows, residual = {}, {}
    for w in TRAIN:
        for name in run.NAMES:
            train, z = run.inputs(w, panels[str(w)], forecasts[str(w)], name)
            for k in sorted(s for s in keys if s.startswith(f"{w}-{name}-")):
                saved, residual[k] = rebuild(k, train, z, support, result["records"][k])
                group = rows.setdefault(k.split("-",1)[1], {})
                for method, forecast in dict(saved, constant=base).items():
                    metrics = group.setdefault(method, {})
                    for metric,v in errors(forecast, actual, scale).items():
                        metrics.setdefault(metric, []).append(v)
                print("Checked physical probe", k, flush=True)
    report = aggregate(rows, verify)
    check(e1.sha256_file(run.OUT/"predictions.json") == source, "Inputs changed")
    run.clips.save(OUT, dict(code=e1.sha256_file(Path(__file__)), source=source, targets=digest(actual),
                             worst=residual, **report), verify)
    print("Verified content readers", len(keys))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify", action="store_true")
    audit(args.parse_args().verify)
