"""Rebuild the two-segment action estimates and observation errors in independent arithmetic."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_observer_reference as manual
from analysis import mqr_jepa_predictor_content as metric
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_observer_predictions as experiment

study, fit, e1, data = experiment.study, experiment.fit, experiment.e1, experiment.data
OUT = study.OUT/"observer_scores.json"


def parameters(w: int, saved: dict) -> tuple[dict, dict]:
    nets = {mode:fit.retrieve(study.CACHE/f"{w}-{mode}.npz", receipt["final"])
            for mode, receipt in saved["weights"][str(w)].items()}
    return nets.pop("basis"), nets


def numpy_features(w: int, part: str, raw: dict, manifest: dict) -> dict:
    return {k:v.numpy() for k, v in study.features(w, part, raw, manifest).items()}


def coefficients(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Independent SPD solve in the original normalization."""
    n = x.shape[1]
    scale = (x*x).sum()/n
    return solve(x.T @ x+scale*.01*np.eye(n), x.T @ y, assume_a="pos")


def refit_calibration(train: dict, basis: dict, stats: dict) -> dict:
    """Validate both regression directions and both separate physical intervals."""
    mean, std = (np.array(stats[k], dtype=float) for k in ("mean", "std"))
    z, c = (train[k].astype(float) for k in ("original", "cls"))
    z -= z.mean(axis=(0, 1))
    c -= c.mean(axis=(0, 1))
    projection = coefficients(z.reshape(-1, z.shape[2]), c.reshape(-1, c.shape[2]))
    r = c-z @ projection
    expected = dict(project=projection, scale_z=np.sqrt(np.mean(z**2)),
                    scale_cls=np.sqrt(np.mean(c**2)), scale_r=np.sqrt(np.mean(r**2)), mean=mean, std=std)
    for key, name in (("center_z", "original"), ("center_cls", "cls")):
        expected[key] = train[name].mean(axis=(0, 1), dtype=float)
    z /= expected["scale_z"]
    r /= expected["scale_r"]
    c /= expected["scale_cls"]
    issued = train["command"].reshape(len(c), 50, 2).astype(float)*std+mean
    target = np.vstack([issued[:, i:i+k].sum(1)/std for i in (0, 25) for k in range(5, 26, 5)])
    for method, features in (("joint", np.dstack((z, r))), ("z_only", z), ("cls_only", c)):
        diff = np.vstack([features[:, t+q]-features[:, t] for t in (0, 5) for q in range(1, 6)])
        expected[method] = coefficients(diff, target)
    check(set(expected) == set(basis), "Unexpected calibration constants")
    return {k:manual.match(np.asarray(v, dtype=np.float32), basis[k], 2.e-6) for k, v in expected.items()}


def replay(basis: dict, nets: dict, x: dict, cache: dict) -> tuple[dict, dict, dict]:
    """Check every intervention separately and form targets only after replaying proposals."""
    z, cls, u = x["original"], x["cls"], x["command"].astype(float)
    measured = manual.encode(z, cls, basis)
    prefix = u[:, :5]
    physical = prefix.reshape(len(u), 25, 2)*basis["std"]+basis["mean"]
    rows = manual.inverse(basis, measured[:, 5], measured[:, 10], cls[:, 5], cls[:, 10])
    imagined = (x["prefix"].astype(float)-basis["center_z"])/basis["scale_z"]
    delta, forecasts = {}, {}
    for name, case in experiment.BRANCHES.items():
        net = nets[case.mode]
        path = manual.roll(measured[:, 0], imagined, prefix, net, case.mode, case.method)
        if name == "ring":
            forecasts["frozen"] = path[0]
        if name+"_forecast" in cache:
            delta[name] = manual.match(path[1], cache[name+"_forecast"])
            forecasts[name] = cache[name+"_forecast"].astype(float)
        record = manual.decide(measured[:, 5], measured[:, 10], u[:, 4], measured[:, 0],
                               physical, net, basis, case.mode, case.method, path)
        rows[name] = record["total"]
    total = np.stack([rows[k] for k in experiment.ARMS], axis=1)
    delta["total"] = manual.match(total, cache["total"])
    answers = u[:, 5:].reshape(len(u), 25, 2).sum(1)+25.*basis["mean"].astype(float)/basis["std"]
    cmd = np.square(cache["total"].astype(float)-answers[:, None]).mean(2)
    return delta, forecasts, dict(target=measured[:, 1:6], command=cmd)


def mask(design: dict) -> np.ndarray:
    """Which evaluation sources were shifted earlier under the longer temporal support?"""
    old = read(study.clips.OUT/"clips.json")
    earlier = dict(old["windows"][-study.clips.PARTS["evaluation"]:])
    n = data.PARTS["evaluation"]
    moved = np.array([earlier[e] != t for e, t in design["windows"][-n:]], dtype=bool)
    check(moved.sum() == data.MOVED["evaluation"], "Wrong late-window group")
    return moved


def forecasts(y: np.ndarray, prediction: np.ndarray) -> dict:
    """Do not mix the z and additional content errors in a single prediction score."""
    width = y.shape[2]//2
    z, r = np.split(np.square(prediction-y), 2, axis=2)
    retrieval_z = metric.retrieval(prediction[:, :, :width], y[:, :, :width])[0]
    retrieval = metric.retrieval(prediction, y)[0]
    return dict(z=z.mean(2), r=r.mean(2), retrieval_z=retrieval_z, retrieval=retrieval)


def summarize(samples: list[dict], moved: np.ndarray) -> dict:
    """Report both fixed-clock subgroups and all origins for every recording."""
    result = {}
    check(len(samples) == len(TRAIN) and moved.dtype == np.bool_ and moved.any() and (~moved).any(),
          "Incomplete source groups")
    for name, ids in (("all", np.ones_like(moved)), ("moved", moved), ("unchanged", ~moved)):
        result[name] = report = {}
        for key in samples[0]:
            x = np.stack([row[key] for row in samples])[:, ids]
            check(np.isfinite(x).all(), "Non-finite diagnostic")
            report[key] = dict(count=int(ids.sum()), mean=x.mean((0, 1)).tolist(),
                               weights=x.mean(1).tolist())
    return result


def verify_inputs() -> tuple:
    book = study.records()
    plans = read(experiment.OUT)
    check(plans["training"] == e1.sha256_file(study.OUT/"training.json")
          and plans["code"] == experiment.versions() and plans["arms"] == list(experiment.ARMS)
          and set(plans["records"]) == set(map(str, TRAIN)), "Unexpected prediction receipts")
    return book, plans, study.inputs()


def audit(verify: bool) -> None:
    book, plans, (design, raw, manifest) = verify_inputs()
    moved = mask(design)
    code = {p.name:e1.sha256_file(p) for p in (Path(__file__), Path(manual.__file__),
                                                Path(metric.__file__), ROOT/"test_mqr_jepa_observer_reference.py")}
    result = dict(code=code, inputs=e1.sha256_file(experiment.OUT), calibration={}, errors={},
                  shifted=moved.tolist(), paired={}, records={})
    batched, commands = {}, []
    for weight in TRAIN:
        w = str(weight)
        basis, nets = parameters(weight, book)
        train = numpy_features(weight, "fit", raw, manifest)
        result["calibration"][w] = refit_calibration(train, basis, design["normalization"])
        del train
        result["errors"][w] = {}
        for part in ("probe", "evaluation"):
            subset = plans["records"][w][part]
            x = numpy_features(weight, part, raw, manifest)
            check(digest(x["command"]) == subset["source"], "Inconsistent demonstration")
            values = fit.retrieve(experiment.filename(weight, part), subset["signatures"])
            delta, predictions, measures = replay(basis, nets, x, values)
            result["errors"][w][part] = delta
            if part == "evaluation":
                actual = measures["target"]
                predictions["ceiling"] = actual
                neutral = predictions["frozen"].copy()
                neutral[:, :, actual.shape[-1]//2:] = 0.
                predictions["zero_residual"] = neutral
                record = {}
                for name, pred in predictions.items():
                    evaluated = forecasts(actual, pred)
                    if name == "z_only":
                        evaluated = {k:evaluated[k] for k in ("z", "retrieval_z")}
                    batched.setdefault(name, []).append(evaluated)
                    record.update({name+"_"+k:v for k, v in evaluated.items()})
                command = {k:measures["command"][:, j] for j, k in enumerate(experiment.ARMS)}
                commands.append(command)
                record["command"] = measures["command"]
                result["records"][w] = fit.retain(study.CACHE/f"errors-{w}.npz", record, verify)
            print("Checked arrival estimates", w, part, flush=True)
        gc.collect()
    result["observation"] = {k:summarize(rows, moved) for k, rows in batched.items()}
    result["command"] = summarize(commands, moved)
    for key in ("z", "r"):
        for name, rows in batched.items():
            if key not in rows[0]:
                continue
            diff = np.stack([a[key][:, -1]-b[key][:, -1]
                             for a, b in zip(rows, batched["frozen"], strict=True)])
            result["paired"][name+"_"+key] = metric.contrast(diff)
    for name in experiment.ARMS:
        result["paired"]["command_"+name] = metric.contrast(
            np.stack([r[name]-r["fixed_joint"] for r in commands]))
    for a, b in (("ring", "instant"), ("ring", "ring_reset"), ("ring", "ring_swap"),
                 ("ring", "ring_uncalibrated"), ("forecast_only", "raw_only"), ("forecast_only", "neither")):
        result["paired"][a+"_minus_"+b] = metric.contrast(np.stack([r[a]-r[b] for r in commands]))
    study.clips.save(OUT, result, verify)
    print("Verified arrival estimates", len(experiment.ARMS), len(moved), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
