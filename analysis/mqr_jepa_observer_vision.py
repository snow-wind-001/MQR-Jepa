"""Independently solve physical readouts and measure the role of projected-away features."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_probe as reference
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_observer_vision as run

e1, fit, data = run.e1, run.fit, run.data
OUT = run.submitted.study.OUT/"vision.json"


def replay(x: np.ndarray, answer: np.ndarray, inputs: dict, method: str, archived: dict) -> float:
    """Compare independent ridge predictions before exposing the scoring answer."""
    estimate = reference.independent(x, answer, method)
    check(set(archived) == set(inputs).union({"shifted_labels"}), "Missing diagnostic control")
    error = 0.
    for name, query in inputs.items():
        actual = estimate(query)
        error = max(error, run.submitted.manual.match(actual[:, :, 0], archived[name], 1.e-6))
        if name == "actual":
            error = max(error, run.submitted.manual.match(actual[:, :, 1], archived["shifted_labels"], 1.e-6))
    return error


def audit(verify: bool) -> None:
    bundle = run.inventory()
    report = read(run.OUT)
    check(report["code"] == run.design() and report["gpu"] == bundle[0]["gpu"]
          and set(report["records"]) == set(map(str, TRAIN)), "Unverified diagnostic inputs")
    training = run.states("probe")
    scale = training.std((0, 1)).clip(1.e-10)
    confirmed, discrepancies = {}, {}
    for w in TRAIN:
        x, inputs = run.inputs(w, bundle)
        for level in run.LEVELS:
            for method in run.KERNELS:
                values = fit.retrieve(run.filename(w, level, method), report["records"][str(w)][level][method])
                error = replay(x[level], training, inputs[level], method, values)
                discrepancies[f"{w}-{level}-{method}"] = error
                for name, predictions in values.items():
                    confirmed.setdefault(f"{method}_{level}_{name}", []).append(predictions)
                print("Rebuilt diagnostic probe", w, level, method, flush=True)
    answer = run.states("evaluation")
    moved = run.submitted.mask(read(data.OUT/"clips.json"))
    scores = {name:[reference.errors(y, answer, scale) for y in outputs] for name, outputs in confirmed.items()}
    summary = {name:run.submitted.summarize(v, moved) for name, v in scores.items()}
    contrasts = {}
    for kernel in run.KERNELS:
        for a, b in (("cls_actual", "projected_actual"), ("joint_actual", "projected_actual"),
                     ("joint_ring_r", "joint_start"), ("joint_ring_r", "joint_zero"),
                     ("joint_ring_r", "joint_ring_reset_r"), ("joint_ring_r", "joint_actual"),
                     ("joint_ring_full", "joint_ring_reset_full"), ("joint_forecast_only_r", "joint_start")):
            left, right = scores[kernel+"_"+a], scores[kernel+"_"+b]
            result = contrasts[kernel+"_"+a+"_minus_"+b] = {}
            for name in ("object", "pusher", "yaw_deg", "speed", "accurate"):
                changes = np.stack([x[name][:, 0].astype(float)-y[name][:, 0].astype(float)
                                    for x, y in zip(left, right, strict=True)])
                result[name] = run.submitted.metric.contrast(changes)
    entry = dict(submissions=e1.sha256_file(run.OUT), rebuild=discrepancies, scale=scale.tolist(),
                 summary=summary, contrasts=contrasts)
    data.clips.save(OUT, entry, verify)
    print("Verified visual information diagnostics", len(discrepancies), len(confirmed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
