"""Audit FP32 addition and the pre-additive JEPA memory independently."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_rgb_reprojection as original
from analysis.mqr_jepa_intact_audit import check, read
from mqr.jepa.predictive_memory import MotionMemory

audit, sha = original.independent, original.sha
FAILURE = "8bfa5675c08beaae8aea851ccda61d31f7ff02425bf65274c18ea7cc8b376521"
DESIGN = "e792e4b194b99177a72bc3dba16b36c3c8751b0ce68fcda14087c2b7e5255eb1"
SUBMITTED = "de108b89c34902ec0583edcd1dd4e55ec8f62dc7034832a479a18cd76aa1601b"
LIMIT = 2.e-5


def decompose(actual: np.ndarray, nominal: np.ndarray, delta: np.ndarray, reference: np.ndarray) -> dict:
    """Check the addition at native precision and the memory increment in double."""
    check(actual.dtype == nominal.dtype == delta.dtype == np.float32 and reference.dtype == np.float64
          and actual.size > 0 and all(x.shape == actual.shape and np.isfinite(x).all()
                                      for x in (actual, nominal, delta, reference)), "Invalid numeric audit")
    exact = nominal.astype(float)+delta
    check(actual.tobytes() == exact.astype(np.float32).tobytes(), "Wrong rounded sum")
    add = np.abs(actual-exact)
    upper = np.nextafter(actual, np.float32(np.inf)).astype(float)
    lower = np.nextafter(actual, np.float32(-np.inf)).astype(float)
    radius = .5*np.where(exact > actual, upper-actual, actual-lower)
    check(np.isfinite(radius).all() and (add <= radius).all(), "Too much FP32 addition error")
    independent = reference-nominal
    correction = audit.ref.deviation(delta, independent, LIMIT, "pre-addition memory")
    error = np.abs(actual-reference)
    distance = np.maximum(error-.5*np.where(reference > actual, upper-actual, actual-lower), 0.)
    check(distance.max() <= LIMIT, "Not explained by final rounding")
    return dict(correction=correction, addition=float(add.max()), outside=float(distance.max()),
                original=float(error.max()), exceeded=int((error > LIMIT).sum()), total=actual.size)


@torch.inference_mode()
def increments(current: torch.Tensor, actions: torch.Tensor, nominal: torch.Tensor,
               state: dict, kind: str, method: str) -> torch.Tensor:
    """Measure the correction directly at the final linear layer before rounding."""
    if kind == "frozen" or method == "off":
        return torch.zeros_like(nominal)
    with torch.random.fork_rng(devices=[]):
        net = MotionMemory(kind).eval()
    net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()}, strict=True)
    net.to(current.device)
    origin = net.initial_state(len(current))
    deltas = []
    handle = net.recurrent.output.register_forward_hook(lambda _m, _x, y:deltas.append(y))
    try:
        for z, u, prediction in zip(current.unbind(1), actions.unbind(1), nominal.unbind(1), strict=True):
            _, origin = net.correct(z, u, prediction, origin, method)
    finally:
        handle.remove()
    check(len(deltas) == actions.size(1), "Missing pre-sum capture")
    return torch.stack(deltas, 1)


@torch.inference_mode()
def correction(model, start: torch.Tensor, actions: torch.Tensor, forecast: torch.Tensor,
               parameters: dict, kind: str, method: str) -> dict:
    current = torch.cat((start[:, None], forecast[:, :-1]), dim=1)
    upstream = audit.nominal(model, current, actions)
    values = [audit.array(v) for v in (current, actions, upstream)]
    reference, hidden = audit.ref.rebuild(*values, parameters, kind, method)
    delta = increments(current, actions, upstream, parameters, kind, method)
    check(torch.equal(upstream+delta, forecast), "Original FP32 prediction did not reproduce")
    result = decompose(audit.array(forecast), values[2], audit.array(delta), reference)
    drift = 0.
    if hidden is not None and kind not in ("gru", "sum"):
        drift = float(np.abs(np.linalg.norm(hidden, axis=2)-
                             np.linalg.norm(parameters["recurrent.initial"].astype(float))).max())
        check(drift < 1.e-10, "Nonorthogonal memory")
    return dict(result, double_norm=drift)


def provenance() -> dict:
    base = original.study.OUT
    log = original.study.fit.clips.HOME/"log/rgb_reprojection-double-1.log"
    paths = [Path(__file__), ROOT/"test_mqr_jepa_projection_precision.py",
             ROOT/"analysis/mqr_jepa_projection_precision_protocol.md"]
    check(sha(log) == FAILURE and sha(base/"design.json") == DESIGN
          and sha(base/"receipts.json") == SUBMITTED, "Different projection run")
    return dict(failure=FAILURE, design=DESIGN, submitted=SUBMITTED,
                code={str(p.relative_to(ROOT)):sha(p) for p in paths}, limit=LIMIT)


def inspect_predictions(verify: bool) -> None:
    base = original.study.OUT
    plan = provenance()
    store = original.study.fit.clips.save
    path = base/"precision.json"
    store(path, plan, verify)
    with patch.object(audit, "correction", correction):
        original.audit(verify)
    check(plan == provenance(), "Changed precision audit")
    if verify:
        final = sha(base/"scores.json")
        check(read(base/"scores.verified.json") == dict(record=final), "Missing full second audit")
        store(path.with_suffix(".verified.json"), dict(record=final, precision=sha(path)), False)
    print("Verified split precision", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    inspect_predictions(parser.parse_args().verify)
