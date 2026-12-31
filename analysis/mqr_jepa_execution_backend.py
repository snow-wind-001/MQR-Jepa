"""Reproduce both UR5 execution submissions with the actual cuDNN policy of each run."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_execution_precision as split
from analysis.mqr_jepa_intact_audit import check

original_grid, original_source = split.replay_grid, split.provenance
LOCKED = {
    "analysis/mqr_jepa_execution_precision.py": "e8ea828cfa8f203f138139c264874cee55bc9e2450798bdf6ace8c6855a00345",
    "analysis/mqr_jepa_execution_precision_protocol.md": "cfe3f08fc2d265a3f902ce1199e8fe98e43901f02266d72dc955ba0575ab43b5",
    "test_mqr_jepa_execution_precision.py": "3aa9ca2e7ee0627f1a2bf1381f3a6694687560d3d656767a40fafbff65dcc4fd",
    ".external/jepa-study/log/execution_precision-double-1.log": "8d75bcfe2382673ed8db085a6a7d3736524edf2d52281c04b58789cc2cc02332",
    ".external/jepa-study/log/ur5_precision_diagnose-old-1.log": "b78907294d78256cbf37fe5d3d9bfb1ef9826200572f3547108c7a8d8dc7dc3d",
    ".external/jepa-study/log/ur5_precision_diagnose-new-2.log": "3519b119372caf6e814f5d55dff246e70d54cf3a8863cad6dce044187806dbf7",
}


def provenance(root: Path) -> dict:
    details = original_source(root)
    check(all(split.sha(ROOT / k) == v for k, v in LOCKED.items()), "Missing previous precision check")
    files = [Path(__file__), ROOT / "analysis/mqr_jepa_execution_backend_protocol.md",
             ROOT / "test_mqr_jepa_execution_backend.py"]
    return dict(details, attempts=LOCKED, supplementary={str(p.relative_to(ROOT)): split.sha(p) for p in files},
                cuDNN=dict(archive=True, stream=False))


@contextmanager
def setting(enabled: bool):
    """Temporarily change just cuDNN TF32 permission and restore it even after exceptions."""
    backend = torch.backends.cudnn
    previous = backend.allow_tf32
    try:
        backend.allow_tf32 = enabled
        check(backend.allow_tf32 == enabled, "Unavailable cuDNN flag")
        yield
    finally:
        backend.allow_tf32 = previous


def aligned(legacy: np.ndarray, stream: np.ndarray) -> None:
    """Old entry returns FP32, the execution entry immediately widens that FP32 output."""
    check(legacy.dtype == np.float32 and stream.dtype == np.float64, "Unexpected forecast precision")
    split.require_same(legacy.astype(np.float64), stream)


def replay_grid(model, data: dict, stats: np.ndarray, actions: np.ndarray, live: np.ndarray) -> dict:
    """Run every actual prefix at the four combinations of forecast entry and cuDNN setting."""
    check(not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
          and torch.are_deterministic_algorithms_enabled(), "Wrong execution profile")
    forecast, imagine = split.archive.forecast, split.run.channel.imagine
    pending, deltas = {}, []

    def archive_entry(*args):
        check(not pending, "Unpaired archived batch")
        for enabled in (False, True):
            with setting(enabled):
                computed = forecast(*args)
                pending[enabled] = computed["context"].cpu().numpy()
        return computed

    def stream_entry(*args):
        check(set(pending) == {False, True}, "Missing paired original")
        for enabled in (True, False):
            with setting(enabled):
                result = imagine(*args)
                aligned(pending[enabled], result.cpu().numpy())
        deltas.append(split.variation(pending[True], pending[False]))
        pending.clear()
        return result

    with patch.object(split.archive, "forecast", archive_entry), patch.object(split.run.channel, "imagine", stream_entry):
        result = original_grid(model, data, stats, actions, live)
    check(not pending and not torch.backends.cudnn.allow_tf32 and split.archive.forecast is forecast
          and split.run.channel.imagine is imagine, "Residual profile or lost batch")
    steps = result["chunk_sizes"]
    check(len(deltas) == sum(map(len, steps.values())), "Unpaired profiles")
    at = 0
    for key, sizes in steps.items():
        cells = deltas[at:at+len(sizes)]
        check(all(c["total"] == n*5*192 for c, n in zip(cells, sizes, strict=True)),
              "Misaligned batch lengths")
        merged = {k: (max if k == "maximum" else sum)(row[k] for row in cells) for k in cells[0]}
        check(merged == result["call_"+key], "Unexplained discrepancy between forecast entry points")
        result["cudnn_"+key] = cells
        at += len(cells)
    result["equal_setting_exact"] = True
    return result


def audit(verify: bool) -> None:
    with patch.object(split, "provenance", provenance), patch.object(split, "replay_grid", replay_grid):
        split.audit(verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
