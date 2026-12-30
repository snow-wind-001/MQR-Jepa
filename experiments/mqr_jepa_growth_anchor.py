"""Ablate motor anchoring in learned residuals only, preserving all earlier files and controls."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_growth_stream as old
from mqr.jepa import growth_stream as growth

e1, history, frames, enc = old.e1, old.history, old.frames, old.enc
ARMS, FORECASTS = old.ARMS, old.FORECASTS
PROTOCOL = ROOT/"analysis/mqr_jepa_growth_anchor_protocol.md"
OUTPUT = frames.OUT/"growth_anchor_plans.json"
CACHE = enc.HOME/"cache/pusht-growth-anchor"
old_versions = old.versions
original_anchor = growth.Metric.anchor
original_predict = growth.Snapshot.predict


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, ROOT/"test_mqr_jepa_growth_anchor.py",
             ROOT/"analysis/mqr_jepa_growth_stream.py", frames.OUT/"growth_stream_plans.json",
             frames.OUT/"growth_stream.json")
    return {**old_versions(), **{str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in files}}


def unmodified(self: growth.Metric, plan: growth.Plan) -> torch.Tensor:
    return plan.path[:, -1].double()


def separate_control(self: growth.Snapshot, plan: growth.Plan) -> dict:
    """Preserve the inverse-only control's prior coordinate for scoring, too."""
    preds = original_predict(self, plan)
    if self.w is not None:
        preds["signed"] = original_anchor(growth.Metric(self.w, plan.scale), plan)
    return preds


@contextmanager
def intervention():
    """Use in the single-process offline executor only."""
    with patch.object(growth.Metric, "anchor", unmodified), patch.object(growth.Snapshot, "predict", separate_control):
        yield


def load(key: str, hashes: dict) -> dict:
    with patch.object(old, "CACHE", CACHE):
        return old.load(key, hashes)


def run(verify: bool) -> None:
    parent = read(old.OUTPUT)
    check(parent["code"] == old_versions() and read(frames.OUT/"growth_stream.json")["parent"] ==
          e1.sha256_file(old.OUTPUT), "Unverified anchor comparison")
    with intervention(), patch.object(old, "CACHE", CACHE), patch.object(old, "OUTPUT", OUTPUT), \
            patch.object(old, "versions", versions):
        old.run(verify)
    check(parent["code"] == old_versions(), "Unexpected source drift")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
