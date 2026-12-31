"""Commit both sets of short-training forecasts with the registered image coordinate systems."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from typing import Iterator
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_shape_training as audits
from analysis.mqr_jepa_intact_audit import check
from experiments import mqr_jepa_protected_forecasts as previous
from experiments import mqr_jepa_shape_training as training

fit, rgb, sha = previous.fit, previous.rgb, previous.sha
_original = previous.design


def parents(gpu: str) -> dict:
    marker = rgb.verified(training.OUT/"paired.json")
    return audits.confirmed(gpu, marker)


@contextmanager
def scope(group: str, gpu: str) -> Iterator[str]:
    with training.scope(group, gpu) as view:
        folder = training.OUT/group/"forecasts"
        cache = training.CACHE/group/"forecasts"

        def design(device: str) -> dict:
            check(device == gpu, "Changed physical device")
            files = (Path(__file__), Path(previous.__file__), training.OUT/"paired.json",
                     ROOT/"analysis/mqr_jepa_shape_forecasts.py", ROOT/"test_mqr_jepa_shape_forecasts.py")
            report = _original(device)
            report.update(view=view, group=group, coordinates="within_view_only")
            report["code"].update({str(p.relative_to(ROOT)):sha(p) for p in files})
            return report

        with patch.multiple(previous, OUT=folder, CACHE=cache, design=design):
            yield view


def collect(args) -> None:
    gpu = fit.old.bind()
    marker = None if args.pilot else parents(gpu)
    for key in training.VIEWS:
        with scope(key, gpu) as view:
            print("Forecasting", key, view, flush=True)
            previous.collect(args)
    if not args.pilot:
        check(marker == parents(gpu), "Changed training receipts")
    print("Verified both shape forecast panels", flush=True)


if __name__ == "__main__":
    collect(fit.baseline.options())
