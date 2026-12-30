"""Expose first-block history scaling to the original E1 runner."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_reset as reset
from mqr.jepa import intact_ring as base
from mqr.jepa.intact_retention import MODES, RetentionConfig, RetentionMixin, source_hashes


def config(*, mode: str, gain: float, harmonic: float, steer_intent: bool,
           steer_prediction: bool) -> RetentionConfig:
    if not (steer_intent and steer_prediction and harmonic == .75):
        raise ValueError("Retention modifies only the first actor's history input on replan")
    return RetentionConfig(mode, gain)


@contextmanager
def registered():
    """Restore the normal factory and mode list even when a cell fails."""
    original = e1.run_cell
    initial = source_hashes()

    def dispatch(evaluator, args, task, train_seed, seed, mode, *rest):
        if mode not in MODES:
            return original(evaluator, args, task, train_seed, seed, mode, *rest)
        if initial != source_hashes():
            raise RuntimeError("Retention source changed")
        with patch.object(base, "RingConfig", config), patch.object(base, "DirectRingMixin", RetentionMixin):
            row = original(evaluator, args, task, train_seed, seed, mode, *rest)
        if initial != source_hashes() or row["adapter"]["sources"] != initial:
            raise RuntimeError("Reject changed retention source")
        return row

    with patch.object(e1, "MODES", e1.MODES + MODES), patch.object(e1, "run_cell", dispatch):
        yield


if __name__ == "__main__":
    with registered(), reset.registered():
        e1.main()
