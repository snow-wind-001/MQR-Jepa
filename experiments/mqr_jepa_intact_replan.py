"""Add bounded-intent E1 modes while retaining the archived Direct runner."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import mqr_jepa_intact_eval as e1
from mqr.jepa import intact_ring as base
from mqr.jepa.intact_replan import MODES, ReplanConfig, ReplanMixin, source_hashes


def config(*, mode: str, gain: float, harmonic: float, steer_intent: bool,
           steer_prediction: bool) -> ReplanConfig:
    """No alternative routing of this update to the predictor is supported."""
    if not (steer_intent and steer_prediction and harmonic == .75):
        raise ValueError("Do not combine replan with intent-only, forecast-only or harmonic options")
    return ReplanConfig(mode, gain)


@contextmanager
def registered():
    """Bind the new adapter locally, leaving all legacy cells unchanged."""
    original = e1.run_cell
    initial = source_hashes()

    def dispatch(evaluator, args, task, train_seed, seed, mode, *rest):
        if mode not in MODES:
            return original(evaluator, args, task, train_seed, seed, mode, *rest)
        if initial != source_hashes():
            raise RuntimeError("Replan source changed")
        with patch.object(base,"RingConfig",config), patch.object(base,"DirectRingMixin",ReplanMixin):
            row = original(evaluator, args, task, train_seed, seed, mode, *rest)
        if initial != source_hashes() or row["adapter"]["sources"] != initial:
            raise RuntimeError("Reject cell with changed replan source")
        return row

    with patch.object(e1, "MODES", e1.MODES+MODES), patch.object(e1,"run_cell",dispatch):
        yield


if __name__ == "__main__":
    with registered():
        e1.main()
