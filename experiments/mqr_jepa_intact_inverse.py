"""Use the unchanged E1 runner with a one-observation motor response update."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_intact_eval as e1
from mqr.jepa import intact_frame as base
from mqr.jepa.intact_inverse import InverseConfig, InverseFeedback, MODES, source_hashes


@contextmanager
def registered():
    """Bind only the requested modes, including the original trace instrumentation."""
    original = e1.run_cell
    initial = source_hashes()

    def dispatch(evaluator, args, task, train_seed, seed, mode, *rest):
        if mode not in MODES:
            return original(evaluator, args, task, train_seed, seed, mode, *rest)
        if initial != source_hashes() or args.harmonic != .75:
            raise RuntimeError("Use unchanged sources and default harmonic setting")
        with patch.object(base, "FRAME_MODES", base.FRAME_MODES+MODES), patch.object(base, "FrameConfig", InverseConfig), \
                patch.object(base, "FrameFeedback", InverseFeedback):
            result = original(evaluator, args, task, train_seed, seed, mode, *rest)
        if initial != source_hashes() or result["adapter"]["sources"] != initial:
            raise RuntimeError("Response operator changed during evaluation")
        return result

    with patch.object(e1, "MODES", e1.MODES+MODES), patch.object(e1, "run_cell", dispatch):
        yield


if __name__ == "__main__":
    with registered():
        e1.main()
