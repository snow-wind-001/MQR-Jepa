"""Synthetic development-only checks. Never inspect the real joint record during tests."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_marker_gate as gate


def make(delta: tuple[int, int, int]) -> dict:
    w = np.repeat(np.tile(gate.TRAIN, 16), 16)
    wins = np.zeros((768, len(gate.NAMES)), dtype=bool)
    for i, count in enumerate(delta):
        rows = np.flatnonzero(w == gate.TRAIN[i])[:abs(count)]
        wins[rows, int(count > 0)] = True
    changed = wins != wins[:, :1]
    return dict(success=wins, weight=w, stop=np.full(wins.shape, 50, dtype=np.int16),
                live=np.ones(len(w), bool), direct_sent=changed.copy(), direct_plan=changed,
                eligible=changed.copy())


def decision(*deltas: tuple[int, int, int]) -> dict:
    return gate.decision({k: gate.recompute(make(deltas[j] if j < len(deltas) else (0, 0, 0)))
                          for j, k in enumerate(gate.TASKS)})


class MarkerGateTests(unittest.TestCase):
    def test_gate_exact_three_conditions(self):
        self.assertTrue(decision((1, 1, -1))["advance"])
        self.assertFalse(decision((7, 0, 0))["advance"])
        self.assertFalse(decision((0, 0, 0))["advance"])
        self.assertFalse(decision((1, 1, -2))["advance"])
        self.assertFalse(decision((5, 2, 3), (0, 0, -1))["advance"])
        self.assertEqual(decision((2, 4, -3), (-1, -2, 4))["weights"], [1, 2, 1])

    def test_unexplained_score_or_early_stop(self):
        for key in ("direct_sent", "direct_plan", "eligible"):
            row = make((1, 2, -1))
            row[key].fill(False)
            with self.assertRaises(ValueError):
                gate.recompute(row)
        row = make((0, 0, 0))
        row["stop"][200, :] = 25
        with self.assertRaises(ValueError):
            gate.recompute(row)
        row["live"][200] = False
        row["success"][200] = True
        gate.recompute(row)
        row["stop"][200, 2] = 24
        with self.assertRaises(ValueError):
            gate.recompute(row)

    def test_all_source_files_required_before_any_scores(self):
        with TemporaryDirectory() as folder, patch.object(gate, "OUT", Path(folder)), \
                patch.object(gate, "read", side_effect=AssertionError("read too early")):
            with self.assertRaisesRegex(ValueError, "Incomplete four-task"):
                gate.recalculate()

    def test_receipts_include_first_physics(self):
        with TemporaryDirectory() as folder, patch.object(gate, "OUT", Path(folder)):
            names = ["marker_control.json"]
            for task in gate.TASKS:
                for stage in ("inputs", "mesa", "mesa/completion", "mesa/finish",
                              "mesa/marker", "mesa/marker/control"):
                    for key in (("requests" if stage == "mesa/marker" else "submitted"),
                                ("outcomes" if stage.endswith("control") else "audit")):
                        names.append(f"{task}/{stage}/{key}.json")
            for name in names:
                path = gate.OUT / name
                path.parent.mkdir(parents=True, exist_ok=True)
                gate.write(path, {"source": name})
                gate.write(path.with_suffix(".verified.json"), dict(record=gate.sha(path)))
            self.assertEqual(len(gate.snapshot()), 49)
            (gate.OUT / "cube/mesa/audit.verified.json").unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete four-task"):
                gate.snapshot()

    def test_stale_seal_or_false_gate_refuses_launch(self):
        with TemporaryDirectory() as folder, patch.object(gate, "OUT", Path(folder)):
            out = gate.OUT / "marker_gate.json"
            gate.write(out, dict(advance=False))
            gate.write(out.with_suffix(".verified.json"), dict(record=gate.sha(out)))
            with patch.object(gate, "recalculate", return_value=dict(advance=False)):
                with self.assertRaises(ValueError):
                    gate.admitted()
            out.write_text('{"advance":true}')
            with self.assertRaises(ValueError):
                gate.admitted()

    def test_pooled_false_positive_and_wrong_weights(self):
        row = gate.recompute(make((1, 1, 0)))
        row["ring"]["direct"]["lost"] += 1
        with self.assertRaises(ValueError):
            gate.decision({k: row for k in gate.TASKS})
        row = make((1, 1, 0))
        row["weight"][0] = 42
        with self.assertRaises(ValueError):
            gate.recompute(row)


if __name__ == "__main__":
    unittest.main()
