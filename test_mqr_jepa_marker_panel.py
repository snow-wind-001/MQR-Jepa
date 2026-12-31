"""The same-action baseline is causal and the sampling unit is the original episode."""
from __future__ import annotations

import argparse
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_marker_panel as audit
from experiments import mqr_jepa_marker_panel as panel


class MarkerPanelTests(unittest.TestCase):
    def test_no_public_access_before_admission(self):
        args = argparse.Namespace(phase="freeze", backend="mesa", pilot=0, selection="", resume=False,
                                  verify=False)
        with patch.object(panel.gate, "admitted", side_effect=ValueError("unreleased")), \
                patch.object(panel, "setup", side_effect=AssertionError("read public data early")):
            with self.assertRaisesRegex(ValueError, "unreleased"):
                panel.prepare(args)
        args.pilot = 1
        with self.assertRaises(ValueError):
            panel.prepare(args)

    def test_world_receives_only_evaluator_inputs(self):
        row = dict(task="pusht", train_seed=0, eval_seed=1, n_eval=100, starts=[[1, 2]],
                   environment_seeds=None, evaluation_config=dict(world={}, target=3),
                   trace=dict(initial_history_sha256="a", solver_calls=[2], live_steps=[35]),
                   episode_successes=[True], future=np.ones(1))
        x = panel.inputs(row)
        self.assertEqual(set(x), {"task", "train_seed", "eval_seed", "n_eval", "starts", "environment_seeds",
                                  "evaluation_config", "trace"})
        self.assertEqual(x["trace"], dict(initial_history_sha256="a"))
        self.assertEqual(x["evaluation_config"], dict(world={}))

    def test_reuse_is_per_slot_full_length_and_byte_exact(self):
        q = np.zeros((len(panel.NAMES), 25, 2), np.float32)
        q[1, -1, 0] = -0.
        q[3:5, -1, 0] = 2.
        self.assertEqual(panel.mapping(q)[:6], [0, 1, 0, 3, 3, 0])
        for v in (q[:, :24], q.astype(float), q * np.nan):
            with self.assertRaises(ValueError):
                panel.mapping(v)

    def test_earlier_stops_cannot_explain_later_revisions(self):
        size = (100, len(panel.NAMES))
        queues = np.zeros((*size, 25, 2), np.float32)
        end = np.full(size, 50, int)
        ok = np.zeros_like(end, bool)
        ok[0] = True
        end[0] = 26
        queues[0, 1, 2] = 1.
        z = audit.summarize(ok, end, queues, ok)
        self.assertEqual(z["ring"]["vs_direct"]["plan"], 1)
        self.assertEqual(z["ring"]["vs_direct"]["issued"], 0)
        end[0, 1] = 27
        with self.assertRaises(ValueError):
            audit.summarize(ok, end, queues, ok)
        queues[0, 1, 0] = 1.
        self.assertEqual(audit.summarize(ok, end, queues, ok)["ring"]["vs_direct"]["issued"], 1)
        end[0, 1] = 25
        with self.assertRaises(ValueError):
            audit.summarize(ok, end, queues, ok)

    def test_cluster_sign_enumeration(self):
        for numbers in ([0, 0], [3, 3, -2, 3], [-2, 1, 0, -1, 1, 2], [1, 1, 1]):
            reference = [abs(np.dot(s, numbers)) >= abs(sum(numbers))
                         for s in product((1, -1), repeat=len(numbers))]
            self.assertEqual(audit.exact(numbers), float(np.mean(reference)))
        with self.assertRaises(ValueError):
            audit.exact([0.5])

    def test_policy_limit_and_total_not_confused_with_timing(self):
        shape = (3, len(panel.NAMES))
        q = np.zeros((*shape, 25, 2), np.float32)
        q[1, 1, 5, 0], q[2, 1, 4, 0] = 1., .5
        q[1:, 2, 8, 0] = .5
        raw = q[1:, 1:].astype(float)
        raw[0, 0, 5, 0] = 2.
        live = np.zeros(shape, bool)
        live[1:, 1:3] = True
        y = np.zeros_like(live)
        y[1:, 1] = True
        out = audit.shifts(q, np.array([1, 2]), dict(uncapped=raw), np.ones((2, 2)), y, live)
        self.assertEqual(out["uniform"], dict(both=2, clear=1, saved=1, lost=0,
                                               dose_before_gap_sum=1.5, dose_after_gap_sum=.5))

    def test_joint_source_signs_share_all_draws_and_weights(self):
        size = (100, len(panel.NAMES))
        y = np.zeros(size, bool)
        y[:2, 1] = True
        u = np.zeros((*size, 25, 2), np.float32)
        u[:2, 1, 0, 0] = 1.
        summary = audit.summarize(y, np.full(size, 50, int), u, y)
        trials = {f"task-s{w}-e{e}": dict(task="task", starts=[[i//2, i % 2] for i in range(100)],
                                        summary=summary) for w in (0, 42, 3072) for e in (0, 1, 42)}
        result = audit.inference(trials, ["task"], [0, 42, 3072], [0, 1, 42])
        effects = result["macro"]["ring_minus_direct"]
        self.assertEqual((effects["net"], effects["clusters"], effects["nonzero"]), (18, 50, 1))
        self.assertEqual((effects["source_p"], effects["source_holm"]), (1., 1.))
        self.assertEqual(effects["p"], .25)


if __name__ == "__main__":
    unittest.main()
