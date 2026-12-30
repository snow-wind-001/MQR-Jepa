"""Probe the UR5 driver at the data/decision boundary without downloading a dataset."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import mqr_jepa_recording as run


class RecordingDecisionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(30271)
        self.ids = np.repeat(np.arange(12), 2)
        self.src = dict(z=rng.normal(size=(24, 11, 12)), one_step=rng.normal(size=(24, 5, 12)),
                        context=rng.normal(size=(24, 5, 12)), raw=rng.normal(size=(24, 50, 2)),
                        starts=np.column_stack((self.ids, np.tile([0, 25], 12))))
        self.rows = np.arange(8, 16)
        device = patch.object(run, "DEVICE", "cpu")
        device.start()
        self.addCleanup(device.stop)

    def test_policy_does_not_use_future_commands_or_intermediate_images(self):
        before, _ = run.simulate(self.src, "policy", 4, 12)
        self.src["context"][:] = np.nan
        self.src["z"][:, 6:10] = np.nan
        self.src["raw"][self.rows, 25:] *= -1
        after, _ = run.simulate(self.src, "policy", 4, 12)
        for k in before:
            np.testing.assert_array_equal(after[k][:8], before[k][:8])
        self.assertFalse(np.allclose(after["ring"][8:], before["ring"][8:]))

    def test_visual_cannot_see_goal_or_later_actions(self):
        for step in (5, 15, 25):
            task = f"f{step}"
            altered = {k: v.copy() for k, v in self.src.items()}
            altered["z"][self.rows, 6:] = np.nan
            altered["context"][self.rows, step//5:] = np.nan
            altered["raw"][self.rows, 25+step:] = np.nan
            a, b = [run.inputs(d, self.rows, task) for d in (self.src, altered)]
            self.assertTrue(torch.equal(a[0].raw_events(), b[0].raw_events()))
            for x, y in zip(a[1], b[1]):
                self.assertTrue(torch.equal(x, y))

    def test_visual_cannot_fit_before_deciding(self):
        before, _ = run.simulate(self.src, "f25", 4, 12)
        self.src["z"][self.rows, 10] *= -1.
        after, _ = run.simulate(self.src, "f25", 4, 12)
        for k in before:
            np.testing.assert_array_equal(after[k][:8], before[k][:8])
        self.assertFalse(np.allclose(after["ring"][8:], before["ring"][8:]))

    def test_same_support_at_start(self):
        result, log = run.simulate(self.src, "f5", 4, 12)
        for mode in run.methods("f5"):
            info = log["logs"][mode]
            self.assertEqual([r["support"] for r in info["rounds"]], [8, 16])
            np.testing.assert_allclose(result[mode][:8], result[mode+"_fixed"][:8], atol=1.e-12)
        for sham in ("mean", "wrong", "wrong_change"):
            np.testing.assert_allclose(result[sham][:8], result["ring"][:8], atol=1.e-12)

    def test_support_bound_only_modifies_training_labels(self):
        commands = self.src["raw"].copy()
        cap = run.threshold(run.tensor(commands[:8, 25:]))
        self.src["raw"][self.rows, 25:] *= 100.
        truth = self.src["raw"].copy()
        y = run.labels(self.src, self.rows, "policy", cap).reshape(-1, 25, 2)
        self.assertAlmostEqual(float(y.norm(dim=2).max()), float(cap))
        np.testing.assert_array_equal(self.src["raw"], truth)

    def test_split_rejects_missing_episodes(self):
        for ids in (self.ids[::-1], self.ids[self.ids != 9]):
            with self.assertRaises(ValueError):
                run.schedule(ids, 4, 12)


if __name__ == "__main__":
    unittest.main()
