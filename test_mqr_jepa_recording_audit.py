"""Independent whole-prefix reconstruction and content diagnostics on synthetic inputs."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_recording as ref
from experiments import mqr_jepa_recording as run


class RecordingAuditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(32792)
        self.ids = np.repeat(np.arange(12), 3)
        self.data = dict(z=rng.normal(size=(36, 11, 13)), one_step=rng.normal(size=(36, 5, 13)),
                         context=rng.normal(size=(36, 5, 13)), raw=rng.normal(size=(36, 50, 2)),
                         starts=np.column_stack((self.ids, np.tile([0, 25, 50], 12))))
        device = patch.object(run, "DEVICE", "cpu")
        device.start()
        self.addCleanup(device.stop)

    def test_matches_matrix_rotations_and_independent_full_prefix(self):
        for output in ("policy", "f5", "f15", "f25"):
            estimates, logs = run.simulate(self.data, output, 4, 12)
            residuals = ref.verify(output, self.data, estimates, logs, 4)
            self.assertLess(max(residuals.values()), 1.e-11)

    def test_reject_changed_receipt(self):
        estimates, logs = run.simulate(self.data, "f5", 4, 12)
        logs["logs"]["ring"]["rounds"][1]["support"] += 1
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            ref.verify("f5", self.data, estimates, logs, 4)

    def test_pair_is_chance_for_constant_output(self):
        x = self.data["z"][:12, 5]
        y = self.data["z"][:12, 6]
        for a, value in ((y, 1.), (-y, 0.), (np.zeros_like(y), .5)):
            pair, retrieve = ref.correspondence(a, y, x, self.ids[:12])
            self.assertTrue(np.all(pair == value))
            if value == 1.:
                self.assertTrue(retrieve.all())

    def test_hold_frame_has_no_predicted_change(self):
        z = self.data["z"]
        metrics = ref.metrics(z[:, 5], z[:, 10], z, self.ids, "f25")
        self.assertTrue(np.all(np.asarray(metrics["pair_change"]) == .5))
        r = ref.spread(z[:, 5], z[:, 10], z, 0, 12, self.ids, "f25")
        self.assertEqual(r["variance_change"], 0.)

    def test_interval_uses_episode_batches(self):
        d = np.tile([1., 2., 3., -2.], 14)
        self.assertEqual(ref.compare(d)["interval"], [1., 1.])
        with self.assertRaises(ValueError):
            ref.compare(d.repeat(6))


if __name__ == "__main__":
    unittest.main()
