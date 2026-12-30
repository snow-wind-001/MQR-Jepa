"""No-dataset checks of order-specific training features and identity of the baseline."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_intervention_tokens as audit
from experiments import mqr_jepa_intervention_tokens as run


class InterventionFeatures(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(94717)
        self.z = rng.standard_normal((4, 192), dtype=np.float32)
        self.u = rng.standard_normal((4, 5, 10), dtype=np.float32)
        self.start, self.action = run.paired.inputs(self.z, self.u)

    def test_physical_action_blocks(self):
        a = self.action.reshape(4, 4, 25, 2)
        norm = dict(mean=[0., 0.], std=[1., 1.])
        np.testing.assert_array_equal(run.normalize(a, norm), self.action)
        with self.assertRaises(ValueError):
            run.normalize(a, dict(norm, std=[1., 0.]))
        with self.assertRaises(ValueError):
            run.normalize(a[:, :3], norm)

    def test_future_blocks_cannot_affect_first(self):
        y = np.zeros((4, 4, 5, 192), np.float32)
        truth = np.zeros((4, 4, 6, 192), np.float32)
        data = dict(start=self.start, commands=self.action, frozen=y, truth=truth)
        run.validate(data, 4)
        for array, index in ((truth, (0, 1, 1, 3)), (y, (3, 3, 0, 0)),
                             (self.action, (1, 3, 1, 0)), (self.start, (2, 2, 0))):
            old = array[index]
            array[index] += 2.
            with self.assertRaises(ValueError):
                run.validate(data, 4)
            array[index] = old

    def test_three_position_context_and_command_alignment(self):
        class Model:
            @staticmethod
            def action_encoder(u):
                return u[:, :, 0, None].expand(-1, -1, 192)

            @staticmethod
            def predictor(z, a):
                if not 1 <= a.size(1) == z.size(1) <= 3:
                    raise AssertionError("Wrong window")
                return (z + a).cumsum(1)

            @staticmethod
            def pred_proj(x):
                return x

        with patch.object(run.fit, "DEVICE", "cpu"):
            out = audit.rebuild(Model(), self.start, self.action)
        seq = [self.start]
        for i in range(5):
            rows = [seq[k] + self.action[:, :, k, :1] for k in range(max(i-2, 0), i+1)]
            seq.append(sum(rows))
        np.testing.assert_allclose(out, np.stack(seq[1:], axis=2), rtol=1.e-5, atol=2.e-5)
        self.assertTrue(torch.isfinite(torch.as_tensor(out)).all())


if __name__ == "__main__":
    unittest.main()
