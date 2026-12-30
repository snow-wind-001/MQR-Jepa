"""Analytic path restrictions for the end-point contact experiment."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_contact_sensitivity as inspect
from mqr.jepa import contact_path as cp
from mqr.jepa import state_rotation as sr


class PathRestriction(unittest.TestCase):
    def test_full_geometry_and_final_window(self):
        eye = torch.eye(8, dtype=torch.float64)
        shifts = cp.project(eye)
        image = torch.zeros((8, 2, 9), dtype=eye.dtype)
        image[:, 1, 4] = 1.
        for b in (0., .25):
            path = cp.od.trajectory(image, eye[:, :2]*0., shifts, cp.od.Motion(1., b))
            g = cp.od.geometry(path)
            np.testing.assert_array_equal(path[:, 21:].numpy(), 0.)
            self.assertEqual(torch.linalg.matrix_rank(g.flatten(1)).item(), 6)
            self.assertEqual(torch.linalg.matrix_rank(g[:, -1]).item(), 2 if b else 0)
            early, _ = inspect.split(g[:, -1].T.numpy())
            np.testing.assert_allclose(early, 0., atol=1.e-15)

    def test_hidden_reset_does_not_erase_recurrent_pose(self):
        torch.manual_seed(3721)
        n = 3
        image = torch.zeros((n, 2, 9), dtype=torch.float64)
        image[:, 1, 4] = 1.
        image[:, :, 7:] = 1.
        action = torch.randn(n, 25, 2, dtype=image.dtype)
        z = torch.randn(n, 5, 192, dtype=image.dtype)
        for kind in ("ring", "gru"):
            for scope in ("global", "local"):
                model = sr.StateRotation(scope + "_" + kind).double().eval()
                torch.nn.init.normal_(model.output.weight, std=.03)
                linear = cp.linearize(model, image, image, action[:, 0], action, z[:, 0], z,
                                      cp.od.Motion(1., .25), .1, "reset")
                a = inspect.fraction(linear.derivative.numpy())
                if scope == "global":
                    self.assertLess(max(a), 1.e-20)
                else:
                    self.assertGreater(min(a), .001)

    def test_orthogonal_subspaces_and_zero_derivative(self):
        x = np.random.default_rng(1234).normal(size=(16, 3, 8))
        a, b = inspect.split(x)
        np.testing.assert_allclose((a * b).sum(-1), 0., atol=1.e-14)
        np.testing.assert_allclose(inspect.fraction(a), 1.)
        np.testing.assert_allclose(inspect.fraction(b), 0., atol=1.e-20)
        result = inspect.diagnostics(np.zeros((1, 4, 8)), np.zeros((1, 25, 2)), np.ones(1, bool))
        self.assertEqual(result["participation"], [0.] * 5)
        self.assertIsNone(result["early_shift_energy"])
        with self.assertRaises(ValueError):
            inspect.split(np.ones((3, 7)))


if __name__ == "__main__":
    unittest.main()
