"""Offline invariants of the real PushT LeWM interface."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_real_lewm as audit

run = audit.run


class MockModel(nn.Module):
    def action_encoder(self, action):
        return action[..., :1].expand(-1, -1, 192)

    def predict(self, visual, action):
        return visual + action.cumsum(1)


class RealLeWMTests(unittest.TestCase):
    def test_pilot_mask_shared_and_no_physical_columns(self):
        source = dict(starts=np.array([[1, 0], [7, 0], [8, 0]]), frames=np.ones((3, 11)),
                      actions=np.ones((3, 10, 10)), statistics=np.zeros((2, 2)), score_state=None)
        with patch.object(run.real, "inputs", return_value=source):
            rows = run.windows(1)
        self.assertEqual(set(rows), set(run.COMMON))
        self.assertEqual([len(rows[k]) for k in run.COMMON[:-1]], [2, 2, 2])

    def test_shared_endpoints_and_temporal_offsets(self):
        clips = audit.layout(np.array([51, 76, 50, 100]), False)
        np.testing.assert_array_equal(clips["starts"], [[0, 0], [1, 0], [1, 25], [3, 0], [3, 25]])
        np.testing.assert_array_equal(clips["frames"][1, 5:], clips["frames"][2, :6])
        self.assertEqual(clips["frames"][-1, -1], 252)

    def test_only_issued_actions_and_observed_images(self):
        torch.manual_seed(63)
        z = torch.randn(3, 6, 192)
        u = torch.randn(3, 10, 10)
        net = MockModel()
        prior = run.priors(net, z, u[:, :5])
        pred = run.imagine(net, z, u[:, :5], u[:, 5:])
        self.assertEqual(pred.shape, (3, 5, 192))
        self.assertTrue(torch.equal(prior[:, 0], z[:, 0] + u[:, 0, :1]))
        x = z.clone()
        x[:, 4:] += 5.
        self.assertTrue(torch.equal(prior[:, :4], run.priors(net, x, u[:, :5])[:, :4]))
        x = u.clone()
        x[:, 8] += 8.
        altered = run.imagine(net, z, x[:, :5], x[:, 5:])
        self.assertTrue(torch.equal(pred[:, :3], altered[:, :3]))
        self.assertFalse(torch.equal(pred[:, 3], altered[:, 3]))
        z[0] *= 10.
        self.assertTrue(torch.equal(pred[1:], run.imagine(net, z, u[:, :5], u[:, 5:])[1:]))

    def test_reject_oversharing(self):
        z = torch.zeros(1, 11, 192)
        u = torch.zeros(1, 5, 10)
        with self.assertRaises(ValueError):
            run.priors(MockModel(), z, u)
        with self.assertRaises(ValueError):
            run.imagine(MockModel(), z, u, u)


if __name__ == "__main__":
    unittest.main()
