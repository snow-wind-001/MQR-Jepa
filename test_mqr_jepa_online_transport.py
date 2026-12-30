"""Online feedback must use completed transitions and preserve the frozen JEPA model."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.online_transport import (
    FeedbackConfig, OnlineTransport, OrthogonalLeastSquares, action_jacobian, compensate,
)
from mqr.jepa.route_a_p1_bidirectional import BidirectionalMQRJEPAWorldModel


class OnlineTests(unittest.TestCase):
    def test_streaming_givens_matches_regularized_batch_without_dead_updates(self):
        torch.manual_seed(171)
        x, y = torch.randn(2, 50, 4, 5, dtype=torch.float64)
        x[..., 2] = x[..., 1]  # rank deficient
        mask = torch.rand(50, 4) > .3
        mask[:, -1] = False
        ridge = .3
        state = OrthogonalLeastSquares(x[0], 5, ridge=ridge)
        self.assertEqual(float(state.predict(x[1]).abs().max()), 0.)
        for t in range(50):
            state.observe(x[t], y[t], mask[t])
        self.assertTrue(torch.equal(state.count, mask.sum(0)))
        pred = state.predict(x[-1])
        for j in range(4):
            a, b = x[mask[:, j], j], y[mask[:, j], j]
            gram = a.T @ a + ridge * torch.eye(5, dtype=torch.float64)
            coef = torch.linalg.solve(gram, a.T @ b)
            torch.testing.assert_close(pred[j], x[-1, j] @ coef, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(state.r[j].T @ state.r[j], gram, atol=1e-12, rtol=1e-12)

    def test_first_action_causality_and_frozen_parameters(self):
        torch.manual_seed(731)
        model = BidirectionalMQRJEPAWorldModel().eval()
        snapshot = {k: v.clone() for k, v in model.state_dict().items()}
        gain = torch.tensor([[1., -1.], [1., 1.], [2., .25]])
        ctrl = OnlineTransport(model, gain, FeedbackConfig())
        z, m, u = torch.randn(3, 16), torch.randn(3, 16), torch.rand(3, 2)
        cmd, info = ctrl.propose(z, m, u)
        torch.testing.assert_close(cmd, (gain*u).clamp(-1, 1), atol=0, rtol=0)
        self.assertFalse(info["enabled"].any())
        with self.assertRaisesRegex(RuntimeError, "previous"):
            ctrl.propose(z, m, u)
        mask = torch.tensor([True, True, False])
        obs = info["raw_prediction"] + .3
        for i in range(4):
            metrics = ctrl.observe(obs, mask)
            if i == 0:
                torch.testing.assert_close(metrics["raw_mse"], metrics["online_mse"])
            with self.assertRaisesRegex(RuntimeError, "Missing"):
                ctrl.observe(obs, mask)
            _, info = ctrl.propose(z, m, u)
        self.assertEqual(info["enabled"].tolist(), [True, False, False])
        self.assertEqual(ctrl.ls.count.tolist(), [4, 4, 0])
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, snapshot[k]))

    def test_constrained_local_inverse_and_one_sided_derivative(self):
        torch.manual_seed(161)
        slope = torch.randn(3, 8, 2)
        class Linear:
            def predict_next(self, z, m, action):
                return z + torch.einsum("bda,bka->bkd", slope, action)
        x, m = torch.randn(2, 3, 8)
        action = torch.tensor([[1., -1.], [0., 0.], [.99, -.95]])
        approx = action_jacobian(Linear(), x, m, action)
        torch.testing.assert_close(approx, slope, atol=1e-5, rtol=1e-5)
        error = torch.randn(3, 8)
        du = compensate(approx, error, FeedbackConfig())
        self.assertTrue((du.norm(dim=-1) <= .150001).all())
        corrected = error + (slope @ du[..., None]).squeeze(-1)
        self.assertTrue((corrected.norm(dim=-1) <= error.norm(dim=-1)).all())

    def test_orientation_converts_only_flipped_axes(self):
        model = BidirectionalMQRJEPAWorldModel().eval()
        ctrl = OnlineTransport(model, torch.tensor([[-1., .2]]), FeedbackConfig())
        torch.testing.assert_close(ctrl.history(torch.tensor([[.6, .2]])), torch.tensor([[-.6, .2]]))


if __name__ == "__main__":
    unittest.main()
