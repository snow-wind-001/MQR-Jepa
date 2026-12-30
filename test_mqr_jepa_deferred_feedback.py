"""Control checks on a known latent plant, without datasets or CUDA."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.deferred_feedback import DeferredConfig, DeferredController, block_jacobians, bound_action
from mqr.jepa.horizon_residual import matched_horizons


class Plant:
    training = False

    @staticmethod
    def predict_next(z, m, action):
        return z + action + m * .1


class FeedbackTests(unittest.TestCase):
    def test_jacobian_and_motor_constraints(self):
        g = torch.Generator().manual_seed(760)
        a = torch.rand(120, 2, generator=g, dtype=torch.float64) * 2 - 1
        a[0] = 0
        a[1] = 1
        b = torch.randn(120, 2, generator=g, dtype=torch.float64)
        for mode in ("cap", "rotate"):
            applied = bound_action(a, b, mode)
            self.assertEqual(applied[0].abs().sum(), 0.)
            self.assertTrue((applied.norm(dim=-1) <= a.norm(dim=-1) + 1e-8).all())
            self.assertTrue(((applied - a).norm(dim=-1) <= .35 * a.norm(dim=-1) + 1e-8).all())
        jac = block_jacobians(Plant(), a, b, a, (1, 3, 5))
        for h, x in jac.items():
            torch.testing.assert_close(x, (h * torch.eye(2, dtype=a.dtype)).expand_as(x))

    def test_same_forecasts_in_stream_and_replay(self):
        g = torch.Generator().manual_seed(721)
        z = torch.randn(3, 24, 2, generator=g, dtype=torch.float64)
        m = torch.randn(3, 23, 2, generator=g, dtype=torch.float64)
        proposals = torch.randn(3, 23, 2, generator=g, dtype=torch.float64).clamp(-1, 1)
        live = torch.arange(23)[None, :] < torch.tensor([23, 10, 7])[:, None]
        gain = torch.tensor([[.8, -1.], [1., 1.], [2.2, .7]], dtype=z.dtype)
        ctrl = DeferredController(Plant(), gain, DeferredConfig())
        actions = []
        for t in range(23):
            u, info = ctrl.propose(z[:, t], m[:, t], proposals[:, t])
            actions.append((u/gain).clamp(-1, 1))
            torch.testing.assert_close(u[1], proposals[1, t], rtol=0., atol=0.)
            for j, h in enumerate(ctrl.cfg.horizons):
                if t < 2*h:
                    self.assertEqual(info["weights"][:, j].count_nonzero(), 0)
            ctrl.observe(z[:, t+1], live[:, t])
            self.assertLessEqual(len(ctrl.windows), 4)
        replay = matched_horizons(Plant(), z, m, torch.stack(actions, 1), live)
        for h, scores in ctrl.scores.items():
            torch.testing.assert_close(scores, replay[str(h)][:, [0, 2, 5, 6]])
            torch.testing.assert_close(ctrl.fit[h].fit.count, (live.sum(1)-h+1).clamp_min(0))

    def test_invalid_order_and_slot_reentry(self):
        x = torch.ones(2, 2)
        ctrl = DeferredController(Plant(), x, DeferredConfig())
        alive = torch.ones(2, dtype=torch.bool)
        with self.assertRaises(RuntimeError):
            ctrl.observe(x, alive)
        ctrl.propose(x, x, x)
        with self.assertRaises(RuntimeError):
            ctrl.propose(x, x, x)
        ctrl.observe(x, torch.tensor([True, False]))
        ctrl.propose(x, x, x)
        with self.assertRaises(ValueError):
            ctrl.observe(x, alive)

    def test_predictable_bias_reaches_actual_actions(self):
        x = torch.zeros(1, 2)
        ctrl = DeferredController(Plant(), torch.tensor([[.5, 1.]]), DeferredConfig())
        for t in range(30):
            u, diag = ctrl.propose(x, torch.zeros_like(x), torch.ones_like(x)*.5)
            if t < 2:
                torch.testing.assert_close(u, diag["base"])
            x = x + u/ctrl.gain + torch.tensor([[.1, 0.]])
            ctrl.observe(x, torch.tensor([True]))
        self.assertLess(float(u[0, 0]), .24)
        self.assertTrue((diag["weights"] > 0).all())


if __name__ == "__main__":
    unittest.main()
