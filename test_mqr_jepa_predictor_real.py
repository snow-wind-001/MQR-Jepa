"""Offline UR5 prediction and delayed readout tests. No video, network or GPU required."""
import unittest

import numpy as np
import torch
from torch import nn

from mqr.jepa.conditional_readout import SequentialRidge, design
from mqr.jepa.predictor_fusion import PredictorFusion
from mqr.jepa.predictor_history import HistoryPolicy, Prefix, forecast, initialize, plan
from test_mqr_jepa_predictor_fusion import ToyModel


class TestHistory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73599)
        self.model = ToyModel().double().eval().requires_grad_(False)
        self.data = Prefix(torch.randn(7, 6, 12, dtype=torch.double), torch.randn(7, 5, 4, dtype=torch.double))
        self.goal = torch.randn(7, 12, dtype=torch.double)
        self.future = torch.randn(7, 5, 4, dtype=torch.double)

    def net(self, kind="ring"):
        x = PredictorFusion(kind, width=12, action_dim=4, dim=8, rank=3).double().eval()
        for p in x.parameters():
            nn.init.normal_(p, std=.21)
        return x

    def test_cold_actor_and_context(self):
        net = self.net()
        base = net.plan(self.model, self.data.current, self.goal, self.data.actions[:, -1])
        out = plan(self.model, net, self.data, self.goal, HistoryPolicy(0))
        torch.testing.assert_close(out.actions, base.actions, atol=1.e-14, rtol=1.e-14)
        neutral = forecast(self.model, net, self.data, self.future, HistoryPolicy(0, context=False))
        self.assertTrue(torch.equal(neutral, net.imagine(self.model, self.data.current, self.future)))

    def test_observed_history_outside_transformer_window(self):
        net = self.net()
        d = self.data
        prior = d.z.clone()
        prior[:, :3] = -prior[:, :3]
        changed = Prefix(prior, d.actions)
        for k in (0, 2, 5):
            a = forecast(self.model, net, d, self.future, HistoryPolicy(k))
            b = forecast(self.model, net, changed, self.future, HistoryPolicy(k))
            self.assertEqual(torch.equal(a, b), k < 5)

    def test_written_pairs_not_future(self):
        net = self.net()
        a = forecast(self.model, net, self.data, self.future, HistoryPolicy())
        x = self.future.clone()
        x[:, 3:] = -x[:, 3:]
        b = forecast(self.model, net, self.data, x, HistoryPolicy())
        self.assertTrue(torch.equal(a[:, :3], b[:, :3]))
        self.assertFalse(torch.equal(a[:, 3:], b[:, 3:]))

    def test_early_order_requires_interacting_writes(self):
        for mode in ("ring", "sum", "commuting"):
            net = self.net(mode)
            a = initialize(net, self.data, HistoryPolicy(), 2)
            b = initialize(net, self.data, HistoryPolicy(swap=True), 2)
            delta = (a.h-b.h).abs().max().item()
            self.assertEqual(delta > 1.e-9, mode == "ring")
            if mode != "sum":
                torch.testing.assert_close(a.h.norm(dim=-1), net.head.initial.norm().expand(7))

    def test_goal_plan_first_action_and_disabled_equivalence(self):
        net = self.net()
        warm = plan(self.model, net, self.data, self.goal, HistoryPolicy())
        off = plan(self.model, net, self.data, self.goal, HistoryPolicy(intervention="off"))
        direct = plan(self.model, self.net("frozen"), self.data, self.goal, HistoryPolicy())
        self.assertTrue(torch.equal(off.actions, direct.actions))
        self.assertTrue(torch.equal(warm.actions[:, 0], direct.actions[:, 0]))
        self.assertFalse(torch.equal(warm.actions[:, 1], direct.actions[:, 1]))

    def test_forbids_unmatched_prefix(self):
        with self.assertRaises(ValueError):
            Prefix(self.data.z, self.data.actions[:, :4])
        with self.assertRaises(ValueError):
            initialize(self.net(), self.data, HistoryPolicy(6), 1)
        with self.assertRaises(ValueError):
            HistoryPolicy(2, swap=True)


class TestRealReadout(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(8877)
        self.current = g.normal(size=(31, 7))
        self.commands = g.normal(size=(31, 25, 2))
        self.future = g.normal(size=(31, 3, 7))
        self.y = g.normal(size=(31, 3, 7))
        self.x = design(self.current, self.commands, self.future)

    def test_prediction_and_cumulative_history(self):
        u = self.commands.copy()
        u[:, 15:] = 0.
        x = design(self.current, u, None)
        self.assertTrue(np.array_equal(x[:, :2, -2:], self.x[:, :2, -2:]))
        self.assertFalse(np.array_equal(x[:, 2, -2:], self.x[:, 2, -2:]))
        self.assertTrue(np.allclose(self.x[:, :, 7:14]+self.current[:, None], self.future))

    def test_matches_each_batch_refit_before_update(self):
        online = SequentialRidge()
        for i, (a, b) in enumerate(zip((0, 9, 13, 27), (9, 13, 27, 31))):
            p = online.submit(i, self.x[a:b], self.current[a:b])
            if i:
                for k in range(3):
                    z, t = self.x[:a, k], self.y[:a, k]
                    xc, yc = z-z.mean(0), t-t.mean(0)
                    lhs = np.vstack((xc, np.diag(np.linalg.norm(xc, axis=0)*np.sqrt(.05))))
                    rhs = np.vstack((yc, np.zeros((xc.shape[1], yc.shape[1]))))
                    coef = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
                    ans = (self.x[a:b, k]-z.mean(0))@coef+t.mean(0)
                    np.testing.assert_allclose(p[:, k], ans, atol=1.e-12, rtol=1.e-12)
            else:
                self.assertTrue(np.array_equal(p[:, 0], self.current[a:b]))
            online.learn(i, self.y[a:b])
        before, prior = online.nbytes(), online.predict(self.x)
        online.freeze()
        self.assertLess(online.nbytes(), before)
        self.assertTrue(np.array_equal(online.predict(self.x), prior))
        with self.assertRaises(ValueError):
            online.submit(4, self.x, self.current)

    def test_submission_isolated_until_update(self):
        m = SequentialRidge()
        with self.assertRaises(ValueError):
            m.learn(0, self.y)
        x = self.x.copy()
        m.submit(0, x, self.current)
        x[:] = 0.
        with self.assertRaises(ValueError):
            m.submit(1, self.x, self.current)
        with self.assertRaises(ValueError):
            m.freeze()
        with self.assertRaises(ValueError):
            m.learn(1, self.y)
        m.learn(0, self.y)
        np.testing.assert_array_equal(m.center, self.x.mean(0))

    def test_constant_features_are_well_defined(self):
        m = SequentialRidge()
        x = np.zeros_like(self.x)
        m.submit(0, x, self.current)
        m.learn(0, self.y)
        self.assertTrue(np.array_equal(m.predict(x)[0], self.y.mean(0)))


if __name__ == "__main__":
    unittest.main()
