"""Numerical and causal checks for paired PushT rescue estimates."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from mqr.jepa import rescue_options as menu, rescue_selector as model
from mqr.jepa.signed_live import physical_commands


def replan(b: int = 12) -> model.Replan:
    g = torch.Generator().manual_seed(901)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=g)

    return model.Replan(sample(b, 6, 9), sample(b, 6, 9), sample(b, 5, 2), sample(b, 5, 2),
                        sample(b, 9), sample(9, 2), .2)


class RescueTest(unittest.TestCase):
    def setUp(self):
        r = replan()
        self.args = (r.second[:, 0].numpy(), r.target.numpy(), r.second[:, -1].numpy(),
                     np.random.default_rng(31).standard_normal((12, 5, 10)).astype("f4"),
                     np.array([[-.039, .001], [.19, .22]]), r.weight.numpy())

    def test_limits_and_anchors(self):
        data = menu.proposals(*self.args)
        base = physical_commands(*self.args[3:5])
        lim = np.sqrt(np.mean(self.args[4][1]**2))
        self.assertTrue(data["capped"].any())
        np.testing.assert_array_equal(base, data["physical"][0])
        for k, tail in enumerate(menu.TAILS[1:], 1):
            z = data["physical"][k]
            np.testing.assert_array_equal(z[:, :-tail], base[:, :-tail])
            self.assertLess(np.linalg.norm(z.astype(float)-base, axis=2).max(), lim+1.e-6)
        np.testing.assert_array_equal(data["requested"][-1], -data["requested"][2])
        np.testing.assert_array_equal(data["requested"][4], 2*data["requested"][2])

    def test_zero_does_not_round_trip(self):
        args = list(self.args)
        args[2] = args[1]
        x = menu.proposals(*args)
        for j in (1, 2, 3, 4, 5, 8):
            np.testing.assert_array_equal(x["physical"][0], x["physical"][j])

    def test_no_invalid_input(self):
        args = list(self.args)
        args[1] = np.full_like(args[1], np.inf)
        with self.assertRaises(ValueError):
            menu.proposals(*args)
        with self.assertRaises(ValueError):
            model.memory(torch.ones(1, 10, 8), "ring")

    def test_givens_and_exchange(self):
        a = torch.randn(3, 11, 8, generator=torch.Generator().manual_seed(28), dtype=torch.float64)
        b = a[:, [0, 2, 1, 3, 4, 5, 6, 8, 7, 9, 10]]
        h = model.memory(a, "ring")
        self.assertFalse(torch.allclose(h, model.memory(a, "swap")))
        torch.testing.assert_close(h, model.memory(b, "swap"), rtol=0., atol=0.)
        for mode in ("sum", "commuting"):
            torch.testing.assert_close(model.memory(a, mode), model.memory(b, mode), rtol=0., atol=1.e-14)
        for mode in ("ring", "swap", "second", "commuting"):
            v = model.memory(a, mode)
            torch.testing.assert_close(v.norm(dim=1), v.new_ones(3), atol=1.e-14, rtol=0.)

    def test_first_plan_isolation(self):
        r = replan()
        a = model.features(r)
        updated = replace(r, first=r.first+3., issued=r.issued-1.)
        b = model.features(updated)
        for name in ("second", "endpoint"):
            torch.testing.assert_close(a[name], b[name], rtol=0., atol=0.)
        self.assertFalse(torch.allclose(a["ring"], b["ring"]))

    def test_no_batch_or_visual_leakage(self):
        r = replan()
        p = r.second.clone()
        p[0, 2:] *= -1.
        a, b = model.features(r), model.features(replace(r, second=p))
        for name in a:
            torch.testing.assert_close(a[name][1:], b[name][1:], rtol=0., atol=0.)
        torch.testing.assert_close(a["commands"], b["commands"], rtol=0., atol=0.)
        self.assertFalse(torch.allclose(a["ring"][0], b["ring"][0]))

    def test_tie_and_invalid_rewards(self):
        x = torch.tensor([[0., 0., 0., 0., -.1], [.1, .1, .1, .0999, -1.]])
        self.assertEqual(model.choose(x).tolist(), [0, 1])
        with self.assertRaises(ValueError):
            model.labels(x)
        with self.assertRaises(ValueError):
            model.PairedRidge(x.double()).observe(x.double(), torch.tensor([[1., -1., 0., 0., 0.]]*2).double())

    def test_sequential_equals_direct_fit(self):
        x = model.features(replan(64))["ring"]
        x[:, :1] = 1.
        g = torch.Generator().manual_seed(73)
        y = model.labels(torch.rand(64, 6, generator=g) < .5)
        fit = model.PairedRidge(x)
        empty = fit.head()
        for batch, labels in zip(x.split(9), y.split(9), strict=True):
            fit.observe(batch, labels)
        self.assertEqual(model.choose(empty.predict(x)).sum().item(), 0)
        centered = x[:, 1:]-x[:, 1:].mean(0)
        z = centered/centered.square().mean(0).sqrt()
        expected = y.mean(0)+z@torch.linalg.solve(z.T@z+64*torch.eye(15).double(), z.T@(y-y.mean(0)))
        torch.testing.assert_close(fit.head().predict(x), expected, atol=1.e-11, rtol=0.)

    def test_constant_predicts_support_mean(self):
        x = model.features(replan())["constant"]
        y = model.labels(torch.rand(12, 6, generator=torch.Generator().manual_seed(7)) > .3)
        fit = model.PairedRidge(x)
        fit.observe(x, y)
        torch.testing.assert_close(fit.head().predict(x), y.mean(0).expand_as(y), atol=0., rtol=0.)


if __name__ == "__main__":
    unittest.main()
