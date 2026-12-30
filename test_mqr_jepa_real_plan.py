"""Causal UR5 command readout controls with offline deterministic tensors."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mqr.jepa import real_plan as p


class TestRealPlan(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(9857)
        self.ids = torch.tensor([(i, j*25) for i in range(10) for j in range(5)])
        self.change = self.randn(50, 12)
        self.commands = self.randn(50, 25, 2)
        self.extras = {m: self.randn(40, 20) for m in (p.PRIMARY, p.ORIGINAL, *p.OVERRIDES)}
        self.extras["same"] = self.extras[p.PRIMARY].clone()

    def randn(self, *shape):
        return torch.randn(*shape, dtype=torch.float64, generator=self.rng)

    def test_description_is_invariant_to_visual_coordinates(self):
        a, b = self.randn(2, 6), self.randn(2, 6)
        z, u = self.randn(2, 5, 6), self.randn(2, 5, 10)
        r = torch.linalg.qr(self.randn(6, 6))[0]
        x = p.describe(a, b, z, u)
        y = p.describe(3*a@r-4., 3*b@r-4., 3*z@r-4., u)
        torch.testing.assert_close(x, y)
        self.assertTrue((x[:, :, 2:].abs() <= 1.).all())

    def test_zero_distance_and_prefix(self):
        a = self.randn(2, 6)
        u = self.randn(2, 5, 10)
        z = a[:, None].repeat(1, 5, 1)
        x = p.describe(a, a, z, u)
        self.assertFalse(x[:, :, 2:].count_nonzero().item())
        z[:, 4] += 10.
        torch.testing.assert_close(x[:, :4], p.describe(a, a, z, u)[:, :4], rtol=0., atol=0.)
        with self.assertRaises(ValueError):
            p.describe(a, a, z[:, :4], u)

    def test_exact_projection_and_duplicate_inputs(self):
        x = self.randn(45, 13)
        w = self.randn(45).abs()+.1
        extra = {"a": self.randn(45, 4), "b": x[:, :2]}
        heads = p.residuals(x, w, self.randn(45, 50), extra)
        adj = heads["a"]
        r = extra["a"]-x@adj.remove
        self.assertLess((x.T@(w[:, None]*r)).abs().max().item(), 1.e-10)
        self.assertEqual(heads["b"].predict.count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            p.residuals(x, -w, self.randn(45, 50), extra)

    def test_preserve_total_and_no_refit(self):
        head = p.train(self.ids, self.change, self.commands, self.extras)
        past = self.randn(40, 5, 2)
        x = self.change[:40]
        commands = head.infer(x, past, self.extras)
        for v in commands.values():
            torch.testing.assert_close(v.sum(1), x@head.endpoint, atol=1.e-11, rtol=1.e-11)
        torch.testing.assert_close(commands["same"], commands[p.PRIMARY])
        old = head.infer(x, past, dict(self.extras, multi_ring=self.extras["swap"]))
        torch.testing.assert_close(commands["test_swap"], old[p.PRIMARY])
        self.assertFalse(torch.equal(commands["test_swap"], commands["swap"]))

    def test_keep_history_within_episode(self):
        bad = self.ids.clone()
        bad[3, 1] += 25
        with self.assertRaises(ValueError):
            p.train(bad, self.change, self.commands, self.extras)
        with self.assertRaises(ValueError):
            p.train(self.ids, self.change, self.commands, dict(self.extras, bad=self.randn(41, 4)))

    def test_causality_across_inputs(self):
        head = p.train(self.ids, self.change, self.commands, self.extras)
        past = self.randn(40, 5, 2)
        a = head.infer(self.change[:40], past, self.extras)
        for v in self.extras.values():
            v[3:] *= 1000.
        b = head.infer(self.change[:40], past, self.extras)
        for name in a:
            torch.testing.assert_close(a[name][:3], b[name][:3], atol=0., rtol=0.)

    def test_admission_waits_for_both_controls(self):
        win = {p.PRIMARY: .8, p.BASE: 1., p.ORIGINAL: 1.}
        lose = dict(win, frozen=.7)
        self.assertFalse(p.admit([win]*9))
        self.assertFalse(p.admit([win]*8+[lose]*2))
        self.assertTrue(p.admit([win]*9+[lose]))
        self.assertFalse(p.admit([dict(win, multi_ring=.999)]*10))
        self.assertFalse(p.admit([dict(win, fifo=.1)]*10))

    def test_stream_cannot_use_unrevealed_commands(self):
        from analysis import mqr_jepa_real_plan_fit as independent
        from experiments import mqr_jepa_real_plan_fit as driver

        rng = np.random.default_rng(45731)
        n = 80*3
        ids = np.array([(e, 25*t) for e in range(80) for t in range(3)])
        src = dict(starts=ids, z=rng.normal(size=(n, 6, 192)), raw=rng.normal(size=(n, 25, 2)))
        i = np.flatnonzero(ids[:, 1])
        items = dict(ids=ids[i], observed=src["z"][i-1], goal=src["z"][i, 5],
                     past=src["raw"][i-1].reshape(len(i), 5, 10))
        modes = (*p.OVERRIDES, p.ORIGINAL, p.PRIMARY)
        z, a = rng.normal(size=(len(i), 5, 192)), rng.normal(size=(len(i), 5, 10))
        paths = {k+"_z": z for k in modes}
        paths.update({k+"_actions": a for k in modes})
        with patch.object(driver, "DEVICE", "cpu"), patch.object(driver.build, "ARMS", modes):
            _, original, log, _ = driver.stream(src, items, paths)
            # The last target within episode 40 cannot be a history input to any
            # other target in that episode. The next batch may learn from it.
            new = src["raw"].copy()
            new[40*3+2] *= -25.
            _, other, changed, _ = driver.stream(dict(src, raw=new), items, paths)
            self.assertEqual(log[10]["submitted"], changed[10]["submitted"])
            self.assertNotEqual(log[10]["errors"], changed[10]["errors"])
            for k in original:
                self.assertTrue(torch.equal(original[k][:88], other[k][:88]))
            self.assertFalse(torch.equal(original[p.BASE][88:], other[p.BASE][88:]))
            # Check independent solves on the first 40 full episodes.
            data = independent.extras(items, paths, src["raw"][i-1])
            delta = src["z"][:, 5]-src["z"][:, 0]
            head = independent.train(delta[:120], src["raw"][:120], i[:80],
                                     {k: v[:80] for k,v in data.items()})
            q = i[80:88]
            out = independent.infer(head, delta[q], src["raw"][q-1, -5:],
                                    {k: v[80:88] for k,v in data.items()}, log[10]["on"])
            self.assertLess(independent.compare(out, {k: t[80:88].numpy() for k,t in original.items()}),
                            1.e-9)


if __name__ == "__main__":
    unittest.main()
