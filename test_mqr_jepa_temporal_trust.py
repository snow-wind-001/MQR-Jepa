"""Gradient metric, online readout and chronology for the five-block control rule."""
import unittest

import torch

from mqr.jepa import adjoint_control, temporal_trust as trust


class TestTimeMetric(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(923)
        self.q = torch.randn(11, 5, 7, dtype=torch.double)

    def test_prefix_and_exchange(self):
        for mode in trust.MODES:
            h = trust.trace(self.q, mode)
            changed = self.q.clone()
            changed[:, 3:] *= -2.
            self.assertTrue(torch.equal(h[:, :3], trust.trace(changed, mode)[:, :3]))
            if mode != "none":
                torch.testing.assert_close(h.norm(dim=2), torch.ones_like(h[:, :, 0]), atol=2.e-15, rtol=0.)
        x = trust.trace(self.q)
        y = trust.trace(self.q, "swap")
        other = trust.trace(self.q[:, [0, 2, 1, 3, 4]])
        self.assertTrue(torch.equal(x[:, :2], y[:, :2]))
        self.assertTrue(torch.equal(y[:, 2:], other[:, 2:]))
        self.assertGreater(float((x[:, -1]-y[:, -1]).abs().max()), .01)
        self.assertGreater(float((x@x.transpose(1, 2) - y@y.transpose(1, 2)).abs().max()), .01)

    def test_descent_certificate(self):
        for a in (2, 5):
            g = torch.randn(11, 5, a*5, dtype=torch.double)
            f = torch.rand(len(g), dtype=torch.double)*10
            reduction = f*.5
            b = g.reshape(11, 5, 5, a).mean(2)
            for mode in trust.MODES:
                h = trust.trace(self.q, mode)
                y = trust.precondition(g, f, h)
                v = 5.*(b.square().sum((1, 2))+(h.transpose(1, 2)@b).square().sum((1, 2)))
                torch.testing.assert_close(v, y.work, atol=1.e-12, rtol=1.e-12)
                improvement = -(g*y.step).sum((1, 2))
                self.assertTrue((improvement > 0.).all())
                self.assertTrue((improvement <= reduction+1.e-10).all())
                torch.testing.assert_close(improvement[~y.capped], reduction[~y.capped])
                self.assertLessEqual(float(y.step.reshape(11, 25, a).norm(dim=-1).max()), .20+1.e-14)

    def test_exact_base_and_zero(self):
        for dt in (torch.float, torch.double):
            g = torch.randn(11, 5, 10, dtype=dt)
            g[0] = 0.
            f = torch.rand(11, dtype=dt)*10
            f[1] = 0.
            expected = adjoint_control.correction(g, f, "blocks")
            baseline = trust.precondition(g, f, trust.trace(self.q, "none"))
            self.assertTrue(torch.equal(expected, baseline.step))
            for mode in trust.MODES:
                step = trust.precondition(g, f, trust.trace(self.q, mode)).step
                self.assertFalse(step[:2].any())

    def graph(self, n):
        leaves = [torch.randn(n, 10, dtype=torch.double, requires_grad=True) for _ in range(5)]
        z = torch.randn(n, 8, dtype=torch.double)
        u = torch.stack(leaves, 1)
        y = z[:, None]+u[:, :, :8].cumsum(1)
        return trust.Path(z, y, u), leaves

    def test_single_episode_ridge_and_slot_isolation(self):
        previous,_ = self.graph(12)
        path,leaf = self.graph(3)
        slots = [1, 6, 9]
        for mode in ("ring", "swap", "sum", "full", "instant"):
            episode = trust.Episode.store(previous, mode)
            self.assertFalse(episode.end.requires_grad or episode.key.requires_grad)
            target = path.start
            data = trust.derivative(path, target, leaf, episode, slots, "learn", retain_graph=True)
            query = trust.trace(trust.events(path), mode)[:, -1, :-1]
            for i,j in enumerate(slots):
                k = episode.key[j]
                a = torch.eye(len(k), dtype=k.dtype)+torch.outer(k, k)
                coeff = torch.linalg.solve(a, k) @ query[i]
                torch.testing.assert_close(data[2][i], coeff, rtol=1.e-12, atol=1.e-12)
            untouched = episode.read(path, slots, target, "learn")
            episode.end[[0, 6]] += 1.e6
            changed = episode.read(path, slots, target, "learn")
            self.assertTrue(torch.equal(untouched[0][[0, 2]], changed[0][[0, 2]]))
            self.assertTrue((changed[0].norm(dim=1) <= .5*target.norm(dim=1)+1.e-12).all())
            neg = episode.read(path, slots, target, "negative")
            torch.testing.assert_close(neg[0], -changed[0])
            with self.assertRaises(ValueError):
                episode.read(path, [1, 1, 2], target, "learn")

    def test_no_learning_before_observation(self):
        p, u = self.graph(4)
        with self.assertRaises(ValueError):
            trust.derivative(p, p.start, u, feedback="learn")
        with self.assertRaises(ValueError):
            trust.derivative(p, p.start, u[::-1])
        with self.assertRaises(ValueError):
            trust.Episode.store(p, "constant")
        with torch.no_grad():
            data = trust.derivative(p, p.start, u)
            out = trust.apply(p, data)
        expected = (p.prediction[:, -1:]-p.start[:, None]).expand(-1, 5, -1)
        torch.testing.assert_close(out.gradient, torch.nn.functional.pad(expected, (0, 2)))
        self.assertFalse(out.beta.any() or out.actions.requires_grad)
        self.assertTrue(all(x.grad is None for x in u))


if __name__ == "__main__":
    unittest.main()
