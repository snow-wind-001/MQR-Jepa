"""Numerical and causal contracts of the two-link delayed observer."""
import unittest

import numpy as np
import torch

from mqr.jepa import coast_observer as co


class CoastObserverTest(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(1701)
        self.path = co.Path(*[torch.from_numpy(random.normal(size=shape).astype(np.float32))
                              for shape in ((4, 192), (4, 5, 192), (4, 5, 10))])
        self.z = torch.zeros_like(self.path.start)
        self.bend = torch.tensor([[.6, -.3], [.3, .8], [.9, -.6], [.7, .7]], dtype=torch.float64)
        self.history = torch.from_numpy(random.normal(size=(4, 5, 2)))
        self.actions = torch.from_numpy(random.normal(size=(4, 25, 2)))

    def test_joint_rotation_is_orthogonal_and_coupled(self):
        d, b = co.ports(torch.linspace(-1., 1., 40, dtype=torch.float64))
        matrix = torch.cat([torch.cat([d, b], -1), torch.cat([-b, d], -1)], -2)
        torch.testing.assert_close(matrix @ matrix.mT, torch.eye(4, dtype=d.dtype).expand_as(matrix),
                                   atol=2.e-15, rtol=0.)
        torch.testing.assert_close(torch.linalg.det(matrix), torch.ones(len(d), dtype=d.dtype),
                                   atol=3.e-15, rtol=0.)
        self.assertGreater((matrix[0] @ matrix[-1]-matrix[-1] @ matrix[0]).abs().max().item(), .001)
        self.assertLess(torch.linalg.eigvalsh(d).max().item(), 1.)
        with self.assertRaises(ValueError):
            co.ports(torch.tensor([1.1], dtype=torch.float64))

    def test_visible_camera_support(self):
        image = np.zeros((3, 224, 224, 3), np.uint8)
        image[1, 110:122, 170:180, 0] = 200
        image[2, ..., 0] = 255
        c, valid = co.extent(image)
        np.testing.assert_array_equal(valid, [False, True, False])
        self.assertTrue((abs(c) <= 1.).all())
        result = co.Momentum(*(torch.ones((3,2)) for _ in range(4)))
        u = np.zeros((3,25,2), dtype=np.float32)
        p = co.revise(u, result, valid, "full")
        np.testing.assert_array_equal(p[~valid], u[~valid])
        self.assertFalse(np.array_equal(p[1], u[1]))
        with self.assertRaises(ValueError):
            co.extent(image.astype(float))

    def test_real_endpoint_replaces_pending_latent(self):
        x = co.smooth(self.path, self.z, self.bend, "ring")
        torch.testing.assert_close(x[:, [0, -1]], self.bend)
        self.path.prediction[:, -1] += 1000
        torch.testing.assert_close(x, co.smooth(self.path, self.z, self.bend, "ring"), rtol=0., atol=0.)
        self.assertFalse(torch.equal(x, co.smooth(self.path, self.z, self.bend, "swap")))
        self.assertFalse(torch.equal(x, co.smooth(self.path, self.z+2., self.bend, "ring")))
        torch.testing.assert_close(x[-1], self.bend[-1, 0].expand(6))
        for name in ("time", "command", "start", "end", "mean", "ema", "recent"):
            before = co.smooth(self.path, self.z, self.bend, name)
            self.path.prediction.add_(self.path.start[:, None])
            after = co.smooth(self.path, self.z+1., self.bend, name)
            torch.testing.assert_close(before, after, rtol=0., atol=0.)

    def test_short_history_and_two_column_readout(self):
        knots = co.smooth(self.path, self.z, self.bend, "ring")
        y = co.propagate(knots, self.history, self.actions, "ring")
        self.assertLess(y.energy_error.max().item(), 1.e-13)
        last = torch.zeros_like(self.actions)
        last[:, 20:] = self.actions[:, 20:]
        short = co.propagate(knots, self.history*0., last, "ring")
        old = co.propagate(knots, self.history, self.actions-last, "ring")
        torch.testing.assert_close(y.recent, short.full, atol=1.e-14, rtol=0.)
        torch.testing.assert_close(y.residual, old.full, atol=1.e-14, rtol=0.)
        self.assertGreater(y.residual.abs().max().item(), 1.e-4)
        recent = co.propagate(knots, self.history, self.actions, "recent")
        self.assertFalse(recent.residual.any())

    def test_time_varying_damping_has_nonorthogonal_reference(self):
        knots = co.smooth(self.path, self.z, self.bend, "ring")
        y = co.propagate(knots, self.history, self.actions, "ring")
        requests = torch.cat((self.history, self.actions), 1).clamp(-1., 1.).numpy()
        for i, q in enumerate(knots.numpy()):
            state = np.zeros(2)
            for t in range(60):
                c = np.interp((t-9.5)/10, np.arange(6), q)
                u = requests[i, t//2]
                cross = .000189+.000274*c
                m = np.array([[.000598+2*cross, cross], [cross, .000189]])
                state = np.linalg.solve(m+.0002*np.eye(2), m @ (state+u/2))
            np.testing.assert_allclose(y.full[i], state, atol=1.e-13, rtol=0.)

    def test_individual_slots_are_independent(self):
        for mode in co.METHODS:
            a = co.smooth(self.path, self.z, self.bend, mode)
            p = co.Path(self.path.start[:1], self.path.prediction[:1], self.path.command[:1])
            b = co.smooth(p, self.z[:1], self.bend[:1], mode)
            torch.testing.assert_close(a[:1], b, atol=1.e-14, rtol=0.)
            self.assertTrue(a.isfinite().all())
            self.assertEqual(a.shape, (4, 6))


if __name__ == "__main__":
    unittest.main()
