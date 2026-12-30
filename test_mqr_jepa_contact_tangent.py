"""Analytic tangent propagation must agree with autograd and with finite differences."""
import unittest

import numpy as np
import torch

from mqr.jepa import contact_path as cp
from mqr.jepa import contact_schedule as policy
from mqr.jepa.contact_tangent import TangentPath, rotate, silu


class TangentPathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4677)
        self.net = cp.od.ObjectDynamics("ring").double().requires_grad_(False).eval()
        self.net.output.weight.normal_(std=.15)
        self.motion = cp.od.Motion(12., 1.5)
        p = torch.randn(9, 2, 9, dtype=torch.double)
        p[..., 7:] = 1.
        theta = torch.linspace(-3., 3., 9, dtype=torch.double)
        p[:, 1, 4:6] = torch.stack((theta.cos(), theta.sin()), 1)
        goal = p.flip(0).clone()
        goal[:, :, :2] += 5.
        self.plan = policy.Plan(p, goal, torch.randn(9, 5, 2), .1*torch.randn(9, 25, 2),
                                torch.randn(9, 192), torch.randn(9, 5, 192), .19)

    def test_both_rotations_match_central_differences(self):
        rng = np.random.default_rng(1581)
        q = rng.normal(size=(5, 10))
        dq = rng.normal(size=(5, 10, 3))
        a = rng.normal(size=(5, 5))
        da = rng.normal(size=(5, 5, 3))
        for j in range(2):
            state, jac = rotate(q, dq, a, da, j)
            np.testing.assert_allclose(np.linalg.norm(q, axis=1), np.linalg.norm(state, axis=1), atol=1.e-14)
            for i in range(3):
                def value(h):
                    return rotate(q+h*dq[..., i], dq, a+h*da[..., i], da, j)[0]
                np.testing.assert_allclose(jac[..., i], (value(1.e-6)-value(-1.e-6))/(2.e-6), atol=1.e-9)

    def test_hidden_derivative(self):
        x = torch.linspace(-60., 60., 300, dtype=torch.double).requires_grad_()
        y = torch.nn.functional.silu(x)
        y.sum().backward()
        a, b = silu(x.detach().numpy())
        np.testing.assert_allclose(a, y.detach().numpy(), atol=1.e-13)
        np.testing.assert_allclose(b, x.grad.numpy(), atol=1.e-13)

    def test_terminal_pose_and_all_eight_derivatives(self):
        p = self.plan
        t = TangentPath(self.net, self.motion)
        expected = cp.linearize(self.net, p.image, p.goal, p.previous[:, -1], p.nominal, p.initial,
                                cp.od.increments(p.initial, p.path), self.motion, p.limit)
        for a, b in zip(t.linearize(p), expected):
            torch.testing.assert_close(a, b, rtol=1.e-11, atol=1.e-12)
        u = policy.decide(p, self.motion, {"ring": self.net}, ("ring",))[0]["ring"]
        self.assertTrue(torch.equal(u, t.decide(p)))
        self.assertGreater(t.nbytes(), 21188*8)

    def test_no_object_no_change(self):
        p = self.plan
        p.goal[0, 1, 8] = 0.
        p.image[2, 0, 7] = 0.
        t = TangentPath(self.net, self.motion)
        out = t.linearize(p)
        self.assertFalse(out.valid[[0, 2]].any())
        self.assertFalse(out.derivative[[0, 2]].any())
        torch.testing.assert_close(t.decide(p)[[0, 2]], p.nominal[[0, 2]])

    def test_weights_are_an_immutable_snapshot(self):
        t = TangentPath(self.net, self.motion)
        before = t.decide(self.plan)
        self.net.output.weight.zero_()
        self.assertTrue(torch.equal(before, t.decide(self.plan)))
        with self.assertRaises(ValueError):
            TangentPath(self.net.train(), self.motion)
        with self.assertRaises(ValueError):
            TangentPath(cp.od.ObjectDynamics("gru").requires_grad_(False).eval(), self.motion)
        with self.assertRaises(ValueError):
            TangentPath(self.net.eval().float(), self.motion)


if __name__ == "__main__":
    unittest.main()
