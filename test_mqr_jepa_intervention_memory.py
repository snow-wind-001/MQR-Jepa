"""Mathematical and causal checks of the paired JEPA rollout correction."""
import unittest

import torch

from mqr.jepa import intervention_memory as m


class Values(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(98831)
        self.z = torch.randn(8, 12, dtype=torch.double)
        self.p = torch.randn(8, 5, 12, dtype=torch.double)
        self.y = torch.randn_like(self.p)
        self.u = torch.randn(8, 5, 4, dtype=torch.double)
        self.scale = m.units(self.z, self.p, self.y)

    def make(self, kind="ring", init=False):
        torch.manual_seed(628)
        net = m.InterventionMemory(kind, self.scale, dim=12, acts=4, width=16).double()
        if not init:
            torch.nn.init.normal_(net.output.weight, std=.05)
        return net

    def test_initially_neutral_all_methods(self):
        for kind in m.KINDS:
            net = self.make(kind, True)
            out = net(self.z, self.p, self.u)
            self.assertTrue(torch.equal(out.prediction, self.p), kind)
            self.assertTrue(torch.equal(self.make(kind)(self.z, self.p, self.u, "off").prediction, self.p))
        self.assertEqual(len({sum(p.numel() for p in self.make(k).parameters()) for k in m.KINDS}), 1)

    def test_causality_and_no_peer_access(self):
        for k in m.KINDS:
            net = self.make(k)
            a = net(self.z, self.p, self.u)
            z, p, u = self.z.clone(), self.p.clone(), self.u.clone()
            z[1:] *= -2
            p[1:] += 5
            u[1:] = 1.
            p[0, 3:] -= 3
            u[0, 3:] = 13.
            b = net(z, p, u)
            self.assertTrue(torch.equal(a.prediction[0, :3], b.prediction[0, :3]))
            self.assertFalse(torch.equal(a.prediction[0, 3:], b.prediction[0, 3:]))
            if k == "instant":
                with self.assertRaises(ValueError):
                    net(self.z, self.p, self.u, "swap")
                continue
            swapped = net(self.z, self.p, self.u, "swap")
            self.assertTrue(torch.equal(a.prediction[:, :2], swapped.prediction[:, :2]))

    def test_norm_noncommutativity_and_isometric_state_derivative(self):
        for k in ("ring", "plane", "closed", "instant"):
            net = self.make(k)
            original = net(self.z, self.p, self.u)
            wanted = net.origin.norm().expand(8, 5)
            torch.testing.assert_close(original.memory.norm(dim=-1), wanted, rtol=1.e-13, atol=1.e-13)
            if k == "instant":
                continue
            fn = lambda h: net.write(h[None], original.code[:1, 0], 1)[0]
            jac = torch.autograd.functional.jacobian(fn, net.origin.double())
            error = (jac.T@jac - torch.eye(len(jac), dtype=jac.dtype)).abs().max()
            if k == "closed":
                self.assertGreater(float(error), 1.e-5)
            else:
                self.assertLess(float(error), 2.e-14)
            swapped = net(self.z, self.p, self.u, "swap")
            delta = (original.memory[:, -1] - swapped.memory[:, -1]).abs().max().item()
            self.assertTrue(delta < 1.e-14 if k == "plane" else delta > 1.e-4)

    def test_same_value_different_gradient_paths(self):
        for kind in ("ring", "gru", "instant", "weighted"):
            net = self.make(kind)
            u = self.u.clone().requires_grad_()
            pred = []
            for mode in ("keep", "cut", "reset"):
                value = net(self.z, self.p, u, mode).prediction
                pred.append(value)
                g, = torch.autograd.grad(value[:, -1].square().sum(), u)
                self.assertEqual(bool(g[:, 0].count_nonzero()), mode == "keep" and kind != "instant")
                self.assertTrue(bool(g[:, -1].count_nonzero()))
            self.assertTrue(torch.equal(pred[0], pred[1]))
            self.assertEqual(torch.equal(pred[0], pred[2]), kind == "instant")

    def test_additive_examples_and_scaling(self):
        p = self.p.view(2, 4, 5, 12)
        q = p[:, :2]
        effect = torch.cat((q, q + .5), 1)
        self.assertLess(m.interaction(effect).abs().max(), 1.e-14)
        beta = m.scale_fit(p, p * 2.5 + effect)
        torch.testing.assert_close(beta, beta.new_full((5,), 2.5))
        first = p.clone()
        first[:, :, 0] = 0.
        self.assertEqual(m.scale_fit(first, p)[0].item(), 1.)
        # Each action order must start from the same image within an initial state.
        z = self.z[::2].repeat_interleave(2, dim=0)
        out = m.rescale(z, self.p, beta)
        torch.testing.assert_close(m.interaction(out.reshape_as(p)), 2.5*m.interaction(p))
        unmatched = m.rescale(self.z, self.p, beta)
        self.assertFalse(torch.allclose(m.interaction(unmatched.reshape_as(p)), 2.5*m.interaction(p)))
        self.assertAlmostEqual(m.units(self.z, self.p, self.p)[3].item(), 1.e-6)

    def test_hadamard_equivalence_and_truth_stop(self):
        y = self.y.reshape(2, 4, 5, 12).requires_grad_()
        p = self.p.reshape_as(y).requires_grad_()
        cost, mse, pair = m.objective(p, y, self.scale, "paired")
        a, b, c, d = (p - y).unbind(1)
        r = torch.stack((a+b+c+d, a+b-c-d, a-b+c-d, a-b-c+d))
        torch.testing.assert_close(mse, r.square().sum(0).mean()/16.)
        torch.testing.assert_close(pair, r[-1, :, 1:].square().mean())
        torch.testing.assert_close(cost, (mse + .25 * pair) / self.scale[-1].square())
        self.assertEqual(m.objective(p, y, self.scale, "uniform")[0] * self.scale[-1].square(), mse)
        cost.backward()
        self.assertIsNotNone(p.grad)
        self.assertIsNone(y.grad)

    def test_shape_errors(self):
        net = self.make()
        with self.assertRaises(ValueError):
            net(self.z, self.p, self.u[:, :-1])
        with self.assertRaises(ValueError):
            m.units(self.z, self.p, self.y[:, 1:])
        with self.assertRaises(ValueError):
            m.interaction(torch.zeros(2, 3, 5, 4))
        with self.assertRaises(ValueError):
            m.InterventionMemory("unknown", self.scale)


if __name__ == "__main__":
    unittest.main()
