"""Synthetic checks independent of the rendering and training stacks."""
import unittest

import torch

from mqr.jepa import orthogonal_innovation as method


def rollout(z, u, dynamics):
    h = z
    values = []
    for block in u.unbind(1):
        h = torch.tanh(h + block@dynamics)
        values.append(h)
    return method.Path(z, torch.stack(values, 1), u)


class TestTrajectoryKey(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(27513)

        def normal(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        self.matrix = normal(10, 9)/8
        self.first = rollout(normal(6, 9), normal(6, 5, 10), self.matrix)
        self.slots = [0, 2, 5]
        self.z = self.first.prediction[self.slots, -1] + .03*normal(3, 9)
        self.u = normal(3, 5, 10)
        self.goal = normal(3, 9)
        self.leaves = [x.clone().requires_grad_() for x in self.u.unbind(1)]
        self.second = rollout(self.z, torch.stack(self.leaves, 1), self.matrix)

    def update(self, arm):
        return method.revise(method.remember(self.first, arm), self.slots, self.second,
                             self.goal, self.leaves, retain_graph=True)

    def test_rotation_is_proper_orthogonal_for_every_input(self):
        q = self.first.start[0].repeat(10, 1)
        eye = torch.eye(10, dtype=q.dtype)
        a, b = method.rotate(eye[:, :9], eye[:, 9:], q)
        r = torch.cat((a, b), 1)
        torch.testing.assert_close(r@r.T, eye, rtol=0., atol=1.e-15)
        self.assertAlmostEqual(torch.det(r).item(), 1., places=13)
        z = torch.zeros_like(q, requires_grad=True)
        a, b = method.rotate(eye[:, :9], eye[:, 9:], z)
        self.assertTrue(torch.equal(torch.cat((a, b), 1), eye))
        derivative, = torch.autograd.grad(a.sum(), z)
        self.assertTrue(torch.equal(derivative[-1], torch.ones_like(z[0])))

    def test_noncommuting_order_and_basis_equivariance(self):
        q = self.first.prediction
        p = q[:, [0, 2, 1, 3, 4]]
        r = torch.linalg.qr(q[:2].flatten(0, 1)[:9]).Q
        h = method.encode(q, "ring")
        torch.testing.assert_close(method.encode(q@r, "ring"), h@r, rtol=1.e-13, atol=1.e-13)
        self.assertGreater((method.encode(p, "ring")-h).norm().item(), .01)
        for mode in ("full", "sum"):
            def kernel(x):
                y = method.encode(x, mode)
                return y@y.T
            torch.testing.assert_close(kernel(p), kernel(q), rtol=1.e-13, atol=1.e-13)

    def test_compact_state_and_exact_ridge_solution_per_live_slot(self):
        mem = method.remember(self.first)
        self.assertEqual(mem.nbytes, 6*(9+9+2)*8)
        self.assertFalse(mem.end.requires_grad or mem.key.requires_grad)
        self.assertEqual(mem.end.untyped_storage().nbytes(), mem.end.numel()*8)
        query = self.second.key("ring", False)
        t = method.terminal(mem, self.slots, self.second, self.goal)
        for j, i in enumerate(self.slots):
            x = mem.key[i]
            m = torch.eye(len(x), dtype=x.dtype)+torch.outer(x, x)
            weight = torch.linalg.solve(m, torch.outer(x, self.z[j]-mem.end[i]))
            expected = query[j]@weight
            torch.testing.assert_close(t.error[j], self.second.prediction[j,-1]-self.goal[j]+expected)
            self.assertLessEqual(abs(t.beta[j].item()), .5)
        self.assertFalse(t.beta.requires_grad)

    def test_fixed_and_differentiated_kernel_have_identical_forward_values(self):
        for mode in ("ring", "sum", "full"):
            stop, opened = self.update(mode), self.update(mode+"_grad")
            for name in ("loss", "beta", "factor"):
                self.assertTrue(torch.equal(getattr(stop, name), getattr(opened, name)))
            self.assertGreater((stop.gradient-opened.gradient).abs().max().item(), 1.e-7)

    def test_analytic_and_differenced_derivatives(self):
        # Hold actor outputs independent. A fixed kernel freezes its value at the proposal.
        direction = self.u.flip(1)
        for mode in ("adjoint", "ring", "ring_grad", "full_grad", "sum_grad"):
            mem = method.remember(self.first, mode)
            result = self.update(mode)
            self.assertTrue((result.factor == 1.).all())
            fixed = result.beta[:,None]*(self.z-self.first.prediction[self.slots,-1])
            def probe(eps):
                path = rollout(self.z, self.u+eps*direction, self.matrix)
                err = method.terminal(mem, self.slots, path, self.goal).error if mode.endswith(
                    "_grad") else path.prediction[:,-1]-self.goal+fixed
                return .5*err.square().sum(1)
            numerical = (probe(1.e-5)-probe(-1.e-5))/2.e-5
            torch.testing.assert_close((result.gradient*direction).sum((1,2)), numerical, rtol=2.e-8, atol=1.e-9)

    def test_gradient_decomposition_and_sign(self):
        base, plus, minus = [self.update(x) for x in ("adjoint", "ring", "negative")]
        self.assertTrue(torch.equal(plus.beta, -minus.beta))
        torch.testing.assert_close(plus.gradient+minus.gradient, 2*base.gradient,
                                   rtol=1.e-13, atol=1.e-13)
        self.assertEqual(method.remember(self.first, "adjoint").nbytes, 0)
        self.assertTrue(torch.equal(base.beta, torch.zeros_like(base.beta)))

    def test_command_bound_and_no_change_at_zero_error(self):
        for mode in method.ARMS:
            result = self.update(mode)
            self.assertTrue(torch.equal(result.actions[:,:2], self.u[:,:2]))
            self.assertTrue((result.step.reshape(3,25,2).norm(dim=2) <= .20+1.e-14).all())
            self.assertTrue(torch.equal(result.step.reshape(3,5,5,2).diff(dim=2), torch.zeros(
                3,5,4,2,dtype=self.u.dtype)))
            zero = method.revise(method.remember(self.first, mode), self.slots, self.second,
                                 self.second.prediction[:,-1], self.leaves, retain_graph=True)
            self.assertTrue(torch.equal(zero.actions, self.u))

    def test_support_isolation_and_clipping(self):
        reference = self.update("ring")
        self.first.prediction[2,-1] += 1000.
        changed = self.update("ring")
        self.assertLess(changed.factor[1].item(), 1.)
        for field in ("actions", "loss", "beta", "gradient"):
            self.assertTrue(torch.equal(getattr(reference, field)[[0,2]], getattr(changed, field)[[0,2]]))
        mem = method.remember(self.first)
        error = method.terminal(mem, self.slots, self.second, self.goal).error
        raw = self.second.prediction[:,-1]-self.goal
        self.assertTrue(((error-raw).norm(dim=1) <= .5*raw.norm(dim=1)+1.e-14).all())

    def test_five_axis_commands_and_invalid_inputs(self):
        u = self.u.repeat(1, 1, 3)[:,:,:25]
        x = method.Path(self.z, self.second.prediction, u)
        self.assertEqual(x.key("ring",True).shape, (3,14))
        with self.assertRaises(ValueError):
            method.Path(self.z, self.second.prediction, u[:,:,:24])
        with self.assertRaises(ValueError):
            method.remember(self.first, "unknown")
        for slots in ([0,2,2], [5,2,0], [], [1,2,6], [-1,2,3]):
            with self.assertRaises(ValueError):
                method.terminal(method.remember(self.first), slots, self.second, self.goal)
        with self.assertRaises(ValueError):
            method.revise(method.remember(self.first), self.slots, self.second, self.goal,
                          [self.leaves[0]]*5)


if __name__ == "__main__":
    unittest.main()
