"""Mechanism and gradient tests use a differentiable toy JEPA, no external data."""
import unittest

import torch

from mqr.jepa import intervention_control as ctrl
from mqr.jepa.intervention_memory import InterventionMemory


class Control(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(887)
        self.start, self.goal = torch.randn(2, 3, 8, dtype=torch.float64)
        self.net = InterventionMemory("ring", torch.ones(4), dim=8, width=12).double().eval()
        self.net.requires_grad_(False)
        self.net.output.weight.normal_(0., .14)
        self.matrix = .2 * torch.randn(10, 8, dtype=torch.double)
        self.leaves = [torch.randn(3, 10, dtype=torch.double, requires_grad=True) for _ in range(5)]
        self.actions = torch.stack(self.leaves, 1)
        self.path = self.roll(self.actions)

    def roll(self, u):
        x = self.start
        values = []
        for action in u.unbind(1):
            x = torch.tanh(.7*x + action @ self.matrix)
            values.append(x)
        return torch.stack(values, 1)

    def result(self, **options):
        return ctrl.solve(self.start, self.goal, self.path, self.leaves, self.net,
                          rule=ctrl.Rule(**options), retain_graph=True)

    def test_independent_actions(self):
        for leaves in ([self.leaves[0]]*5, [v+.0 for v in self.leaves],
                       self.leaves[:-1], [v.detach() for v in self.leaves]):
            with self.assertRaises(ValueError):
                ctrl.solve(self.start, self.goal, self.path, leaves, self.net)
        with self.assertRaises(ValueError):
            ctrl.solve(self.start, self.goal, self.path.detach(), self.leaves, self.net)
        with self.assertRaises(ValueError):
            self.result(source="gru")
        with self.assertRaises(ValueError):
            ctrl.Rule(step="none")
        with self.assertRaises(ValueError):
            ctrl.Rule(memory="reset", derivative="path")
        with self.assertRaises(ValueError):
            self.result(source="scale")

    def test_factorial(self):
        complete = self.result()
        nominal = self.result(source="nominal")
        value = self.result(derivative="value")
        slope = self.result(derivative="slope")
        self.assertTrue(torch.equal(slope.loss, nominal.loss))
        self.assertTrue(torch.equal(complete.terminal, value.terminal))
        d = self.net(self.start, self.path, self.actions).adjustment[:, -1]
        expected = torch.stack(torch.autograd.grad(d, self.leaves, d.detach()), 1)
        observed = complete.gradient + nominal.gradient - value.gradient - slope.gradient
        torch.testing.assert_close(expected, observed, atol=1.e-13, rtol=1.e-13)
        self.assertGreater(float(expected.abs().max()), 1.e-3)

    def test_detach_routes(self):
        y = self.result()
        a = self.result(derivative="path")
        b = self.result(derivative="command")
        x = self.result(derivative="value")
        self.assertTrue(all(torch.equal(y.terminal, v.terminal) for v in (a, b, x)))
        self.assertTrue(all((v.gradient != y.gradient).any() for v in (a, b, x)))
        torch.testing.assert_close(y.gradient, a.gradient + b.gradient - x.gradient,
                                   atol=1.e-13, rtol=1.e-13)

    def test_cut_stops_only_history_not_nominal_path(self):
        y, cut = self.result(), self.result(memory="cut")
        self.assertTrue(torch.equal(y.terminal, cut.terminal))
        torch.testing.assert_close(y.gradient[:, -1], cut.gradient[:, -1], rtol=0., atol=0.)
        self.assertTrue((y.gradient[:, :-1] != cut.gradient[:, :-1]).any())
        self.assertTrue(cut.gradient[:, 0].any())
        self.assertFalse(torch.equal(y.terminal, self.result(memory="swap").terminal))
        self.assertFalse(torch.equal(y.terminal, self.result(memory="reset").terminal))

    def test_step_and_zero_correction(self):
        d = self.result(source="nominal", step="none")
        self.assertIsNone(d.gradient)
        self.assertTrue(torch.equal(self.actions, d.actions))
        y = self.result(step="constant")
        torch.testing.assert_close(y.step.flatten(1).norm(dim=1), y.step.new_full((3,), .2))
        self.net.output.weight.zero_()
        a, b = self.result(), self.result(source="nominal")
        self.assertTrue(all(torch.equal(x, z) for x, z in zip(a, b)))
        x = a.step.view(3, 5, 5, 2)
        self.assertTrue(torch.equal(x, x[:, :, :1].expand_as(x)))
        self.assertLessEqual(float(x.norm(dim=-1).max()), .2+1.e-14)
        self.assertTrue(all(v.grad is None for v in self.leaves))

    def test_directional_derivatives_at_frozen_reference(self):
        direction = torch.randn_like(self.actions)
        nominal, command = self.path.detach(), self.actions.detach()
        residual = self.net(self.start, nominal, command).adjustment[:, -1]
        for mode in ("both", "slope", "value", "path", "command"):
            def objective(eps):
                u = command + eps*direction
                p = self.roll(u)
                h = self.net(self.start, nominal if mode=="command" else p,
                             command if mode=="path" else u).adjustment[:, -1]
                if mode == "value":
                    h = residual
                if mode == "slope":
                    h = h - residual
                return .5*(p[:, -1]+h-self.goal).square().sum(1)
            eps = 2.e-6
            reference = (objective(eps)-objective(-eps))/(2*eps)
            y = self.result(derivative=mode)
            torch.testing.assert_close(reference, (y.gradient*direction).sum((1, 2)),
                                       rtol=1.e-7, atol=1.e-8)


if __name__ == "__main__":
    unittest.main()
