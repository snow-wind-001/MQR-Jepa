"""Analytic and finite-difference controls independent of simulator and internet."""
import unittest

import torch
from torch import nn

from mqr.jepa import adjoint_control as ctl
from mqr.jepa import predictor_fusion as pf
from test_mqr_jepa_predictor_fusion import ToyModel


class TestAdjoint(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31271)
        self.model = ToyModel().double().eval().requires_grad_(False)
        self.model.intent_actor.law = nn.Linear(36, 10).double().requires_grad_(False)
        self.model.action_encoder = nn.Linear(10, 12).double().requires_grad_(False)
        self.model.eval()
        self.x = torch.randn(6, 12, dtype=torch.double)
        self.goal = torch.randn_like(self.x)
        self.prev = torch.randn(6, 10, dtype=torch.double)
        self.ring = self.make("ring")

    def make(self, mode):
        net = pf.PredictorFusion(mode, width=12, action_dim=10, dim=8).double().eval()
        for p in net.parameters():
            nn.init.normal_(p, std=.18)
        return net.requires_grad_(False)

    def act(self, net=None, **kwargs):
        return ctl.solve(self.model, net or self.ring, self.x, self.goal, self.prev, ctl.Rule(**kwargs))

    def test_same_nominal_budget_and_fifth_block(self):
        calls, hooks = [], []
        for key, mod in (("world", self.model.predictor), ("action", self.model.action_encoder),
                         ("actor", self.model.intent_actor.law)):
            hooks.append(mod.register_forward_hook(lambda m, x, y, k=key: calls.append(k)))
        try:
            v = self.act()
        finally:
            for h in hooks:
                h.remove()
        self.assertEqual([calls.count(k) for k in ("world", "action", "actor")], [5,10,5])
        ref = self.ring.plan(self.model, self.x, self.goal, self.prev)
        self.assertTrue(torch.equal(ref.actions, v.proposed))
        self.assertTrue(torch.equal(ref.prediction, v.prediction))
        self.assertTrue((v.gradient.norm(dim=2) > 0).all().item())
        self.assertFalse(v.actions.requires_grad)
        self.assertTrue(all(p.grad is None for m in (self.model, self.ring) for p in m.parameters()))

    def test_independent_commands_and_finite_difference(self):
        for mode in ("frozen", "ring", "last", "linear", "gru", "commuting"):
            net = self.make(mode)
            for method in (("keep", "swap", "reset") if mode == "ring" else ("keep",)):
                v = self.act(net, method=method)
                d = torch.randn_like(v.proposed)
                def objective(a):
                    f = net.imagine(self.model, self.x, a, method)
                    return .5*(f[:, -1]-self.goal).square().sum(1)
                numeric = (objective(v.proposed+1.e-5*d)-objective(v.proposed-1.e-5*d))/2.e-5
                analytic = (d*v.gradient).sum((1, 2))
                torch.testing.assert_close(numeric, analytic, rtol=1.e-6, atol=1.e-9)

    def test_cut_only_history(self):
        v, cut = self.act(), self.act(stop_history=True)
        for key in ("proposed", "prediction", "loss"):
            self.assertTrue(torch.equal(getattr(v, key), getattr(cut, key)))
        self.assertTrue(torch.equal(v.gradient[:, 4], cut.gradient[:, 4]))
        self.assertFalse(torch.equal(v.gradient[:, :4], cut.gradient[:, :4]))
        a = self.act(update="constant")
        b = self.act(update="constant", stop_history=True)
        for z in (a,b):
            torch.testing.assert_close(z.step.flatten(1).norm(dim=1), torch.full_like(z.loss, .2))

    def test_no_cross_slot_gradient_scaling(self):
        a = self.act()
        for i in (0, 4):
            b = ctl.solve(self.model, self.ring, self.x[i:i+1], self.goal[i:i+1],
                          self.prev[i:i+1], ctl.Rule())
            torch.testing.assert_close(a.gradient[i], b.gradient[0], atol=1.e-12, rtol=1.e-12)
            torch.testing.assert_close(a.actions[i], b.actions[0], atol=1.e-12, rtol=1.e-12)

    def test_derivative_and_shorter_step_are_consistent(self):
        for kind in ("blocks", "dense", "last", "constant"):
            p = self.act(update=kind)
            self.assertTrue(((p.step*p.gradient).sum((1, 2)) < 0.).all())
            d = p.step.reshape(len(self.x), 5, 5, 2)
            self.assertLessEqual(float(d.norm(dim=-1).max()), .200000000001)
            if kind != "dense":
                self.assertTrue(torch.equal(d, d[:, :, :1].expand_as(d)))
            if kind == "last":
                self.assertFalse(d[:, :4].any().item())
        v = self.act()
        self.assertTrue(torch.equal(v.step, -self.act(update="opposite").step))
        loss = torch.full_like(v.loss, 1.e-6)
        d = ctl.correction(v.gradient, loss, "blocks")
        torch.testing.assert_close((d*v.gradient).sum((1, 2)), -.5*loss)

    def test_zero_energy_and_null_controls(self):
        x = torch.zeros(9, 5, 10)
        self.assertFalse(ctl.correction(x, torch.ones(9), "blocks").any().item())
        self.assertFalse(ctl.correction(torch.randn_like(x), torch.zeros(9), "constant").any().item())
        frozen = self.make("frozen")
        for update in ("none", "blocks"):
            a = self.act(method="off", update=update)
            b = self.act(frozen, update=update)
            self.assertTrue(torch.equal(a.actions, b.actions))
            if update == "none":
                self.assertIsNone(a.gradient)
                self.assertTrue(torch.equal(a.actions, a.proposed))
            else:
                self.assertTrue(torch.equal(a.gradient, b.gradient))

    def test_forbid_crossing_training_boundary(self):
        with self.assertRaises(ValueError):
            self.act(self.make("gru"), stop_history=True)
        with self.assertRaises(ValueError):
            self.act(method="swap", stop_history=True)
        with self.assertRaises(ValueError):
            self.act(self.ring.train())
        with self.assertRaises(ValueError):
            self.act(self.ring.eval().requires_grad_(True))
        with self.assertRaises(ValueError):
            ctl.correction(torch.ones(4, 5, 6), torch.zeros(4), "dense")


if __name__ == "__main__":
    unittest.main()
