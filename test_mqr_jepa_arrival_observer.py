"""Time order, orthogonal memory, intervention and signed action invariants."""
import unittest

import torch
from torch import nn

from mqr.jepa import arrival_observer as ao


class TestObserver(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(75421)
        self.z = torch.randn(13, 11, 8, dtype=torch.double)
        self.c = .4*self.z+torch.randn_like(self.z)
        self.u = torch.randn(13, 10, 10, dtype=torch.double)
        self.mean = torch.tensor([.2, -.3], dtype=torch.double)
        self.std = torch.tensor([1., 2.], dtype=torch.double)
        self.coord = ao.Coordinates.fit(self.z, self.c, self.u, self.mean, self.std)
        self.x = self.coord.represent(self.z, self.c)
        self.imagined = torch.randn_like(self.z[:, 1:6])
        self.prefix = self.u[:, :5]

    def net(self, mode="ring", fresh=False):
        model = ao.ArrivalObserver(mode, width=8, dim=6).double()
        if not fresh:
            for p in model.parameters():
                nn.init.normal_(p, std=.2)
        return model

    def path(self, model, method="keep", x=None, prefix=None):
        features = self.x if x is None else x
        commands = self.prefix if prefix is None else prefix
        first = features[:, 0]
        pred = model.forecast(first, self.imagined, commands, method)
        state = model.boundary(self.coord, first, pred, commands, method)
        decision = model.arrive(self.coord, state, features[:, 5], features[:, 10], commands[:, 4], method)
        return pred, state, decision

    def test_unit_normalization_and_disjoint_totals(self):
        z, r = self.x.chunk(2, -1)
        for x in (z, r):
            self.assertLess(float(x.mean(0).mean(0).abs().max()), 1.e-12)
            self.assertAlmostEqual(float(x.square().mean()), 1., places=12)
        command = self.u.reshape(len(self.u), 50, 2)*self.std+self.mean
        sums = ao.relative(self.u, self.coord.mean, self.coord.std)
        torch.testing.assert_close(sums[:, :5].sum(1), command[:, :25].sum(1)/self.std)
        torch.testing.assert_close(sums[:, 5:].sum(1), command[:, 25:].sum(1)/self.std)

    def test_zero_increment_recovers_constant_baselines(self):
        for mode in ao.MODES:
            net = self.net(mode, True)
            pred, history, result = self.path(net)
            self.assertTrue(torch.equal(pred.baseline, pred.predicted))
            self.assertTrue(torch.equal(result.nominal, result.total))
            self.assertEqual(int(history.code.shape[-1]), 6)
        _, _, disabled = self.path(self.net(), "fixed")
        self.assertTrue(torch.equal(disabled.nominal, disabled.total))

    def test_orthogonal_causal_swap_and_controls(self):
        for mode in ("ring", "commuting", "sum"):
            net = self.net(mode)
            a, _, _ = self.path(net)
            b, _, _ = self.path(net, "swap")
            self.assertTrue(torch.equal(a.predicted[:, :2], b.predicted[:, :2]))
            if mode != "sum":
                target = net.initial.norm().expand(13, 5)
                torch.testing.assert_close(a.states.norm(dim=-1), target, atol=2.e-14, rtol=0)
            delta = float((a.states[:, -1]-b.states[:, -1]).abs().max().detach())
            if mode == "ring":
                self.assertGreater(delta, 1.e-3)
            else:
                self.assertLess(delta, 2.e-14)

    def test_replan_inputs_not_used_before_arrival(self):
        net = self.net()
        a, old, _ = self.path(net)
        x = self.x.clone()
        x[:, 1:] *= -100
        b, new, _ = self.path(net, x=x)
        self.assertTrue(torch.equal(a.predicted, b.predicted))
        self.assertTrue(torch.equal(old.code, new.code))
        self.assertTrue(torch.equal(old.estimate, new.estimate))
        commands = self.prefix.clone()
        commands[:, -1] *= -5.
        c, _, _ = self.path(net, prefix=commands)
        self.assertTrue(torch.equal(a.predicted[:, :4], c.predicted[:, :4]))
        self.assertFalse(torch.equal(a.predicted[:, -1], c.predicted[:, -1]))

    def test_slot_selection_is_local(self):
        net = self.net()
        _, bound, all_rows = self.path(net)
        ids = torch.tensor([6, 1, 9, 2])
        selected = net.arrive(self.coord, bound.select(ids), self.x[ids, 5], self.x[ids, 10], self.u[ids, 4])
        torch.testing.assert_close(all_rows.total[ids], selected.total)
        with self.assertRaises(ValueError):
            bound.select(torch.tensor([1, 1]))

    def test_projection_and_history_removal_masks(self):
        x = self.x.clone()
        x[..., 8:] *= -7.
        z_only = self.net("z_only")
        self.assertTrue(torch.equal(self.path(z_only)[2].total, self.path(z_only, x=x)[2].total))
        direct = self.net("instant")
        x = self.x.clone()
        x[:, 0] *= -1.e4
        self.assertTrue(torch.equal(self.path(direct)[2].total, self.path(direct, x=x)[2].total))
        net = self.net()
        _, _, base = self.path(net)
        _, _, raw = self.path(net, "uncalibrated")
        _, _, no_e = self.path(net, "no_error")
        self.assertFalse(torch.equal(base.error, raw.error))
        self.assertFalse(torch.equal(base.total, raw.total))
        self.assertEqual(int(torch.count_nonzero(no_e.error)), 0)

    def test_readout_gradient_enters_both_forecast_and_first_write(self):
        model = self.net()
        self.imagined.requires_grad_(True)
        _, _, decision = self.path(model)
        decision.total.square().mean().backward()
        self.assertGreater(model.observation.weight.grad.norm().item(), 0)
        self.assertGreater(self.imagined.grad[:, 0].norm().item(), 0)
        self.assertGreater(model.encoder.weight.grad.norm().item(), 0)

    def test_ramp_sum_clip_and_identity(self):
        plan = self.prefix.reshape(-1, 25, 2)
        own = plan.sum(1)/self.std
        revised = ao.revise(plan, own+1., self.std, 10.)
        torch.testing.assert_close(revised.sum(1), (own+1)*self.std)
        torch.testing.assert_close((revised-plan)[:, 0]*25, (revised-plan)[:, -1])
        torch.testing.assert_close(ao.revise(plan, own, self.std, 1.), plan)
        limited = ao.revise(plan, own+1.e3, self.std, .1)
        self.assertLessEqual((limited-plan).norm(dim=-1).max().item(), .100000001)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            ao.Coordinates.fit(self.z*0, self.c, self.u, self.mean, self.std)
        with self.assertRaises(ValueError):
            self.net().forecast(self.x[:, 0], self.imagined[:, :4], self.u[:, :4])
        with self.assertRaises(ValueError):
            ao.ArrivalObserver("ring", dim=7)
        with self.assertRaises(ValueError):
            ao.revise(torch.zeros(3, 25, 2), torch.full((3, 2), float("nan")), self.std, 1.)

    def test_evaluation_and_training_scales_are_distinct(self):
        evaluation_mean = torch.tensor([-.73, 1.91], dtype=torch.double)
        evaluation_std = torch.tensor([.5, 7.], dtype=torch.double)
        actual = self.prefix.reshape(-1, 25, 2)*evaluation_std+evaluation_mean
        normalized = ao.from_physical(actual, self.mean, self.std)
        _, state, _ = self.path(self.net(), prefix=normalized)
        torch.testing.assert_close(state.executed*self.std, actual.sum(1))
        torch.testing.assert_close(ao.revise(actual, state.executed, self.std, 1.), actual)

    def test_only_cls_error_changes(self):
        net = self.net()
        a, _, original = self.path(net)
        for method in ("no_r_prediction", "no_r_error"):
            b, _, changed = self.path(net, method)
            self.assertTrue(torch.equal(a.memory, b.memory))
            self.assertTrue(torch.equal(original.nominal, changed.nominal))
            self.assertTrue(torch.equal(original.past_error, changed.past_error))
            self.assertTrue(torch.equal(original.error[:, :8], changed.error[:, :8]))
            self.assertFalse(torch.equal(original.error[:, 8:], changed.error[:, 8:]))


if __name__ == "__main__":
    unittest.main()
