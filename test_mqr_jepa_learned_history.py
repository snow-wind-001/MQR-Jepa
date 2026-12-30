"""Causal history and feedback separation on synthetic, local tensors."""
import unittest

import torch

from mqr.jepa import learned_history as lh


class TestLearnedHistory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(61483)
        self.z = torch.randn(6, 21, dtype=torch.double)
        self.goal = torch.randn_like(self.z)
        self.path = torch.randn(6, 5, 21, dtype=torch.double)
        self.commands = torch.randn(6, 5, 10, dtype=torch.double)
        self.plan = lh.Plan(self.z, self.goal, self.path, self.commands)
        self.first = lh.Plan(self.goal, self.z, self.path.flip(1), self.commands.flip(1))
        self.slots = torch.arange(6)

    def network(self, method="ring"):
        model = lh.HistoryNetwork(method).double()
        torch.nn.init.normal_(model.readout[-1].weight)
        return model

    def test_zero_readout_preserves_every_forecast_and_action(self):
        for m in lh.TRAINED:
            model = lh.HistoryNetwork(m).double()
            prior = model.retain(self.first)
            result = model(self.plan, prior, guard=True)
            self.assertTrue(torch.equal(result.forecast, self.plan.path))
            self.assertEqual(torch.count_nonzero(result.action_delta).item(), 0)

    def test_norm_and_order_separated(self):
        token = self.plan.inputs()[0]
        for method in ("ring", "commuting", "sum", "swap"):
            net = self.network(method)
            a, b = net.states(token), net.states(token.flip(1))
            if method != "sum":
                torch.testing.assert_close(a.norm(dim=2), net.initial.norm().expand_as(a[:, :, 0]),
                                           rtol=0., atol=5.e-15)
            if method in ("sum", "commuting"):
                torch.testing.assert_close(a[:, -1], b[:, -1], atol=1.e-15, rtol=0.)
            else:
                self.assertGreater(float((a[:, -1]-b[:, -1]).abs().max().detach()), .01)

    def test_frozen_exchange_does_not_rewrite_second_output(self):
        net = self.network()
        h, *_ = self.plan.inputs()
        swapped = net.states(h, swap=True)
        original = net.states(h)
        self.assertTrue(torch.equal(original[:, :2], swapped[:, :2]))
        perm = net.states(h[:, [0, 2, 1, 3, 4]])
        torch.testing.assert_close(swapped[:, 2:], perm[:, 2:], rtol=0., atol=0.)
        self.assertFalse(torch.equal(original[:, -1], swapped[:, -1]))

    def test_future_motion_cannot_change_released_prefix(self):
        p, u = self.path.clone(), self.commands.clone()
        p[:, 2:] += 20.
        u[:, 2:] *= -2.
        shifted = lh.Plan(self.z, self.goal, p, u)
        for m in lh.TRAINED:
            model = self.network(m)
            prior = model.retain(self.first)
            for guarded in (True, False):
                a, b = (model(t, prior, guard=guarded) for t in (self.plan, shifted))
                for x, y in zip(a, b):
                    torch.testing.assert_close(x[:, :2], y[:, :2], rtol=0., atol=0.)

    def test_no_prior_and_no_error_masks(self):
        none = self.network("no_prior")
        self.assertIsNone(none.retain(self.first))
        memory = self.network("no_error").retain(self.first)
        self.assertIsNone(memory.endpoint)
        self.assertEqual(memory.nbytes, 6*16*8)
        with self.assertRaises(ValueError):
            none(self.plan, memory)
        with self.assertRaises(ValueError):
            self.network("ring")(self.plan, memory)
        net = self.network("ring")
        prior = net.retain(self.first)
        altered = lh.Prior(prior.state, prior.endpoint+1)
        self.assertFalse(torch.equal(net(self.plan, prior).forecast, net(self.plan, altered).forecast))

    def test_command_only_distillation_does_not_read_paths(self):
        net = self.network("commands")
        p1 = lh.Plan(self.z, self.goal, self.path*1.e3, self.commands)
        p2 = lh.Plan(self.z, self.goal, self.path.flip(1), self.commands)
        first = net.retain(p1)
        second = net.retain(p2)
        self.assertTrue(torch.equal(first.state, second.state))
        self.assertIsNone(first.endpoint)
        self.assertTrue(torch.equal(net(p1, second).action_delta, net(p2, first).action_delta))

    def test_retrieval_keeps_all_prior_tokens(self):
        model = self.network("query_cache")
        cache = model.retain(self.first)
        self.assertTrue(torch.equal(cache.state, self.first.inputs()[0]))
        self.assertEqual(cache.nbytes, 6*(5*16+21)*8)
        a = model(self.plan, cache)
        b = model(self.plan, lh.Prior(cache.state.flip(1), cache.endpoint))
        torch.testing.assert_close(a.forecast, b.forecast, rtol=0., atol=1.e-14)
        key = cache.state.clone()
        key[:, 0] = 0.
        c = model(self.plan, lh.Prior(key, cache.endpoint))
        self.assertFalse(torch.equal(a.forecast, c.forecast))

    def test_independent_interventions_preserve_the_other_signal(self):
        from experiments import mqr_jepa_learned_history as run
        net = self.network()
        retained = {name: run.retained(name, net, self.first, self.slots, self.z)
                    for name in run.INTERVENTIONS}
        original = retained["unprotected"]
        self.assertTrue(torch.equal(original.state, retained["erase_error"].state))
        self.assertTrue(torch.equal(self.z, retained["erase_error"].endpoint))
        self.assertTrue(torch.equal(original.endpoint, retained["erase_memory"].endpoint))
        self.assertEqual(torch.count_nonzero(retained["erase_memory"].state).item(), 0)
        self.assertTrue(torch.equal(original.state, retained["swap_current"].state))
        self.assertFalse(torch.equal(original.state, retained["swap_first"].state))
        self.assertIsNone(retained["erase_both"])
        self.assertEqual(self.network("error_only").retain(self.first).nbytes, 6*21*8)

    def test_temporal_loss_with_reached_frames_matches_classification(self):
        valid = torch.ones(6, 5, dtype=torch.bool)
        target = self.path.roll(1, 1)
        a = self.commands[:, :4]
        parts = lh.loss_terms(self.plan, self.path, a, target, a, valid, valid[:, :4], 6)
        y = torch.cat((self.z[:, None], target), dim=1)
        logits = -(self.path[:, :, None]-y[:, None]).square().mean(-1)/.04
        ce = torch.nn.functional.cross_entropy(logits.flatten(0, 1), torch.arange(1, 6).repeat(6))
        torch.testing.assert_close(ce, parts["temporal"])

    def test_other_slots_cannot_supply_feedback(self):
        net = self.network()
        prior = net.retain(self.first)
        test = prior.select(torch.tensor([0, 2, 3, 4, 5, 1]))
        a, b = (net(self.plan, p, guard=True).forecast for p in (prior, test))
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertFalse(torch.equal(a[1:], b[1:]))

    def test_history_gradients_reach_both_givens_layers(self):
        net = self.network()
        prior = net.retain(self.first)
        prior.state.retain_grad()
        out = net(self.plan, prior)
        out.forecast.square().mean().backward()
        self.assertGreater(float(prior.state.grad.abs().sum()), 0.)
        for w in net.angles.weight.grad.chunk(2):
            self.assertGreater(float(w.abs().sum()), 0.)

    def test_absent_measurements_have_no_influence(self):
        observed = self.path.clone()
        times = torch.arange(1, 6)[None]
        ends = torch.tensor([[0, 1, 2, 3, 4, 5]]).T
        reached, live = times <= ends, times[:, :4] < ends
        target = self.commands[:, 1:].clone()
        f = self.path.clone().requires_grad_(True)
        a = self.commands[:, :4].clone().requires_grad_(True)
        def losses():
            return lh.loss_terms(self.plan, f, a, observed, target, reached, live, 4)
        valid = losses()
        target[~live] = float("nan")
        observed[~reached] = float("nan")
        changed = losses()
        for k in valid:
            torch.testing.assert_close(valid[k], changed[k])
        lh.objective("ring", changed).backward()
        self.assertTrue(torch.isfinite(f.grad).all() and torch.isfinite(a.grad).all())
        self.assertTrue((a.grad[~live] == 0.).all() and (f.grad[~reached] == 0.).all())

    def test_equal_solve_weight_and_terminal_action_exclusion(self):
        reached = torch.ones(6, 5, dtype=torch.bool)
        live = reached[:, :4].clone()
        live[:, 3] = False
        pred = self.path.clone()
        pred[:5] += .5
        action = torch.zeros_like(self.commands[:, :4])
        action[-1] = 2.
        action[:, 3] = 1.e5
        terms = lh.loss_terms(self.plan, pred, action, self.path, torch.zeros_like(action),
                              reached, live, 5)
        self.assertAlmostEqual(float(terms["visual"]), .125/.04)
        self.assertAlmostEqual(float(terms["action"]), 2./.02)
        for m in ("commands", "action"):
            self.assertIs(lh.objective(m, terms), terms["action"])
        self.assertIs(lh.objective("visual", terms), terms["visual"])

    def test_storage_and_gru_budget(self):
        sizes = {m: sum(p.numel() for p in lh.HistoryNetwork(m).parameters()) for m in lh.TRAINED}
        self.assertEqual({sizes[m] for m in sizes if m != "gru"}, {1890})
        self.assertGreaterEqual(sizes["gru"], sizes["ring"])
        self.assertLess(sizes["gru"]/sizes["ring"], 1.05)
        net = self.network()
        self.assertEqual(net.retain(self.first).nbytes, 6*(16+21)*8)


if __name__ == "__main__":
    unittest.main()
