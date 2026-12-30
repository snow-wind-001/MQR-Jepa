"""Check the time order, gradients and real Direct input path of action adaptation."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from mqr.jepa import imagined_policy as policy
from mqr.jepa.intact_imagined_policy import solve
from mqr.jepa.predictor_fusion import PredictorFusion
from test_mqr_jepa_predictor_control import DirectToy


class TestPolicy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22631)
        self.model = DirectToy().eval().double().requires_grad_(False)
        self.a = torch.randn(6, 4, dtype=torch.double)
        self.z = torch.randn(6, 6, 12, dtype=torch.double)
        self.info = {k: torch.randn(6, 1, 3, 2, 2, dtype=torch.double) for k in ("pixels", "goal")}
        self.info["action"] = self.a[:, None]

    def make(self, mode="ring", zero=False):
        head = policy.ImaginedPolicy(mode, width=12, action_dim=4, dim=8).eval().double()
        if not zero:
            nn.init.normal_(head.readout.weight, std=.2)
        return head

    def plan(self, net, **kwargs):
        return net.plan(self.model, self.z[:, 0], self.z[:, -1], self.a, **kwargs)

    def test_zero_bridge_and_disabled_exact(self):
        base = self.model.get_action(self.info)
        for mode in policy.MODES:
            net = self.make(mode, True)
            row, changes = solve(self.model, net, self.info)
            self.assertTrue(torch.equal(row.actions, base))
            self.assertEqual(int(changes.count_nonzero()), 0)
            off, _ = solve(self.model, self.make(mode), self.info, "off")
            self.assertTrue(torch.equal(off.actions, base))
            self.assertTrue(torch.equal(row.prediction, off.prediction))

    def test_independent_direct_and_differentiable_planner_match(self):
        for mode in policy.MODES:
            net = self.make(mode)
            row, shifts = solve(self.model, net, self.info)
            manual = net.plan(self.model, row.start, row.goal, self.a)
            for v, w in zip(manual, (row.prediction, row.actions, shifts), strict=True):
                self.assertTrue(torch.equal(v, w), mode)
            self.assertLessEqual(float(shifts.abs().max()), .5)
            base = PredictorFusion("frozen", width=12, action_dim=4)
            self.assertTrue(torch.equal(base.imagine(self.model, row.start, row.actions), row.prediction))

    def test_swap_is_delayed_and_not_commutative(self):
        for name in ("ring", "sum", "commuting"):
            net = self.make(name)
            ref, _ = solve(self.model, net, self.info)
            rev, _ = solve(self.model, net, self.info, "swap")
            self.assertTrue(torch.equal(ref.actions[:, :2], rev.actions[:, :2]))
            if name == "ring":
                self.assertFalse(torch.allclose(ref.actions[:, 2], rev.actions[:, 2]))
            else:
                torch.testing.assert_close(ref.actions, rev.actions, atol=1.e-12, rtol=0.)

    def test_reset_equals_matched_last(self):
        net, last = self.make(), self.make("last")
        last.load_state_dict(net.state_dict())
        a = self.plan(net, method="reset")
        b = self.plan(last)
        self.assertTrue(torch.equal(a.actions, b.actions))
        self.assertFalse(torch.equal(self.plan(net).actions, a.actions))

    def test_norm_preservation(self):
        net = self.make()
        h = net.start(6).h
        for _ in range(256):
            h = net.write(h, torch.randn_like(h))
        torch.testing.assert_close(h.norm(dim=1), net.start(6).h.norm(dim=1), rtol=0., atol=1.e-12)

    def test_terminal_gradient_reaches_first_block_and_gate(self):
        net = self.make()
        commands = []
        old = net.step

        def capture(*args, **kwargs):
            shift, state = old(*args, **kwargs)
            shift.retain_grad()
            commands.append(shift)
            return shift, state

        with patch.object(net, "step", capture):
            path = self.plan(net)
        policy.loss(path, self.z[:, 1:])["terminal"].backward()
        self.assertGreater(float(commands[0].grad.norm()), 0.)
        self.assertGreater(float(net.encoder.weight.grad.norm()), 0.)
        self.assertGreater(float(net.readout.weight.grad.norm()), 0.)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_detach_changes_gradients_only(self):
        net = self.make()
        a = self.plan(net)
        b = self.plan(net, detach_prediction=True)
        self.assertTrue(torch.equal(a.actions, b.actions))
        self.assertTrue(torch.equal(a.prediction, b.prediction))
        self.assertFalse(b.prediction.requires_grad)
        labels = torch.randn_like(a.actions)
        grads = []
        for q, kind in ((a, "clone"), (b, "detached")):
            val = policy.loss(q, self.z[:, 1:], kind, labels)["total"]
            grads.append(torch.autograd.grad(val, net.readout.weight)[0])
        self.assertFalse(torch.allclose(*grads))

    def test_objective_separates_teachers(self):
        forecast = self.plan(self.make())
        a = policy.loss(forecast, self.z[:, 1:])
        b = policy.loss(forecast, self.z[:, 1:], "no_time")
        torch.testing.assert_close(a["total"]-b["total"], .05*a["time"])
        with self.assertRaises(ValueError):
            policy.loss(forecast, self.z[:, 1:], labels=torch.ones_like(forecast.actions))
        with self.assertRaises(ValueError):
            policy.loss(forecast, self.z[:, 1:], "clone")

    def test_history_isolation_and_cleanup(self):
        net = self.make()
        base, _ = solve(self.model, net, self.info)
        inputs = {k: q.clone() for k,q in self.info.items()}
        for v in inputs.values():
            v[1:].mul_(-3.)
        branch, _ = solve(self.model, net, inputs)
        self.assertTrue(torch.equal(branch.actions[0], base.actions[0]))
        with patch.object(net, "step", side_effect=RuntimeError("halt")):
            with self.assertRaisesRegex(RuntimeError, "halt"):
                solve(self.model, net, self.info)
        self.assertFalse(self.model.predictor._forward_hooks)
        self.assertNotIn("action_mean", vars(self.model.intent_actor))
        self.assertTrue(torch.equal(solve(self.model, net, self.info)[0].actions, base.actions))
        with self.assertRaises(ValueError):
            solve(self.model, net, dict(self.info, ids=torch.arange(6)))

    def test_parameter_budget(self):
        counts = [sum(p.numel() for p in policy.ImaginedPolicy(mode).parameters()) for mode in policy.MODES]
        self.assertLess(max(counts)/min(counts), 1.02)

    def test_gradient_after_zero_bridge_separates_later_state_use(self):
        from experiments import mqr_jepa_imagined_policy as training

        batch = dict(original=self.z, previous=self.a[:, None], command=torch.randn(6, 5, 4).double())
        for m in policy.MODES:
            net = self.make(m, zero=True)
            optim = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
            kind = "detached" if m == "ring" else "main"
            with patch.object(training, "MICRO", 3), patch.object(training, "BATCH", 6):
                a,_ = training.step(self.model, net, optim, batch, kind)
                b,_ = training.step(self.model, net, optim, batch, kind, True)
            self.assertEqual(a["encoder_gradient"], 0.)
            self.assertGreater(b["encoder_gradient"], 0.)
            if m in ("ring", "commuting", "sum", "gru"):
                self.assertTrue(all(b["carry_"+str(i)] > 0. for i in range(1, 5)))


if __name__ == "__main__":
    unittest.main()
