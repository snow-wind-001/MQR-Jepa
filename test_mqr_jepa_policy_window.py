"""Isolate the final five commands and verify independent recurrence on small models."""
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_policy_window as audit
from experiments import mqr_jepa_policy_window as run
from mqr.jepa.imagined_policy import ImaginedPolicy
from mqr.jepa.intact_imagined_policy import solve
from mqr.jepa.policy_window import ALL, WindowPolicy
from test_mqr_jepa_predictor_control import DirectToy


class TestWindow(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29272)
        self.model = DirectToy().eval().double().requires_grad_(False)
        self.policy = ImaginedPolicy("ring", width=12, action_dim=4, dim=8).eval().double()
        nn.init.normal_(self.policy.readout.weight, std=.2)
        self.policy.requires_grad_(False)
        self.info = {k:torch.randn(7, 1, 3, 2, 2, dtype=torch.double) for k in ("pixels", "goal")}
        self.info["action"] = torch.randn(7, 1, 4, dtype=torch.double)

    def test_recomputed_last_block_uses_own_history_and_shadow_writes(self):
        z, g = (self.model.projector(self.info[k].flatten(1)) for k in ("pixels", "goal"))
        raw = self.model.get_action(self.info)
        full = self.policy.plan(self.model, z, g, self.info["action"][:, 0])
        results = {}
        for name in ALL:
            net = WindowPolicy(self.policy, name)
            plan = net.plan(self.model, z, g, self.info["action"][:, 0])
            other = audit.reconstruct(self.model, self.policy, z, g, self.info["action"][:, 0], name)
            live, delta = solve(self.model, net, self.info)
            self.assertTrue(torch.equal(live.actions, plan.actions))
            self.assertTrue(torch.equal(live.prediction, plan.prediction))
            self.assertTrue(torch.equal(plan.adjustment, delta))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(plan, other)))
            no, zero = solve(self.model, net, self.info, method="off")
            self.assertTrue(torch.equal(no.actions, raw))
            self.assertEqual(int(torch.count_nonzero(zero)), 0)
            results[name] = plan
        self.assertTrue(torch.equal(raw, results["DD"].actions))
        self.assertTrue(torch.equal(full.actions, results["RR"].actions))
        for a, b in (("DD", "DR"), ("RD", "RR")):
            x, y = [results[k].actions for k in (a, b)]
            self.assertTrue(torch.equal(x[:, :4], y[:, :4]))
            self.assertFalse(torch.equal(x[:, 4], y[:, 4]))
        self.assertFalse(torch.equal(results["RD"].actions[:, -1], raw[:, -1]))
        self.assertFalse(torch.equal(results["DR"].actions[:, -1], full.actions[:, -1]))
        for a, b in audit.EXTRA:
            self.assertTrue(torch.equal(results[a].actions[:, :4], results[b].actions[:, :4]))
            self.assertFalse(torch.equal(results[a].actions[:, 4], results[b].actions[:, 4]))

    def test_shadow_state_preserves_prefix_memory(self):
        net = WindowPolicy(self.policy, "DR")
        h = net.start(7)
        z = torch.randn(7, 12, dtype=torch.double)
        u = torch.randn(7, 4, dtype=torch.double)
        for _ in range(4):
            change, h = net.step(z, z.flip(1), u, u, h)
            self.assertEqual(int(torch.count_nonzero(change)), 0)
        self.assertFalse(torch.equal(h.h, net.initial.expand(7, -1)))
        final, _ = net.step(z, z.flip(1), u, u, h)
        reset, _ = self.policy.step(z, z.flip(1), u, u, self.policy.start(7))
        self.assertFalse(torch.equal(final, reset))

    def test_guard_twentieth_step_and_natural_survival(self):
        ref = dict(first=np.zeros((3,5,10)), first_delta=np.zeros((3,5,10)),
                   prefix=np.zeros((27,3,10)), stops=np.array([20, 25, 50]), sent=np.zeros((3,50,2)),
                   success=np.array([True, True, False]))
        other = {k:v.copy() for k,v in ref.items()}
        other["sent"][1,20] = 1
        other["stops"][1] = 21
        run.prefixes(ref, other)
        pair = audit.compare(ref, other)
        self.assertEqual((pair["changed"], pair["live"]), (1, 2))
        other["sent"][1,19] = .03
        with self.assertRaises(ValueError):
            run.prefixes(ref, other)

    def test_unknown_window(self):
        with self.assertRaises(ValueError):
            WindowPolicy(self.policy, "DDD")

    def test_fixed_horizon_precision_leaves_live_solver_unchanged(self):
        before = torch.backends.cudnn.allow_tf32
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with run.diagnostic_precision():
                self.assertFalse(torch.backends.cudnn.allow_tf32)
                raise RuntimeError("stop")
        self.assertEqual(before, torch.backends.cudnn.allow_tf32)


if __name__ == "__main__":
    unittest.main()
