"""Determinism and causal controls for the 18-cell neural experiment."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import mqr_jepa_neural_live as live
from mqr.jepa import neural_factorial as f
from mqr.jepa import neural_push as original


class FactorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)
        self.x = torch.randn(51, 23)
        self.data = dict(current=self.x, future=torch.randn_like(self.x), actions=torch.randn(51, 2),
                         history=torch.arange(51) % 5 != 0)
        self.indices = torch.arange(5, 43, 2)

    def net(self, cell):
        return f.ControlledPush(torch.zeros(23), torch.ones(23), cell)

    def test_design_and_optimizer_replay(self):
        self.assertEqual(len({c.key for c in f.TREATMENTS}), 18)
        self.assertEqual(sum(len(c.deployments) for c in f.TREATMENTS), 42)
        for name, flag in (("jepa", True), ("bc", False)):
            baseline, _ = original.train(self.data, 150, name, device="cpu", steps=8)
            clone, info = f.fit(self.data, 150, f.Treatment(flag, flag, True), device="cpu", steps=8)
            self.assertEqual(baseline.fingerprint(), clone.fingerprint())
            self.assertEqual(info["trained"], clone.fingerprint())

    def test_detach_without_prediction_preserves_random_forward(self):
        for detach in (False, True):
            model = self.net(f.Treatment(False, detach, True))
            f.objective(model, self.data, self.indices).backward()
            self.assertEqual(all(p.grad is None for p in model.forward_model.parameters()), detach)
            self.assertTrue(all(p.grad is not None for p in model.encoder.parameters()))

    def test_state_only_has_no_predictor_at_deployment(self):
        for predictive in (False, True):
            model = self.net(f.Treatment(predictive, False, False, "masked"))
            f.objective(model, self.data, self.indices).backward()
            self.assertEqual(any(p.grad is not None for p in model.forward_model.parameters()), predictive)
            with patch.object(model, "increment", side_effect=AssertionError("No predictor")):
                u1, _ = model.step(self.x, torch.ones(51), None, "masked")
                u2, _ = model.step(self.x, torch.ones(51), torch.randn(51, 32), "masked")
            self.assertTrue(torch.equal(u1, u2))

    def test_difference_uses_state_as_next_reference(self):
        net = self.net(f.Treatment(True, True, True, "difference"))
        z, old = torch.randn(51, 32), torch.randn(51, 32)
        with patch.object(net, "increment", side_effect=AssertionError("No predictor")):
            r = net.control(z, old, "difference")
            self.assertTrue(torch.equal(r.error, z-old))
            self.assertTrue(torch.equal(r.forecast, z))
            self.assertEqual(net.control(z, None, "difference").error.count_nonzero(), 0)

    def test_no_previous_episode_can_enter_first_frame(self):
        ids = torch.tensor([5, 10, 15, 20])
        for q in f.TREATMENTS:
            net = self.net(q)
            copy = {k: v.clone() for k, v in self.data.items()}
            copy["current"][ids-1] = 90
            copy["actions"][ids-1] = -99
            self.assertTrue(torch.equal(f.objective(net, copy, ids), f.objective(net, self.data, ids)))


class LiveTests(unittest.TestCase):
    def test_one_committed_branch_and_only_past_outcomes(self):
        stream = [np.array([[0., 1., 0.], [1., 1., 0.], [0., 1., 0.]]) for _ in range(9)]
        bank = live.ConfirmedMemory()
        events = []

        class Plant:
            def execute(self, physical, i, sign):
                events.append((bank.step, i, sign))
                return dict(success=sign < 0, delivered=True, wall=False, contact=True, duration=1,
                            actions=np.zeros((75, 2), np.float32))

        row, _ = live.phase(Plant(), {}, stream, bank, None)
        self.assertEqual(events, [(i, i, 1 if p == "1" else -1) for i, p in enumerate(row["positive"])])
        self.assertIn("0", row["positive"])
        self.assertEqual(bank.step, 9)
        before = bank.fingerprint()
        row, _ = live.phase(Plant(), {}, stream, bank, 55)
        self.assertEqual(bank.fingerprint(), before)
        self.assertEqual(events[9:], [(9, i, -1) for i in range(9)])
        self.assertEqual(row["hits"], 9)


if __name__ == "__main__":
    unittest.main()
