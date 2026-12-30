"""Distinguish transition hypotheses, applied commands and terminal observations."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis import mqr_jepa_delay_actions as actions
from analysis import mqr_jepa_delay_factual as factual
from analysis.mqr_jepa_delay_strict import strict_view
from mqr.jepa.neural_push import NeuralPush, mirror, motor


class TestFactualDelay(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(68024)
        rng = np.random.default_rng(68024)
        k = factual.exp.T
        self.data = {
            "duration": np.array([1, 4, 8, k], dtype=np.uint8),
            "states": rng.normal(size=(4, k+1, 23)).astype("f"),
            "estimate": np.zeros((4, k), np.int64),
            "actions": rng.normal(size=(4, k, 2)).astype("f"),
            "applied": np.zeros((4, k, 2), np.float32),
        }
        self.signs = np.array([1., -1., -1., 1.], dtype="f")
        self.net = NeuralPush(torch.zeros(23), torch.ones(23)).requires_grad_(False).eval()

    def test_all_and_only_issued_actions_that_reach_the_actuator(self):
        d = self.data["duration"].astype(np.int64)
        for lag in factual.exp.LAGS:
            strict = strict_view(self.data, lag)
            i, t = actions.inputs(strict, self.signs, lag)[:2]
            self.assertEqual(list(zip(i, t)), [(r, j) for r, n in enumerate(d) for j in range(n-lag)])
            self.assertLess(int((t+lag-d[i]).max()), 0)
            np.testing.assert_array_equal(self.data["duration"], d)
        for invalid in (-1, 6):
            with self.assertRaises(ValueError):
                strict_view(self.data, invalid)
        with self.assertRaises(ValueError):
            strict_view({**self.data, "duration": np.array([0])}, 1)

    def test_inputs_are_pre_command_and_do_not_use_terminal_state(self):
        d = strict_view(self.data, 3)
        rows, t, _, x, pre, h, _, _ = actions.inputs(d, self.signs, 3)
        for j, (i, step) in enumerate(zip(rows, t)):
            pos = np.arange(step-5, step)
            expected = d["actions"][i, pos.clip(min=0)].copy()
            expected[pos < 0] = 0
            expected[:, 1] *= self.signs[i]
            np.testing.assert_array_equal(h[j], expected)
        d["states"][3, 6:] += 10
        d["actions"][3, 5:] -= 10
        changed = actions.inputs(d, self.signs, 3)
        for a, b in zip((x, pre, h), changed[3:6]):
            self.assertTrue(torch.equal(a[t <= 5], b[t <= 5]))

    def test_lag_hypothesis_and_applied_command_diverge_only_during_start(self):
        lag = 4
        d = self.data
        d["estimate"][:] = np.minimum(lag, np.arange(factual.exp.T))
        d["applied"][:, lag:] = d["actions"][:, :-lag]
        i, t = np.where(factual.active(d["duration"]))
        s = torch.from_numpy(self.signs[i])
        x, nxt = [self.net.encode(mirror(torch.from_numpy(d["states"][i, t+j]), s)) for j in (0, 1)]
        u = motor(torch.from_numpy(d["actions"][i, (t-lag).clip(min=0)]), s)
        d["error"] = np.zeros_like(d["estimate"], dtype=np.float32)
        d["error"][i, t] = (nxt-(x + self.net.increment(x, u))).square().mean(1)
        rows = factual.one_step(d, self.signs, self.net, lag)
        self.assertEqual(rows["start"]["different"], int((t < lag).sum()))
        self.assertNotEqual(rows["start"]["forecast_sse"], rows["start"]["applied_sse"])
        self.assertEqual(rows["moving"]["different"], 0)
        self.assertEqual(rows["moving"]["forecast_sse"], rows["moving"]["applied_sse"])
        d["error"][1, 1] += 1.
        with self.assertRaisesRegex(ValueError, "Recorded hypothesis"):
            factual.one_step(d, self.signs, self.net, lag)


if __name__ == "__main__":
    unittest.main()
