"""Causal readout, actuator sign and bound checks for post-plan calibration."""
from __future__ import annotations

import unittest

import torch

from mqr.jepa.arrival_memory import Path
from mqr.jepa.signed_control import ARM, MEMORIES, distribute, key, proposals, similarity


class TestSignedControl(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(60611)
        self.p, self.q = (Path(self.rand(9, 16), self.rand(9, 5, 16), self.rand(9, 5, 10))
                          for _ in range(2))
        self.heads = {k: self.rand(16, 2) for k in ("main", "weak", "random_sign")}
        self.goal = self.rand(9, 16)
        self.a, self.u = self.rand(9, 25, 2), self.rand(9, 25, 2)
        self.methods = list(ARM)

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.g, dtype=torch.float64)

    def samples(self, first=None):
        return proposals(first or self.p, self.q, self.goal, self.a, self.u, self.heads, .3)

    def test_only_late_control_with_bounded_magnitude(self):
        original = self.u.clone()
        result = self.samples()
        self.assertTrue(torch.equal(original, self.u))
        for plan, cfg in zip(result["physical"], ARM.values()):
            self.assertTrue(torch.equal(plan[:, :-cfg.tail], original[:, :-cfg.tail]))
            self.assertLessEqual((plan-original).norm(dim=-1).max(), .3+1.e-14)
        self.assertTrue(torch.equal(original, result["physical"][0]))
        self.assertTrue(torch.equal(result["requested"][self.methods.index("opposite")],
                                    -result["requested"][self.methods.index("ring")]))

    def test_sign_is_retained_in_memory(self):
        first = Path(self.p.start, self.p.predicted, -self.p.issued)
        old, changed = self.samples(), self.samples(first)
        for m in ("fixed", "visual", "secant"):
            j = self.methods.index(m)
            self.assertTrue(torch.equal(old["requested"][j], changed["requested"][j]))
        for m in ("ring", "command", "sum", "fifo"):
            j = self.methods.index(m)
            self.assertFalse(torch.equal(old["requested"][j], changed["requested"][j]))

    def test_signed_similarity(self):
        for mode in MEMORIES:
            x = key(self.p, mode)
            torch.testing.assert_close(similarity(x, x), torch.ones_like(x[:, :1]))
            torch.testing.assert_close(similarity(x, -x), -torch.ones_like(x[:, :1]))
            torch.testing.assert_close(similarity(x*0, x*0), torch.zeros_like(x[:, :1]))
        with self.assertRaises(ValueError):
            distribute(self.u, self.a[:, 0], .3, 0)

    def test_same_history_error_and_locality(self):
        a = self.samples()
        previous = self.a.clone()
        previous[0] *= -1.
        b = proposals(self.p, self.q, self.goal, previous, self.u, self.heads, .3)
        self.assertTrue(torch.equal(a["physical"][:, 1:], b["physical"][:, 1:]))
        delta = (self.goal-self.q.start)@self.heads["main"]-self.u.sum(1)
        torch.testing.assert_close(a["requested"][self.methods.index("fixed")], delta)
        j = self.methods.index("ring")
        torch.testing.assert_close(a["requested"][j], delta+.5*a["scores"][:, 0:1]*a["history"])


if __name__ == "__main__":
    unittest.main()
