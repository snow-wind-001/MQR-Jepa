"""Development-only torque offsets with no second-plan actions as input."""
import unittest

import torch

from mqr.jepa import terminal_probe as probe


class TerminalProbeTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(57233)
        self.a, self.b = torch.randn(2, 7, 7, 16, generator=rng)
        self.u = torch.randn(7, 25, 2, generator=rng)

    def test_planned_integral_and_energy(self):
        data = probe.corrections(self.a, self.b, self.u, .5)
        offsets = data["offsets"]
        self.assertLess(offsets.sum(2).abs().max(), 1.e-13)
        self.assertFalse(offsets[0].any())
        expected = torch.full((7,), .125, dtype=torch.double)
        torch.testing.assert_close(offsets[1].norm(dim=2).max(1).values, expected)
        for mode in ("swap", "sum", "line", "reverse", "negate", "right"):
            x = offsets[probe.ARMS.index(mode)]
            torch.testing.assert_close(x.square().sum((1, 2)), offsets[1].square().sum((1, 2)),
                                       rtol=0., atol=2.e-14)

    def test_private_slot_and_order_contribution(self):
        result = probe.corrections(self.a, self.b, self.u, .5)
        f = result["frames"]
        torch.testing.assert_close(f[0].mT@f[0], torch.eye(2, dtype=torch.double).expand(7, -1, -1),
                                   atol=1.e-12, rtol=0.)
        self.assertGreater((f[0]-f[1]).abs().max(), .01)
        for t in (self.a, self.b, self.u):
            t[1:] *= -7.
        other = probe.corrections(self.a, self.b, self.u, .5)
        self.assertTrue(torch.equal(result["offsets"][:, 0], other["offsets"][:, 0]))

    def test_degenerate_direction_means_no_intervention(self):
        fixed = torch.ones_like(self.a)
        data = probe.corrections(fixed, fixed, self.u, .4)
        self.assertFalse(data["offsets"][1].any())
        self.assertTrue(torch.equal(probe.apply(self.u, data["offsets"][1]), self.u))

    def test_clips_only_modified_suffix(self):
        data = probe.corrections(self.a, self.b, self.u, .5)
        revised = probe.apply(self.u, data["offsets"][1])
        self.assertTrue(torch.equal(revised[:, :15], self.u[:, :15]))
        self.assertLessEqual(revised[:, 15:].abs().max(), 1.)
        self.assertTrue(torch.equal(probe.apply(self.u, data["offsets"][0]), self.u))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            probe.corrections(self.a, self.b[:, 1:], self.u, .5)
        with self.assertRaises(ValueError):
            probe.corrections(self.a, self.b, self.u, float("nan"))
        with self.assertRaises(ValueError):
            probe.apply(self.u[:, :-1], self.u[:, -10:])


if __name__ == "__main__":
    unittest.main()
