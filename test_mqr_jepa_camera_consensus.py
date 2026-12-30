"""Slot isolation, abstention, intervention and shared-evidence tests."""
import math
import unittest

import torch

from mqr.jepa import camera_consensus as routing


def phase(degrees, radius=1.):
    t = torch.deg2rad(torch.tensor(degrees, dtype=torch.double))
    return radius*torch.stack((torch.cos(t), torch.sin(t)), -1)


class CameraPair(unittest.TestCase):
    def setUp(self):
        self.angles = torch.deg2rad(torch.tensor([0., 15., -18.], dtype=torch.double))
        self.p = phase([17., -19., 0., 13., -10., 21., 45., 16.])
        self.q = phase([13., -15., 1., 6., -14., 19., 44., 17.])
        self.q[-1] *= .49
        self.signals = torch.stack((self.p, self.q))
        self.baseline = torch.tensor([1, 2, 0, 1, 2, 1, 0, 1])
        self.gap = torch.arange(8, dtype=torch.double) / 25.
        self.symmetric = torch.zeros_like(self.gap)

    def trial(self, active=1):
        return routing.routes(self.angles, active, self.signals, self.gap, self.baseline, self.symmetric)

    def test_agreement_and_excitation(self):
        self.assertEqual(routing.choose(self.angles, self.signals).tolist(),
                         [1, 2, 0, -1, -1, -1, -1, -1])
        self.assertEqual(routing.choose(self.angles, self.signals[:1]).tolist(),
                         [1, 2, 0, 1, -1, -1, -1, 1])

    def test_refusal_and_dormant_substitution(self):
        result = self.trial()
        ca = dict(zip(routing.ARMS[1:], result["radians"]))
        self.assertEqual(ca["consensus"][0], self.angles[1])
        self.assertEqual(ca["consensus"][1], self.angles[2])
        self.assertEqual(ca["clear"][1], 0.)
        self.assertEqual(ca["clear"][0], self.angles[1])
        self.assertEqual(ca["replace"][1], ca["instant"][1])
        self.assertTrue(torch.equal(ca["consensus"][3:], ca["instant"][3:]))
        self.assertTrue(torch.equal(ca["replace"][2:], ca["consensus"][2:]))
        self.assertTrue(torch.equal(ca["only_zero"], torch.where(
            result["slots"][1] == 0, 0., ca["instant"])))

    def test_spacing_is_learned_from_slots(self):
        with_two = self.angles[:2].clone()
        self.assertEqual(int(routing.choose(with_two, phase([[11.]]))), 1)
        with_two[1] = math.radians(10.)
        self.assertEqual(int(routing.choose(with_two, phase([[6.]]))), -1)
        self.assertEqual(int(routing.choose(with_two[:1], phase([[4.]]))), 0)
        self.assertEqual(int(routing.choose(with_two[:1], phase([[6.]]))), -1)

    def test_peers_cannot_select_a_slot(self):
        base = self.trial()
        self.signals[:, 2:] *= -.1
        self.gap[2:] *= 20.
        other = self.trial()
        for field in base:
            self.assertTrue(torch.equal(base[field][:, :2], other[field][:, :2]))

    def test_exclusive_cone_and_invalid_inputs(self):
        for x in (torch.tensor([0., 0.], dtype=torch.double), self.angles.flip(0)):
            with self.assertRaises(ValueError):
                routing.choose(x, self.signals)
        with self.assertRaises(ValueError):
            routing.choose(self.angles, self.signals, .5)
        self.signals[0, 0, 1] = float("nan")
        with self.assertRaises(ValueError):
            routing.choose(self.angles, self.signals)

    def test_common_observation_cancels_in_difference_only(self):
        torch.manual_seed(55317)
        y, z, p = torch.randn(3, 6, 12, dtype=torch.double)
        w, a = torch.randn(12, 2, dtype=torch.double), torch.randn(6, 2, dtype=torch.double)
        for measured in (y, y+4.):
            predicted = a + (measured-p)@w
            direct = (measured-z)@w
            torch.testing.assert_close(predicted-direct, a-(p-z)@w, rtol=0., atol=2.e-14)


if __name__ == "__main__":
    unittest.main()
