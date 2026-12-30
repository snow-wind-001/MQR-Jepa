"""Match compact live memory to the offline development calculation, including counterfactual controls."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from mqr.jepa.arrival_memory import Path
from mqr.jepa.signed_control import proposals
from mqr.jepa.signed_live import CONTROLS, encode_tail, physical_commands, remember, revise


class TestSignedLive(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(57721)
        self.stats = np.array([[-.0077, .0068], [.2083, .2068]])
        self.a = Path(self.rand(9, 21), self.rand(9, 5, 21), self.rand(9, 5, 10))
        self.b = Path(self.rand(4, 21), self.rand(4, 5, 21), self.rand(4, 5, 10))
        self.slots = [0, 3, 5, 8]
        self.u, self.v = (torch.from_numpy(physical_commands(p.issued.numpy(), self.stats))
                          for p in (self.a, self.b))
        self.goal = self.rand(4, 21)
        self.w = {"main": self.rand(21, 2).double(), "random_sign": self.rand(21, 2).double()}

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.g)

    def test_compact_readout_exactly_matches_full_recomputation(self):
        first = Path(self.a.start[self.slots], self.a.predicted[self.slots], self.a.issued[self.slots])
        arms = {name: cfg for name, cfg in CONTROLS.items() if cfg.mode != "mirror"}
        full = proposals(first, self.b, self.goal, self.u[self.slots], self.v, self.w, .21, arms)
        for j, cfg in enumerate(arms.values()):
            prior = remember(self.a, self.u, cfg)
            if prior is not None:
                prior = prior.select(self.slots)
            physical, log = revise(self.b, self.goal, self.v, self.w[cfg.mapping], .21, cfg, prior)
            self.assertTrue(torch.equal(physical, full["physical"][j]))
            self.assertEqual(log["requested"], full["requested"][j].tolist())
            self.assertEqual(log["calibrated_slots"], 4 if prior is not None else 0)

    def test_reflection_flips_only_history_command_subspace(self):
        ring = remember(self.a, self.u, CONTROLS["signed_ring"])
        mirror = remember(self.a, self.u, CONTROLS["signed_mirror"])
        negated = Path(self.a.start, self.a.predicted, -self.a.issued)
        expected = remember(negated, self.u, CONTROLS["signed_ring"])
        self.assertTrue(torch.equal(mirror.match, expected.match))
        self.assertTrue(torch.equal(mirror.total, ring.total))
        self.assertTrue(torch.equal(mirror.origin, ring.origin))
        self.assertTrue(torch.equal(mirror.match[:, :21], ring.match[:, :21]))
        self.assertFalse(torch.equal(mirror.match, ring.match))
        self.assertTrue(torch.equal(mirror.match.norm(dim=1), ring.match.norm(dim=1)))
        for bad in ([], [2, 0], [1, 1], [0, 9], [-1, 0]):
            with self.assertRaises(ValueError):
                mirror.select(bad)

    def test_physical_roundtrip_retains_exact_prefix(self):
        from sklearn.preprocessing import StandardScaler

        rng = np.random.default_rng(222)
        scaler = StandardScaler().fit(rng.normal(size=(100, 2))*.2+.05)
        stats = np.stack((scaler.mean_, scaler.scale_))
        original = self.b.issued.numpy()
        values = physical_commands(original, stats)
        np.testing.assert_array_equal(values, scaler.inverse_transform(original.reshape(-1, 2)).reshape(values.shape))
        same, error = encode_tail(original, values, stats, 15)
        self.assertEqual(error, 0.)
        np.testing.assert_array_equal(original, same)
        values[:, -15:] *= 1.15
        altered, error = encode_tail(original, values, stats, 15)
        np.testing.assert_array_equal(original[:, :2], altered[:, :2])
        self.assertLess(error, 1.e-6)
        with self.assertRaises(ValueError):
            encode_tail(original, values, stats, 5)

    def test_require_matching_history(self):
        with self.assertRaises(ValueError):
            revise(self.b, self.goal, self.v, self.w["main"], .2, CONTROLS["signed_ring"], None)
        first = remember(self.a, self.u, CONTROLS["signed_ring"])
        with self.assertRaises(ValueError):
            revise(self.b, self.goal, self.v, self.w["main"], .2, CONTROLS["signed_fixed"], first)


if __name__ == "__main__":
    unittest.main()
