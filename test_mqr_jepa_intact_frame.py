"""Deterministic offline tests of the INTACT motor frame and independent replay."""
import unittest

import numpy as np
import torch

from analysis.mqr_jepa_intact_frame import reconstruct
from mqr.jepa.intact_frame import (
    FRAME_MODES, FrameConfig, FrameFeedback, FrameState, FrameWriter, advance, feedback,
)


class TestFrame(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(52911)

    def random(self, *args):
        return torch.randn(*args, generator=self.rng, dtype=torch.float64)

    def test_orthogonal_500_writes_silence_and_opposite(self):
        q = torch.eye(19, dtype=torch.float64)[:, -3:].expand(4, -1, -1).clone()
        cfg = FrameConfig("frame_ring")
        with torch.no_grad():
            for _ in range(500):
                q = advance(q, self.random(4, 16), self.random(4, 3), cfg)
        diff = q.transpose(-1, -2) @ q - torch.eye(3)
        self.assertLess(float(diff.abs().max()), 2e-13)
        self.assertTrue(torch.equal(q, advance(q, self.random(4, 16), torch.zeros(4, 3).double(), cfg)))
        self.assertTrue(torch.equal(q, advance(q, torch.zeros(4, 16).double(), self.random(4, 3), cfg)))
        q = torch.eye(5, dtype=torch.float64)[:, :2][None]
        x = torch.tensor([[1., 0.]], dtype=torch.float64)
        y = torch.tensor([[-1., 0., 0.]], dtype=torch.float64)
        self.assertTrue(torch.equal(q, advance(q, y, x, cfg)))

    def test_half_angle_maps_the_command(self):
        q = torch.eye(6, dtype=torch.float64)[:, -2:][None]
        x, y = self.random(1, 2), self.random(1, 4)
        updated = advance(q, y, x, FrameConfig("frame_ring"))
        expected = (q @ (x/x.norm()).T)[:, :, 0] + torch.cat((y/y.norm(), x*0), dim=-1)
        torch.testing.assert_close((updated @ (x/x.norm()).T)[0, :, 0], expected[0]/expected.norm(),
                                   atol=1e-13, rtol=0.)

    def test_non_commuting_rotation_and_sum(self):
        cfg = FrameConfig("frame_ring")
        q = torch.eye(5, dtype=torch.float64)[:, -2:][None]
        x = torch.tensor([[1., 0.]], dtype=torch.float64)
        a, b = torch.eye(3, dtype=torch.float64)[:2, None]
        def write(k, m, cfg):
            return advance(advance(q, k, x, cfg), m, x, cfg)
        # Two 45 degree rotations give coefficients 1/2 and 1/sqrt(2).
        distance = float((write(a, b, cfg)-write(b, a, cfg)).norm())
        self.assertAlmostEqual(distance, 1.-1./np.sqrt(2.), places=13)
        cfg = FrameConfig("frame_sum")
        self.assertTrue(torch.equal(write(a, b, cfg), write(b, a, cfg)))

    def test_live_slot_order_full_plans_and_independent_reconstruction(self):
        for dim in (2, 5):
            mean, scale = self.random(dim), self.random(dim).abs()+.1
            z1, z2 = self.random(4, 7, 17), self.random(2, 7, 17)
            plan, nxt = self.random(4, 5, 5*dim), self.random(2, 5, 5*dim)
            z2[:, 1] = z1[[3, 1], 1]
            first_slots, live = [2, 3, 8, 9], [9, 3]
            for mode in FRAME_MODES:
                with self.subTest(mode=mode, dim=dim):
                    f = FrameFeedback(FrameConfig(mode), mean, scale)
                    def run(slots, z, issued):
                        log = {"forecast_bytes": 0}
                        f.begin(z[:, 0], z[:, 1], 5, slots)
                        for i in range(5):
                            f.write(z[:, i+2], issued[:, i])
                        return f.finish(issued, slots, log), log
                    one, log1 = run(first_slots, z1, plan)
                    self.assertIs(one, plan)
                    self.assertNotIn("frame_correction", log1)
                    two, log2 = run(live, z2, nxt)
                    self.assertEqual(log1["frame_writer_bytes"], 2*log2["frame_writer_bytes"])
                    self.assertEqual(log1["frame_state_bytes"], 2*log2["frame_state_bytes"])
                    self.assertTrue(f.closed)
                    self.assertIsNone(f.prior)
                    self.assertLess(log2.get("max_gram_error", 0.), 2e-13)
                    a, b, c = [f.raw(p).numpy() for p in (plan, nxt, two)]
                    self.assertTrue(np.array_equal(b[:, :, f.axes:], c[:, :, f.axes:]))
                    for j, k in enumerate([3, 1]):
                        ref = reconstruct(z1[k].numpy(), z2[j].numpy(), a[k, :, :f.axes],
                                          b[j, :, :f.axes], vars(f.config))
                        for key in ("secant_coefficient", "frame_visible_norm", "corrected_gap",
                                    "frame_correction"):
                            np.testing.assert_allclose(ref[key], log2[key][j], atol=1e-12, rtol=0)
                        np.testing.assert_allclose(ref["corrected_plan"], c[j, :, :f.axes], atol=1e-12, rtol=0)
                    with self.assertRaises(ValueError):
                        f.begin(z2[:, 0], z2[:, 1], 5, live)

    def test_zero_gain_and_dead_slots(self):
        f = FrameFeedback(FrameConfig("frame_ring", gain=0), [0., 0.], [1., 2.])
        x, y = self.random(2, 16), self.random(2, 16)
        plan = self.random(2, 5, 10)
        for turn in range(2):
            if turn:
                with self.assertRaises(ValueError):
                    f.begin(x, y, 5, [2, 7])
            f.begin(x, y, 5, [2, 6])
            for j in range(5):
                f.write(self.random(2, 16), plan[:, j])
            log = {"forecast_bytes": 0}
            self.assertTrue(torch.equal(f.finish(plan, [2, 6], log), plan))
            self.assertEqual(log.get("online_updates", 0), 0)

    def test_secant_extrapolation_and_trust_radius(self):
        q = torch.eye(6, dtype=torch.float64)[:, :2][None]
        x = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64)
        d = torch.ones(1, 1, dtype=torch.float64)
        # First planned displacement is +1. Real movement is +2. The
        # unmodified second plan reaches its goal in imagination.
        f = FrameState(0*x, x, x, d, q)
        s = FrameState(2*x, 10*x, 10*x, 8*d, q)
        delta, along, _, _ = feedback(f, s, FrameConfig("frame_ring", max_relative=.01))
        self.assertEqual(along.item(), 1.)
        self.assertAlmostEqual(float(delta.norm()), .01)
        self.assertLess(delta[0, 0], 0.)
        no, *_ = feedback(f, s, FrameConfig("frame_no_feedback"))
        self.assertEqual(float(no.norm()), 0.)
        f.end = f.start
        delta, along, _, _ = feedback(f, s, FrameConfig("frame_ring"))
        self.assertEqual(along.item(), 0.)
        self.assertEqual(float(delta.norm()), 0.)

    def test_invalid_config_and_partial_writes(self):
        for kw in ({"gain": np.nan}, {"step": 0.}, {"max_relative": -1.}, {"secant_limit": 2.}):
            with self.assertRaises(ValueError):
                FrameConfig("frame_ring", **kw)
        cfg = FrameConfig("frame_swap")
        with self.assertRaises(ValueError):
            FrameFeedback(cfg, [1., 0.], [0., 1.])
        writer = FrameWriter(self.random(2, 4), self.random(2, 4), 2, cfg)
        with self.assertRaises(ValueError):
            writer.seal()
        with self.assertRaises(ValueError):
            writer.write(self.random(2, 4), self.random(2, 5, 3))


if __name__ == "__main__":
    unittest.main()
