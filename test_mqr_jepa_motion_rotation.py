"""Numerical and causal invariants of the start-anchored rotation readout."""
import math
import unittest

import torch

from mqr.jepa import motion_rotation as motion


class MotionReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(511)
        self.eye = torch.eye(8, dtype=torch.float64)
        self.z = torch.randn(7, 8, dtype=torch.float64)
        self.x = torch.randn(7, 5, 8, dtype=torch.float64)
        self.y = torch.randn_like(self.x)
        self.mask = torch.arange(5)[None] < torch.tensor([5, 3, 2, 4, 5, 0, 1])[:, None]

    def test_known_plane_and_opposite_orientation(self):
        for angle in (.73, -.23, 2.4):
            c, s = math.cos(angle), math.sin(angle)
            r = self.eye.clone()
            r[:2, :2] = torch.tensor([[c, -s], [s, c]], dtype=r.dtype)
            basis = motion.Planes.from_cross(r)
            self.assertEqual(basis.required(), 1)
            for q in (basis.matrix(r), motion.procrustes(r)):
                torch.testing.assert_close(q, r, rtol=1.e-12, atol=1.e-12)
                self.assertLess(float(((self.x@r)-(self.x@q)).abs().max()), 1.e-12)
                self.assertAlmostEqual(float(q.det()), 1.)

    def test_prior_and_no_data_preserve_identity(self):
        fit = motion.MotionReadout(8, "cpu")
        for mask in (torch.zeros_like(self.mask), self.mask):
            fit.observe(self.z, self.z[:, None].expand_as(self.x), self.y, mask)
            matrices, counts = fit.matrices()
            self.assertEqual(list(matrices), list(motion.NAMES))
            self.assertTrue(all(torch.equal(t, self.eye) for t in matrices.values()))
            self.assertFalse(any(counts.values()))
        self.assertAlmostEqual(float(motion.procrustes(self.eye.index_select(0, torch.tensor(
            [1, 0, 2, 3, 4, 5, 6, 7]))).det()), 1.)

    def test_prefix_reversal_does_not_mix_or_read_unreached_rows(self):
        fit = motion.MotionReadout(8, "cpu")
        x, y = self.x.clone(), self.y.clone()
        x[~self.mask] = y[~self.mask] = float("nan")
        fit.observe(self.z, x, y, self.mask)
        expected = torch.zeros_like(fit.stats)
        for z, p, q, count in zip(self.z, self.x, self.y, self.mask.sum(1)):
            u, v = p[:count]-z, q[:count]-z
            for j in range(2):
                expected[j] += torch.stack((u.T@u, u.T@v, u.T@v.flip(0)))
                u = u.diff(dim=0, prepend=torch.zeros_like(u[:1]))
                v = v.diff(dim=0, prepend=torch.zeros_like(v[:1]))
        torch.testing.assert_close(fit.stats, expected, rtol=1.e-13, atol=1.e-13)
        self.assertEqual(fit.count, int(self.mask.sum()))

    def test_read_is_pure_and_batch_partition_invariant(self):
        fit = motion.MotionReadout(8, "cpu")
        other = motion.MotionReadout(8, "cpu")
        for i in range(len(self.x)):
            other.observe(self.z[i:i+1], self.x[i:i+1], self.y[i:i+1], self.mask[i:i+1])
        fit.observe(self.z, self.x, self.y, self.mask)
        start = fit.stats.clone()
        maps, counts = fit.matrices()
        self.assertTrue(torch.equal(start, fit.stats))
        other_maps, other_counts = other.matrices()
        self.assertEqual(counts, other_counts)
        for name in maps:
            torch.testing.assert_close(maps[name], other_maps[name], atol=1.e-12, rtol=1.e-12)
        for name in motion.ROTATIONS:
            w = maps[name]
            self.assertAlmostEqual(float(w.det()), 1.)
            pts = torch.cat((self.z[:, None], self.x), dim=1)
            new = motion.transform(self.z, pts, w)
            torch.testing.assert_close(new[:, 0], self.z, atol=0., rtol=0.)
            torch.testing.assert_close(torch.cdist(new, new), torch.cdist(pts, pts), atol=1.e-12, rtol=1.e-12)

    def test_best_planes_and_ties(self):
        a = torch.tensor([[0., -1.], [1., 0.]], dtype=torch.float64)
        cross = torch.block_diag(a, a, a*.2, a*.01)
        modes = motion.Planes.from_cross(cross)
        self.assertEqual(modes.required(.25), 2)
        self.assertEqual(modes.required(.95), 2)
        self.assertEqual(modes.required(1.), 4)
        for n in range(5):
            objective = float((modes.matrix(cross, n)*cross).sum())
            self.assertAlmostEqual(objective, 2*sum([1., 1., .2, .01][:n]))
        with self.assertRaises(ValueError):
            modes.required(0.)

    def test_invalid_update_is_atomic(self):
        fit = motion.MotionReadout(8, "cpu")
        for bad in (self.mask.roll(1, 1), self.mask.int(), ~self.mask):
            with self.assertRaises(ValueError):
                fit.observe(self.z, self.x, self.y, bad)
        self.y[0, 2] = float("inf")
        with self.assertRaises(ValueError):
            fit.observe(self.z, self.x, self.y, self.mask)
        self.assertFalse(fit.stats.any())
        self.assertEqual(fit.count, 0)


if __name__ == "__main__":
    unittest.main()
