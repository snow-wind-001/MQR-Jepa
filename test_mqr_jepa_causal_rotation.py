"""Tests for an online isometry of a JEPA trajectory, including true degeneracies."""
import unittest

import torch

from mqr.jepa import causal_rotation as cr


class RotationTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(40913)
        self.x, self.y = torch.randn(2, 11, 5, 17, generator=rng, dtype=torch.double)

    def test_geometry_and_all_previous_reads_are_locked(self):
        r = cr.CausalRotation()
        out = []
        for j in range(5):
            out.append(r.step(self.x[:, j], self.y[:, j]))
            for k in range(j+1):
                torch.testing.assert_close(r.apply(self.x[:, k]), out[k], rtol=0., atol=2.e-13)
        got = torch.stack(out, 1)
        self.assertEqual(r.nbytes, self.x.numel()*16)
        torch.testing.assert_close(got@got.mT, self.x@self.x.mT, rtol=0., atol=1.e-12)
        basis = torch.eye(17, dtype=self.x.dtype).expand(11, -1, -1)
        m = torch.stack([r.apply(e) for e in basis.unbind(1)], 1)
        torch.testing.assert_close(m@m.mT, basis, rtol=0., atol=2.e-13)
        torch.testing.assert_close(torch.linalg.det(m), torch.ones_like(m[:, 0, 0]), rtol=0., atol=2.e-13)

    def test_greedy_solution_matches_independent_qr(self):
        r = cr.CausalRotation()
        got = torch.stack([r.step(x, y) for x, y in zip(self.x.unbind(1), self.y.unbind(1), strict=True)], 1)

        def factor(x):
            q, u = torch.linalg.qr(x.mT)
            sign = u.diagonal(dim1=1, dim2=2).sign()
            return q*sign[:, None, :], u*sign[:, :, None]

        expected = (factor(self.y)[0]@factor(self.x)[1]).mT
        torch.testing.assert_close(got, expected, rtol=0., atol=2.e-13)

    def test_zero_repeated_and_antipodal_inputs(self):
        r = cr.CausalRotation()
        x = self.x[:, 0]
        y = self.y[:, 0]
        z = torch.zeros_like(x)
        self.assertTrue(torch.equal(r.step(z, y), z))
        a = r.step(x, -x)
        b = r.step(x, y)
        c = r.step(-2.*x, z)
        torch.testing.assert_close(a, x)
        torch.testing.assert_close(b, a)
        torch.testing.assert_close(c, -2.*a)
        self.assertTrue(torch.isfinite(r.step(y, x)).all())

    def test_order_can_change_the_final_transform(self):
        def transform(order):
            r = cr.CausalRotation()
            for j in order:
                r.step(self.x[:, j], self.y[:, j])
            return r.apply(self.x[:, -1])

        self.assertGreater((transform((0, 1, 2))-transform((0, 2, 1))).norm().item(), .01)

    def test_near_antipodal_plane_does_not_amplify_roundoff(self):
        s = 1.05e-8
        x = torch.tensor([[1., 0., 0.]], dtype=torch.double)
        y = torch.tensor([[-1.+s, (2.*s-s*s)**.5, 0.]], dtype=torch.double)
        r = cr.CausalRotation()
        got = r.step(x, y)
        v = r.apply(x.roll(1, 1))
        self.assertLess(abs(v.norm().item()-1.), 1.e-14)
        self.assertLess(abs(cr.dot(v, got).item()), 1.e-14)
        self.assertLess((got-y).norm().item(), 1.e-10)

    def test_unseen_suffix_and_peers_do_not_matter(self):
        sources = tuple(sorted(set(k for k, _ in cr.READOUTS.values()) | set(cr.REFERENCES)))
        p = self.y[:, :, None, :].expand(-1, -1, len(sources), -1).clone()
        p[:, :, sources.index("frozen")] = self.x
        initial = torch.zeros_like(self.x[:, 0])
        base, used = cr.sequence(initial, p, sources)
        self.assertEqual(used, self.x.numel()*16)
        p[:, 3:] *= -1.
        p[1:] += 2.
        changed, _ = cr.sequence(initial, p, sources)
        self.assertTrue(torch.equal(changed[0, :3], base[0, :3]))

    def test_preserving_length_alone_does_not_preserve_inner_products(self):
        x = self.x.reshape(-1, 17)
        y = self.y.reshape(-1, 17)
        r = cr.rescale(x, y)
        torch.testing.assert_close(r.norm(dim=1), x.norm(dim=1))
        self.assertGreater((r@r.T-x@x.T).abs().max().item(), .1)

    def test_independent_replay_counts_degeneracies_and_truncation(self):
        from analysis.mqr_jepa_causal_rotation import ordered

        self.x[0, 1] = self.x[0, 0]
        self.y[1, 0] *= 0.
        self.y[2, 0] = -self.x[2, 0]
        for depth in (1, 2, 5):
            r = cr.CausalRotation(depth)
            got = torch.stack([r.step(x, y) for x, y in zip(self.x.unbind(1), self.y.unbind(1), strict=True)], 1)
            for i, (x, y) in enumerate(zip(self.x, self.y, strict=True)):
                expected, counts, _ = ordered(x.numpy(), y.numpy(), depth)
                torch.testing.assert_close(got[i], torch.as_tensor(expected), atol=1.e-11, rtol=0.)
                if i < 3:
                    self.assertEqual(counts[i], 1)

    def test_invalid_inputs_do_not_advance_state(self):
        r = cr.CausalRotation()
        with self.assertRaises(ValueError):
            r.step(self.x[:, 0], self.x[:, 0]*float("nan"))
        with self.assertRaises(ValueError):
            r.step(self.x[:, 0], self.x[:, 0, :-1])
        self.assertEqual(r.steps, 0)
        for j in range(5):
            r.step(self.x[:, j], self.y[:, j])
        with self.assertRaises(ValueError):
            r.step(self.x[:, 0], self.y[:, 0])


if __name__ == "__main__":
    unittest.main()
