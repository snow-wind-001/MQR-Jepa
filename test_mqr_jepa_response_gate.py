"""Slot isolation and the affine uncertainty bound for second-solve decisions."""
import unittest

import numpy as np
import torch

from analysis.mqr_jepa_response_gate import bounds
from analysis.mqr_jepa_revision_evidence import distribution, select
from mqr.jepa.response_gate import evidence


class ResponseGateTest(unittest.TestCase):
    def test_endpoints_bound_the_segment(self):
        generator = torch.Generator().manual_seed(313)
        r, e, v = [torch.randn(40, 11, dtype=torch.float64, generator=generator) for _ in range(3)]
        result = evidence(r, e, v)
        lower = result.gain-result.uncertainty
        endpoints = bounds(r.numpy(), e.numpy(), v.numpy())
        np.testing.assert_allclose(lower.numpy(), np.minimum(*endpoints), rtol=1.e-12, atol=1.e-12)
        for alpha in (-1., -.2, 0., .97, 1.):
            d = e+alpha*r
            exact = .5*(d.square()-(d+v).square()).sum(1)
            self.assertTrue(torch.all(exact >= lower-1.e-12))

    def test_direction_not_total_error_and_strict_boundary(self):
        e = torch.tensor([[1., 0.]]*4)
        v = torch.tensor([[-1., 0.]]*3+[[0., 0.]])
        r = torch.tensor([[0., 9.], [9., 0.], [.5, 0.], [0., 0.]])
        result = evidence(r, e, v)
        self.assertEqual(result.accept.tolist(), [True, False, False, False])
        self.assertTrue(torch.equal(result.accept, evidence(-r, e, v).accept))
        self.assertEqual(evidence(r[:1], e[:1], v[:1]).gain.item(), .5)

    def test_invalid_inputs(self):
        x = torch.ones(2, 6)
        for wrong in (x[:1], x.int(), x[..., None], x*float("nan")):
            with self.assertRaises(ValueError):
                evidence(x, wrong, x)

    def test_identical_prefix_only(self):
        x = dict(hits=np.array([True, False]), stops=np.array([4, 50]), sent=np.zeros((2, 50, 2)))
        y = dict(hits=np.array([True, True]), stops=np.array([4, 37]), sent=x["sent"].copy())
        y["sent"][1, 25:37] = 2.
        mask = np.array([False, True])
        self.assertTrue(select(x, y, mask)["hits"].all())
        y["sent"][1, 24] = 1.
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            select(x, y, mask)

    def test_random_fixed_coverage(self):
        data = [dict(effects=np.array([1, -1, 1]), allowed=2),
                dict(effects=np.zeros(0), allowed=0)]
        result = distribution(data, 2)
        self.assertAlmostEqual(result["upper_tail"], 1./3.)
        self.assertAlmostEqual(result["mean"], 2./3.)


if __name__ == "__main__":
    unittest.main()
