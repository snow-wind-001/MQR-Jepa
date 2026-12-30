"""The decomposition must preserve terminal hits and the original denominator."""
import unittest

import numpy as np

from analysis.mqr_jepa_temporal_attribution import cross, fractions, phase


class TestTemporalAttribution(unittest.TestCase):
    def test_at_deadline_and_truncated_records(self):
        data = dict(hits=[1,1,1,0], stops=[25,26,50,50], count=3)
        np.testing.assert_array_equal(phase(data), [0,1,1,2])
        with self.assertRaises(ValueError):
            phase(dict(data, stops=[25,26,50,49]))

    def test_cross_preserves_denominators(self):
        a = np.array([0,0,1,1,2,2])
        b = np.array([1,2,0,1,1,1])
        t = cross(a,b)
        np.testing.assert_array_equal(t, [[0,1,1],[1,1,0],[0,2,0]])
        np.testing.assert_array_equal(cross(b,a), t.T)
        with self.assertRaises(ValueError):
            cross(a[1:],b)

    def test_zero_slope_and_constant_states(self):
        h = np.ones((3,5,1))
        g = np.zeros((3,5,2))
        g[0] = .25
        g[1,:2] = [[1.,1.],[-1.,-1.]]
        data = fractions(h,g)
        self.assertEqual(data["null_gradients"],1)
        np.testing.assert_array_equal(data["centered"], np.zeros(3))
        np.testing.assert_array_equal(data["constant_fraction"], [1.,0.])
        with self.assertRaises(ValueError):
            fractions(2*h,g)


if __name__ == "__main__":
    unittest.main()
