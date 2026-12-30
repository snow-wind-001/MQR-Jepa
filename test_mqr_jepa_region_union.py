import unittest

import numpy as np

from analysis import mqr_jepa_region_union as reference
from mqr.jepa import motion_regions as initial, region_masks as masks


class ComponentsTest(unittest.TestCase):
    def test_separate_parts_recover_orientation_without_bridging_gap(self):
        x = np.zeros((128,128), dtype=bool)
        x[10:22, 24:104] = True
        x[25:91, 58:70] = True
        x[101:106, 85:91] = True
        a = masks.components(x, "single")
        b = masks.components(x, "union")
        self.assertEqual(masks.moment(a)[-1], 0.)
        self.assertEqual(masks.moment(b)[-1], 1.)
        self.assertFalse(b[23,60])
        self.assertFalse(b[102,89])
        self.assertEqual(b.sum(), 12*(80+66))
        np.testing.assert_array_equal(masks.moment(a), initial.moments(x))
        np.testing.assert_allclose(masks.moment(b), reference.moments(reference.mask(x)), atol=1.e-12)

    def test_lower_bound_is_inclusive(self):
        x = np.zeros((100,100), dtype=bool)
        x[:8, :12] = True
        x[15:18, :4] = True
        self.assertEqual(masks.components(x,"union").sum(), 108)
        x[8,0] = True
        self.assertEqual(masks.components(x,"union").sum(), 97)
        self.assertFalse(masks.components(np.zeros_like(x),"union").any())

    def test_noise_and_border_match_scipy(self):
        rng = np.random.default_rng(664)
        for p in (.01,.12,.22,.5,.9):
            x = rng.random((56,76))<p
            for method in ("single","union"):
                np.testing.assert_array_equal(masks.components(x,method),reference.mask(x,method))

    def test_exact_mask_reproduction_of_both_scales(self):
        x = np.zeros((90,100,3),dtype=np.uint8)
        colors = np.asarray([[147.5,163.5,187.5], [75.5,123.5,251.5]])
        x[40:56, 25:70] = colors[0]
        x[60:84, 42:52] = colors[0]
        x[3:19, 42:51] = colors[1]
        engine = initial.Segmenter(colors)
        for group in ("single","union"):
            np.testing.assert_array_equal(masks.teacher(engine,x,group),reference.visual(x,colors,group))
        np.testing.assert_array_equal(masks.extract(engine,x[None,None],"single")[0,0],engine.extract(x))

    def test_ambiguous_rule_fails_closed(self):
        with self.assertRaises(ValueError):
            masks.components(np.zeros((8,8)), "all")


if __name__ == "__main__":
    unittest.main()
