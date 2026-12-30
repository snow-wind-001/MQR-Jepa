"""Distinguish geometric preservation, content loss and time retrieval."""
import unittest

import numpy as np

from analysis.mqr_jepa_gate_coverage import same_count
from analysis.mqr_jepa_predictor_content import (
    StateProbe, contrast, retrieval, row_metrics, spectrum, state_axes,
)


class ContentTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(8734).normal(size=(10, 8, 9))

    def test_rotation_changes_alignment_but_not_spectrum(self):
        reflection = self.x[:, :, ::-1]
        a, b = spectrum(self.x), spectrum(reflection)
        np.testing.assert_allclose(a["spectrum"], b["spectrum"], rtol=1.e-12)
        self.assertGreater(np.square(self.x-reflection).mean(), 1.)
        self.assertEqual(spectrum(self.x*0.)["rank"], 0.)
        self.assertAlmostEqual(spectrum(.1*self.x)["rank"], a["rank"])
        self.assertAlmostEqual(spectrum(.1*self.x)["rms"], .1*a["rms"])

    def test_identical_temporal_content_has_no_unique_matches(self):
        x = np.repeat(self.x[:, :1], 8, 1)
        t, b = retrieval(x, x)
        self.assertTrue(b.all())
        self.assertFalse(t.any())
        t, b = retrieval(x.transpose(1, 0, 2), x.transpose(1, 0, 2))
        self.assertFalse(b.any())
        self.assertTrue(t.all())

    def test_sources_and_time_independently_match(self):
        x = self.x
        t, b = retrieval(x, x)
        self.assertTrue(t.all() and b.all())
        self.assertFalse(retrieval(x[:, ::-1], x)[0].any())
        self.assertFalse(retrieval(x[::-1], x)[1].any())
        with self.assertRaises(ValueError):
            retrieval(x, x[:1])

    def test_identical_sequences_have_unit_cosine_and_no_error(self):
        x = self.x
        r = row_metrics(x[:, 0], x[:, 1:], x[:, 1:])
        np.testing.assert_allclose(r["cosine"], 1., atol=1.e-14)
        np.testing.assert_allclose(r["mse"], 0., atol=0.)
        np.testing.assert_allclose(r["movement"], 0., atol=0.)

    def test_angle_respects_period_and_probe_is_frozen(self):
        labels = state_axes(self.x[:, :, :7])
        changed = self.x[:, :, :7].copy()
        changed[:, :, 4] += 2*np.pi
        np.testing.assert_allclose(labels, state_axes(changed), atol=1.e-14)
        p = StateProbe.fit(labels, labels)
        raw = p.coefficients.copy()
        small = p.error(labels, labels)
        big = p.error(-labels, labels)
        self.assertGreater(big["yaw"].mean(), small["yaw"].mean())
        np.testing.assert_array_equal(p.coefficients, raw)
        self.assertLess(small["object"].mean(), .001)

    def test_shared_source_bootstrap_and_training_unit(self):
        x = np.tile(np.array([1., 2., 1.]), (3, 1))
        self.assertEqual(contrast(x)["p"], .25)
        y = np.array([[1., -1.], [-1., 1.], [0., 0.]])
        self.assertEqual(contrast(y)["interval"], [0., 0.])
        self.assertEqual(contrast(y)["p"], 1.)

    def test_exact_equal_coverage(self):
        gains = [-1, 0, 1, 1]
        mass = same_count(gains, 2)
        self.assertAlmostEqual(float(mass[0]), 2/6)
        self.assertEqual(sum(mass.values()), 1)
        self.assertEqual(same_count(gains, 0), {0: 1})
        self.assertEqual(same_count(gains, 4), {1: 1})
        with self.assertRaises(ValueError):
            same_count(gains, 5)


if __name__ == "__main__":
    unittest.main()
