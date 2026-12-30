"""Deterministic offline checks for fixed view maps and content diagnostics."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.mqr_jepa_reacher_views import metrics
from mqr.jepa.view_memory import apply_bias, bias_field, half_alignment, view_maps


class TestViewMemory(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(329)
        self.a, self.b, self.query = rng.normal(size=(3, 12, 13))

    def test_pixels_do_not_wrap_or_use_query_statistics(self):
        x = np.full((3, 5, 7, 3), 20, dtype=np.uint8)
        y = np.full_like(x, 4)
        x[-1, 1] = 225
        query = np.array([0, 100, 254], dtype=np.uint8)[None, None, None, :].repeat(5, 1).repeat(7, 2)
        for spatial in (True, False):
            with self.subTest(spatial=spatial):
                field = bias_field(x, y, spatial=spatial)
                positive = apply_bias(query, field)
                negative = apply_bias(query, -field)
                np.testing.assert_array_equal(positive[0, 0, 0], [16, 116, 255])
                np.testing.assert_array_equal(negative[0, 0, 0], [0, 84, 238])
                np.testing.assert_array_equal(positive, apply_bias(np.vstack([query, y]), field)[:1])
                np.testing.assert_array_equal(query[0, 0, 0], [0, 100, 254])

    def test_right_turn_is_half_the_target_angle(self):
        e, f, g = np.eye(3, dtype=np.float32)
        q, s = half_alignment(7*e, 2*f)
        np.testing.assert_allclose(e @ q, (e.astype(float)+f)/np.sqrt(2), atol=1.e-14)
        np.testing.assert_array_equal(g @ q, g)
        np.testing.assert_allclose(e @ q @ q, f, atol=1.e-14)
        np.testing.assert_allclose((np.eye(3)-s/2) @ q, np.eye(3)+s/2, atol=1.e-14)
        np.testing.assert_array_equal(s, -s.T)

    def test_silent_or_collinear_pairs_are_neutral(self):
        for x in (np.zeros(13), self.a[0], -self.a[0]):
            q, s = half_alignment(x, self.a[0])
            np.testing.assert_array_equal(q, np.eye(13))
            np.testing.assert_array_equal(s, 0.)

    def test_support_changes_orientation_and_preserves_out_of_sample_geometry(self):
        maps = view_maps(self.a, self.b)
        self.assertGreater(np.linalg.norm(maps["rotation"].rotation-maps["reverse"].rotation), .1)
        self.assertGreater(np.linalg.norm(maps["rotation"].rotation-maps["sum"].rotation), .1)
        for m in maps.values():
            self.assertAlmostEqual(np.linalg.det(m.rotation), 1., places=12)
            y = m.apply(self.query)
            z = m.apply(self.query[:1])
            np.testing.assert_allclose(z, y[:1], atol=1.e-14)
            np.testing.assert_allclose(m.apply(self.b).mean(0), self.a.mean(0), atol=1.e-14)
            ye, xe = y-y[0], self.query-self.query[0]
            np.testing.assert_allclose(ye @ ye.T, xe @ xe.T, atol=1.e-12)

    def test_pure_translation_works_without_rotating(self):
        x = self.b+3.
        for m in view_maps(x, self.b).values():
            np.testing.assert_allclose(m.apply(self.query), self.query+3., atol=1.e-13)
            np.testing.assert_array_equal(m.rotation, np.eye(13))

    def test_equal_rank_can_hide_bad_cross_view_retrieval_and_ties(self):
        p = metrics(self.a, self.a, self.b)
        q = metrics(self.a, self.a[::-1], self.b)
        self.assertEqual(p["strict_top1"], len(self.a))
        self.assertEqual(q["strict_top1"], 0)
        self.assertAlmostEqual(p["spectrum"]["rank"], q["spectrum"]["rank"])
        self.assertAlmostEqual(p["movement_cosine"], 1.)
        self.assertEqual(metrics(np.zeros_like(self.a), self.a, self.b)["strict_top1"], 0)

    def test_invalid_samples_fail(self):
        with self.assertRaises(ValueError):
            view_maps(self.a, self.query[:2])
        with self.assertRaises(ValueError):
            bias_field(self.a, self.b)
        with self.assertRaises(ValueError):
            half_alignment(self.a[0], np.full(13, np.nan))


if __name__ == "__main__":
    unittest.main()
