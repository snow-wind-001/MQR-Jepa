"""CPU contracts for radius-limited reuse of frozen action skills."""
import math
import unittest

import numpy as np

from mqr.jepa.action_skill import BASE, Head
from mqr.jepa.local_skill import LocalLibrary


STATIC = Head("static", (.1, .7, -.1, .25))
PHASE = Head("phase", (.05, .5, .2, .7, .3, .4, .6, -.23))


class LocalLibraryTests(unittest.TestCase):
    def test_means_and_farthest_support_radius_are_snapshot_local(self):
        ref = np.array([[-1., -2.], [1., 2.]])
        src = LocalLibrary.from_reference(ref)
        before = src.pack()
        self.assertEqual(src.keys, ((0., 0.),))
        self.assertEqual(src.heads, (BASE,))
        self.assertEqual(src.radii, (0.,))
        x = np.array([[8., 4.], [14., 12.], [11., 8.]])
        updated = src.extend(x, STATIC)
        ref[:] = x[:] = 100.
        self.assertEqual(src.pack(), before)
        self.assertEqual(updated.keys, ((0., 0.), (11., 8.)))
        self.assertEqual(updated.radii, (0., 5.))
        self.assertEqual(updated.heads, (BASE, STATIC))
        np.testing.assert_array_equal(src.route(np.array([[11., 8.]])), [0])
        np.testing.assert_array_equal(updated.route(np.array([[11., 8.]])), [1])

    def test_closed_euclidean_radius_and_fallback(self):
        bank = LocalLibrary(((0., 0.), (10., 0.)), (BASE, STATIC), (0., 5.))
        q = np.array([[10., 0.], [13., 4.], [15., 0.], [np.nextafter(15., np.inf), 0.],
                      [14., 4.], [100., 0.], [-100., 0.]])
        np.testing.assert_array_equal(bank.route(q), [1, 1, 1, 0, 0, 0, 0])

    def test_filter_by_radius_before_nearest_and_keep_earlier_ties(self):
        bank = LocalLibrary(((0.,), (10.,), (14.,)), (BASE, STATIC, PHASE), (0., 2., 7.))
        # At 7.5 the closest learned key (10) is unavailable but 14 is valid.
        # At 12 both learned keys apply and the first wins.
        np.testing.assert_array_equal(bank.route(np.array([[7.5], [12.], [13.], [7.]])),
                                      [2, 1, 2, 0])
        # The nominal policy competes even far from its zero-radius centroid.
        broad = LocalLibrary(((0.,), (8.,)), (BASE, STATIC), (0., 10.))
        np.testing.assert_array_equal(broad.route(np.array([[2.], [4.], [4.5]])), [0, 0, 1])

    def test_repeated_identical_support_has_no_distance_allowance(self):
        bank = LocalLibrary.from_reference(np.zeros((2, 2))).extend(np.ones((3, 2)), STATIC)
        self.assertEqual(bank.radii, (0., 0.))
        np.testing.assert_array_equal(bank.route(np.array([[1., 1.], [1., 1.00001]])), [1, 0])

    def test_extending_never_steals_routes_outside_new_ball(self):
        prior = LocalLibrary.from_reference(np.array([[0.]])).extend(np.array([[5.], [15.]]), STATIC)
        extended = prior.extend(np.array([[11.], [13.]]), PHASE)
        q = np.array([[0.], [5.], [8.], [13.1], [15.], [16.]])
        np.testing.assert_array_equal(prior.route(q), [0, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(extended.route(q), prior.route(q))
        np.testing.assert_array_equal(extended.route(np.array([[12.], [13.]])), [2, 2])

    def test_packing_preserves_route_and_prior_versions(self):
        src = LocalLibrary.from_reference(np.array([[0., 0.], [1., 1.]]))
        first = src.extend(np.array([[1., 2.], [3., 4.]]), STATIC)
        saved = first.pack()
        second = first.extend(np.array([[7., 5.], [9., 7.]]), PHASE)
        self.assertIsInstance(saved, bytes)
        self.assertEqual(first.pack(), saved)
        for state in (src, first, second):
            clone = LocalLibrary.unpack(state.pack())
            self.assertEqual(clone, state)
            self.assertEqual(clone.pack(), state.pack())
            q = np.asarray(second.keys)
            np.testing.assert_array_equal(clone.route(q), state.route(q))
        np.testing.assert_array_equal(second.route(np.asarray(second.keys)), [0, 1, 2])

    def test_batch_matches_scalar_reference_and_has_no_cross_row_effect(self):
        rng = np.random.default_rng(17024)
        bank = LocalLibrary.from_reference(rng.normal(size=(6, 3)))
        for shift, head in ((-1., STATIC), (1., PHASE)):
            bank = bank.extend(shift + rng.normal(size=(8, 3)), head)
        q = rng.normal(size=(32, 3))
        result = bank.route(q)
        self.assertEqual(result.shape, (len(q),))
        self.assertTrue(np.issubdtype(result.dtype, np.integer))
        expected = []
        for row in q:
            valid = [(math.dist(k, row), i) for i, k in enumerate(bank.keys)
                     if i == 0 or math.dist(k, row) <= bank.radii[i]]
            expected.append(min(valid)[1])
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(bank.route(q[::-1]), result[::-1])
        np.testing.assert_array_equal(np.concatenate([bank.route(x[None]) for x in q]), result)

    def test_nonfinite_inputs_are_rejected(self):
        src = LocalLibrary.from_reference(np.zeros((2, 2)))
        for bad in (np.nan, np.inf, -np.inf):
            sample = np.array([[0., 1.], [1., bad]])
            with self.assertRaises(ValueError):
                LocalLibrary.from_reference(sample)
            with self.assertRaises(ValueError):
                src.extend(sample, STATIC)
            with self.assertRaises(ValueError):
                src.route(sample)
            with self.assertRaises(ValueError):
                LocalLibrary(((0., 0.), (bad, 1.)), (BASE, STATIC), (0., 1.))
            with self.assertRaises(ValueError):
                LocalLibrary(((0., 0.), (1., 1.)), (BASE, STATIC), (0., bad))

    def test_invalid_dimensions_and_inconsistent_snapshots_are_rejected(self):
        src = LocalLibrary.from_reference(np.zeros((2, 2)))
        for x in (np.ones(2), np.ones((2, 1, 2)), np.empty((0, 2)), np.empty((2, 0))):
            with self.assertRaises(ValueError):
                LocalLibrary.from_reference(x)
            with self.assertRaises(ValueError):
                src.extend(x, STATIC)
        with self.assertRaises(ValueError):
            src.extend(np.zeros((3, 1)), STATIC)
        for q in (np.ones(2), np.ones((2, 1)), np.ones((2, 1, 2))):
            with self.assertRaises(ValueError):
                src.route(q)
        keys = ((0.,), (1.,))
        for heads, radii in (((BASE,), (0., 1.)), ((BASE, STATIC), (0.,)),
                             ((STATIC, PHASE), (0., 1.)), ((BASE, STATIC), (.1, 1.)),
                             ((BASE, STATIC), (0., -.1))):
            with self.assertRaises(ValueError):
                LocalLibrary(keys, heads, radii)


if __name__ == "__main__":
    unittest.main()
