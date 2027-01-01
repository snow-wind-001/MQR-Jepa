"""CPU tests for causal routing keys, action corrections and proposal learning."""
from dataclasses import FrozenInstanceError
import json
import unittest

import numpy as np

from mqr.jepa.action_skill import BASE, ActionBatch, Head, Library, Search, signature


class RoutingTests(unittest.TestCase):
    def test_terminal_ring_matches_two_normalized_fourier_bins(self):
        errors = np.random.default_rng(1204).normal(size=(3, 10, 7))
        # The last write has phase zero. A chronological FFT needs a one-step shift.
        omega = (2 * np.pi / 10) * np.arange(1, 3)
        bins = np.fft.fft(errors, axis=1, norm="ortho")[:, 1:3]
        bins *= np.exp(-1j * omega)[None, :, None]
        result = signature(errors).reshape(3, 4, 7)
        np.testing.assert_allclose(result[:, :2], bins.real, atol=3e-15)
        np.testing.assert_allclose(result[:, 2:], bins.imag, atol=3e-15)
        np.testing.assert_allclose(signature(errors, "mean"), errors.mean(1))
        np.testing.assert_array_equal(signature(errors, "last"), errors[:, -1])

    def test_order_is_visible_when_sum_and_last_are_identical(self):
        x = np.zeros((2, 10, 2))
        x[0, 1, 0] = x[1, 5, 0] = 1.
        for mode in ("mean", "last"):
            keys = signature(x, mode)
            np.testing.assert_array_equal(keys[0], keys[1])
        keys = signature(x)
        self.assertGreater(np.linalg.norm(keys[0] - keys[1]), 0.5)
        np.testing.assert_array_equal(keys[:1], signature(x[:1]))

    def test_routing_freezes_source_and_versions_round_trip(self):
        src = Library(((0., 0.),), (BASE,))
        key = np.array([2., 0.])
        new = Head("phase", tuple(np.arange(8).tolist()))
        bank = src.extend(key, new)
        snapshot = bank.pack()
        key[:] = 0.
        recovered = Library.unpack(snapshot)
        self.assertEqual(recovered.pack(), snapshot)
        self.assertEqual(recovered, bank)
        with self.assertRaises(FrozenInstanceError):
            new.mode = "static"
        points = np.array([[0., 0.], [2., .05], [1., 0.]])
        np.testing.assert_array_equal(src.route(points), [0, 0, 0])
        np.testing.assert_array_equal(recovered.route(points), [0, 1, 0])
        np.testing.assert_array_equal(recovered.route(points[1:]), [1, 0])

    def test_invalid_key_and_payload_are_rejected(self):
        src = Library(((0.,),), (BASE,))
        with self.assertRaises(ValueError):
            signature(np.ones((2, 9, 5)))
        with self.assertRaises(ValueError):
            signature(np.ones((2, 10, 5)), "bad")
        with self.assertRaises(ValueError):
            src.route(np.ones((2, 2)))
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                signature(np.full((1, 10, 2), bad))
            with self.assertRaises(ValueError):
                src.route(np.array([[bad]]))
            with self.assertRaises(ValueError):
                src.extend(np.array([bad]), BASE)
            with self.assertRaises(ValueError):
                Head("decay", (bad,) * 8)
            data = json.loads(src.pack())
            data["keys"][0][0] = bad
            with self.assertRaises(ValueError):
                Library.unpack(json.dumps(data).encode())
        with self.assertRaises(ValueError):
            Head("phase", (0.,) * 4)
        with self.assertRaises(ValueError):
            Library(((0.,),), (Head("static", (0.,) * 4),))

    def test_mutable_or_untyped_library_entries_are_rejected(self):
        for keys, heads in (([(0.,)], (BASE,)), (([0.],), (BASE,)), (((0.,),), [BASE]),
                            (((0.,), (1.,)), (BASE, object()))):
            with self.assertRaises((ValueError, TypeError)):
                Library(keys, heads)
        with self.assertRaises((ValueError, TypeError)):
            Head("static", [0., 1., 0., 0.])


class ActionTests(unittest.TestCase):
    def test_same_weights_different_recurrences_and_exact_base(self):
        fixed = (.04, .85, .12, -.23)
        dynamic = fixed + (.08, -.17, .12, .25)
        heads = [BASE, Head("static", fixed), Head("phase", dynamic), Head("decay", dynamic)]
        state = ActionBatch(heads)
        mpc = np.tile(np.array([[.21, -.38]], dtype=np.float32), (4, 1))
        obs = np.random.default_rng(1811).normal(size=(4, 16))
        obs[:, 2:4] = [.3, -.2]
        for t in range(57):
            theta = t * np.pi / 14
            np.testing.assert_allclose(state.u[2]**2 + state.v[2]**2, 1., atol=1e-14, rtol=0.)
            action = state.step(mpc, obs)
            self.assertEqual(action.dtype, np.float32)
            np.testing.assert_array_equal(action[0], mpc[0])
            for i, (u, v) in enumerate(((0., 0.), (np.cos(theta), np.sin(theta)),
                                        (.95**t, .70**t)), start=1):
                expected = [mpc[i, 0] * np.exp(.04 + .08*u - .17*v) - .12*.3,
                            mpc[i, 1] * (.85 + .12*u + .25*v) - .23*.2]
                np.testing.assert_allclose(action[i], expected, atol=4e-8, rtol=0.)
            if t == 0:
                first = action.copy()
        np.testing.assert_array_equal(ActionBatch(heads).step(mpc, obs), first)

    def test_shapes_and_clipping(self):
        state = ActionBatch([Head("phase", (9., -8., 0., 0., 0., 0., 0., 0.))])
        with self.assertRaises(ValueError):
            state.step(np.ones((1, 2)), np.zeros((1, 15)))
        with self.assertRaises(ValueError):
            state.step(np.ones((2, 2)), np.zeros((2, 16)))
        np.testing.assert_array_equal(state.u, [1.])
        np.testing.assert_array_equal(state.v, [0.])
        np.testing.assert_array_equal(state.step(np.ones((1, 2)), np.zeros((1, 16))), [[1., -1.]])

    def test_nonfinite_input_cannot_corrupt_commands_or_advance_phase(self):
        state = ActionBatch([BASE, Head("phase", (0., 1., .1, .1, 0., .1, .2, 0.))])
        for bad in (np.nan, np.inf, -np.inf):
            for i, j in ((0, 0), (1, 2)):
                mpc, obs = np.zeros((2, 2)), np.zeros((2, 16))
                (mpc, obs)[i][0, j] = bad
                with self.assertRaises(ValueError):
                    state.step(mpc, obs)
                np.testing.assert_array_equal(state.u, [0., 1.])
                np.testing.assert_array_equal(state.v, [0., 0.])


class SearchTests(unittest.TestCase):
    def test_one_draw_one_feedback_and_invalid_feedback_is_atomic(self):
        learner = Search("phase", seed=319)
        with self.assertRaises(ValueError):
            learner.update(np.ones(8))
        for count in (0, 2, 5):
            with self.assertRaises(ValueError):
                learner.propose(count)
        proposed = learner.propose(8)
        with self.assertRaises(ValueError):
            learner.propose(8)
        locked = np.array([head.weights for head in proposed])
        for bad in (np.ones(7), np.ones((8, 1)), np.full(8, np.nan), np.full(8, np.inf)):
            with self.assertRaises(ValueError):
                learner.update(bad)
            np.testing.assert_array_equal(learner.pending, locked)
        reference = Search("phase", seed=319)
        self.assertEqual(proposed, reference.propose(8))
        feedback = np.arange(8.)
        self.assertEqual(learner.update(feedback), reference.update(feedback))
        with self.assertRaises(ValueError):
            learner.update(feedback)
        self.assertEqual(learner.propose(8), reference.propose(8))

    def test_matched_draws_and_tied_elite_selection(self):
        learners = [Search(mode, seed=111) for mode in ("static", "phase", "decay")]
        # The second highest score is tied, so all three leaders contribute.
        utilities = np.array([3., 2., 2., 0., 0., 1., 0., 1.])
        for _ in range(2):
            draws = [np.array([h.weights for h in s.propose(8)]) for s in learners]
            np.testing.assert_array_equal(draws[0], draws[1][:, :4])
            np.testing.assert_array_equal(draws[1], draws[2])
            for search, x in zip(learners, draws):
                width = x.shape[1]
                center = search.mean[:width].copy()
                expected = .2 * center + .8 * x[:3].mean(0)
                spread = .35 * search.spread[:width] + .65 * x[:3].std(0)
                np.testing.assert_allclose((x[:4] + x[4:]) / 2, np.tile(center, (4, 1)), atol=1e-15)
                result = search.update(utilities)
                np.testing.assert_allclose(result.weights, expected, atol=1e-15)
                np.testing.assert_allclose(search.spread[:width], spread, atol=1e-15)

    def test_no_signal_preserves_center_spread_and_bounded_mpc(self):
        mpc = np.random.default_rng(71).uniform(-1., 1., (3, 2)).astype(np.float32)
        heads = []
        for mode in ("static", "phase", "decay"):
            search = Search(mode, seed=88)
            initial, spread = search.mean.copy(), search.spread.copy()
            search.propose(8)
            heads.append(search.update(np.full(8, -2.)))
            self.assertIsNone(search.pending)
            np.testing.assert_array_equal(search.mean, initial)
            np.testing.assert_array_equal(search.spread, spread)
        state = ActionBatch(heads)
        for _ in range(3):
            np.testing.assert_array_equal(state.step(mpc, np.ones((3, 16))), mpc)


if __name__ == "__main__":
    unittest.main()
