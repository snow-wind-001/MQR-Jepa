"""Network-free checks for the one-measurement JEPA proposal update."""
from __future__ import annotations

import unittest

import numpy as np

from analysis.mqr_jepa_intact_proposal import rotations
from analysis.mqr_jepa_g2 import adjusted, bounds, compare, limits, run
from mqr.jepa.guarded_feedback import FEEDBACK, FeedbackProposal, PathFeedback, feature
from mqr.jepa.intact_proposal import Proposal


class TestGuardedFeedback(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(57217)
        self.first = rng.normal(size=(6, 8))
        self.goal = rng.normal(size=8)
        self.paths = rng.normal(size=(128, 6, 8)).astype(np.float32)
        self.paths[:, 0] = self.paths[0, 0]
        self.actions = rng.normal(size=(128, 5, 10)).astype(np.float32)

    def test_noncommutativity_and_endpoint_matched_norm(self):
        x = self.paths.astype(float)
        d = x[:, -1]-x[:, 0]
        for mode in ("ring", "swap", "sum"):
            state = feature(x, .9, mode)
            expected = rotations(x[:, 1:]-x[:, :1], .9, mode)
            expected *= (np.linalg.norm(d, axis=1)/np.linalg.norm(expected, axis=1))[:, None]
            np.testing.assert_allclose(state, expected, atol=1.e-12, rtol=1.e-12)
        self.assertFalse(np.allclose(feature(x, .9, "ring"), feature(x, .9, "swap")))
        self.assertTrue(np.array_equal(d, feature(x, .9, "endpoint")))

    def test_zero_residual_restores_the_same_proposal(self):
        a = self.first.copy()
        a[-1] = self.paths[0, 0]
        baseline = Proposal("endpoint")
        baseline.update(self.actions, self.paths, self.goal)
        for mode in FEEDBACK:
            arm = FeedbackProposal(mode, PathFeedback.write(a, mode))
            arm.update(self.actions, self.paths, self.goal)
            self.assertTrue(np.array_equal(arm.offset, baseline.offset))
            self.assertEqual(arm.receipt()["regression_bytes"], baseline.receipt()["regression_bytes"])

    def test_single_observation_coefficient_and_no_side_effects(self):
        initial = self.first.copy()
        candidates = self.paths.copy()
        expected = self.paths[0, 0]-initial[-1]
        for name in FEEDBACK:
            memory = PathFeedback.write(initial, name)
            out, beta = memory.correct(self.paths)
            self.assertLessEqual(abs(beta).max(), .5+1.e-14)
            error = np.roll(expected, 4) if name == "wrong_feedback" else expected
            np.testing.assert_allclose(out[:, -1]-self.paths[:, -1], beta[:, None]*error, atol=1.e-14)
            self.assertTrue(np.array_equal(out[:, :-1], self.paths[:, :-1]))
            self.assertFalse(memory.key.flags.writeable)
            self.assertFalse(memory.prediction.flags.writeable)
            self.assertEqual(memory.nbytes, 8*(2*initial.shape[1]+1))
        self.assertTrue(np.array_equal(self.paths, candidates))
        self.assertTrue(np.array_equal(self.first, initial))

    def test_identical_query_fits_half_error_and_translation_cancels(self):
        repeated = self.first[None]+2.
        for mode in ("feedback_ring", "feedback_swap", "feedback_sum", "feedback_endpoint"):
            memory = PathFeedback.write(self.first, mode)
            out, beta = memory.correct(repeated)
            self.assertAlmostEqual(beta[0], .5, places=14)
            moved = PathFeedback.write(self.first+1., mode)
            np.testing.assert_allclose(out+1., moved.correct(repeated+1.)[0], atol=1.e-13)

    def test_swapping_only_the_key_preserves_query_and_scale(self):
        saved = {m: PathFeedback.write(self.first, m)
                 for m in ("feedback_ring", "key_swap", "feedback_swap", "reference_feedback")}
        keys = [s.key for s in saved.values()]
        np.testing.assert_array_equal(keys[0], keys[3])
        np.testing.assert_array_equal(keys[1], keys[2])
        self.assertFalse(np.allclose(keys[0], keys[1]))
        coeff = {}
        for mode, memory in saved.items():
            result, beta = memory.correct(self.paths)
            expected, coeff[mode] = adjusted(mode, self.first, self.paths)
            self.assertEqual(memory.width, saved["feedback_ring"].width)
            np.testing.assert_allclose(beta, coeff[mode], atol=1.e-13)
            np.testing.assert_allclose(result, expected, atol=1.e-13)
        self.assertFalse(np.allclose(coeff["key_swap"], coeff["feedback_swap"]))
        self.assertTrue((coeff["reference_feedback"] == coeff["feedback_ring"][0]).all())
        self.assertGreater(np.ptp(coeff["feedback_ring"]), 0.)

    def test_constant_feedback_only_moves_the_reference_target(self):
        original = self.paths.astype(float)
        for mode in ("constant_feedback", "reference_feedback"):
            memory = PathFeedback.write(self.first, mode)
            out, beta = memory.correct(original)
            self.assertEqual(np.ptp(beta), 0.)
            np.testing.assert_allclose(out-out[:1], original-original[:1], atol=1.e-13)
            self.assertFalse(np.array_equal(out, original))

    def test_mismatch_keeps_the_reference_and_uses_retained_responses(self):
        arm = FeedbackProposal("mismatch")
        arm.update(self.actions, self.paths, self.goal)
        x = (self.actions.astype(float)-self.actions[:1]).reshape(128, 5, 5, 2).mean(2).reshape(128, 10)
        dp = self.paths[:, 1:].astype(float)-self.paths[0, 1:]
        h = rotations(dp, arm.scale, "ring")*arm.ratio
        selected = np.r_[0, 65:128, 1:65]
        self.assertTrue((selected[65:] < 65).all())
        np.testing.assert_allclose(arm.stats.xy[:, 8:], x.T@h[selected], atol=1.e-12)

    def test_all_early_rows_are_preserved_and_unpaired_starts_rejected(self):
        opts = dict(primary="feedback_ring", bootstrap_seed=5, bootstrap=32)
        record = limits(np.ones((25, 2)))
        rows = [dict(weight=w, start=[i, 4], live=False, first_full=record, first_issued=record, outcomes={
            k: dict(success=1, changed=False, issued=None) for k in run.ARMS})
            for w in (0, 42, 3072) for i in range(3)]
        stats = compare(rows, opts)
        self.assertEqual(stats["early"], 9)
        self.assertEqual(stats["candidate_queries_per_method"], 9*385)
        self.assertEqual(stats["changes"]["feedback_ring"]["issued_diff_vs_primary"], 0)
        self.assertIn("overlap_vs_plain", stats["primary"])
        self.assertIsNone(stats["primary"]["comparisons"]["plain"]["overall"]["delta_replanned"])
        rows[-1]["start"] = rows[-2]["start"]
        with self.assertRaisesRegex(ValueError, "Repeated or unpaired"):
            compare(rows, opts)

    def test_bounds_distinguish_unused_steps_and_paired_harms(self):
        start = limits(np.array([[-1., 1.]]))
        excess = limits(np.array([[1.01, -.5], [1., -1.1], [1.2, 1.3]]))
        self.assertEqual(start["outside"], 0)
        self.assertEqual(excess["outside"], 3)
        self.assertEqual(excess["coordinates"], [2, 2])
        rows = [dict(first_full=start, first_issued=start, live=True, outcomes={
            "plain": dict(full_limits=excess, issued_limits=a),
            "ring": dict(full_limits=excess, issued_limits=b)})
            for a, b in ((start, start), (excess, start), (start, excess))]
        result = bounds(rows, "ring", np.array([-1, -1, 1]))
        self.assertEqual(result["second_full"]["harmed_with_either_outside"], 2)
        self.assertEqual(result["second_issued"]["harmed_with_either_outside"], 1)
        self.assertEqual(result["second_issued"]["rescued_with_either_outside"], 1)
        self.assertEqual(result["second_issued"]["outside_trajectories"], 1)
        with self.assertRaisesRegex(ValueError, "finite"):
            limits(np.array([[np.inf, .5]]))

    def test_quiet_path_does_not_invent_direction(self):
        for mode in ("feedback_ring", "feedback_swap", "feedback_sum", "feedback_endpoint"):
            saved = PathFeedback.write(np.zeros_like(self.first), mode)
            out, beta = saved.correct(self.paths)
            self.assertFalse(beta.any())
            self.assertTrue(np.array_equal(out, self.paths))

    def test_padded_endpoint_replicates_the_same_inverse_both_rounds(self):
        endpoint, repeated = Proposal("endpoint"), FeedbackProposal("duplicate")
        ring, mismatch = Proposal("ring"), FeedbackProposal("mismatch")
        for _ in range(2):
            for policy in (endpoint, repeated, ring, mismatch):
                policy.update(self.actions, self.paths, self.goal)
            np.testing.assert_allclose(endpoint.offset, repeated.offset, atol=1.e-12, rtol=1.e-12)
            self.assertEqual(repeated.stats.nbytes, ring.stats.nbytes)
            self.assertEqual(mismatch.stats.nbytes, ring.stats.nbytes)
            self.assertFalse(np.allclose(ring.offset, mismatch.offset))
            np.testing.assert_array_equal(mismatch.stats.xy[:, :8], ring.stats.xy[:, :8])
        with self.assertRaises(ValueError):
            mismatch.update(self.actions, self.paths, self.goal)

    def test_first_round_reference_and_front_are_never_replaced(self):
        mode = "feedback_ring"
        arm = FeedbackProposal(mode, PathFeedback.write(self.first, mode))
        arm.update(self.actions, self.paths, self.goal)
        new = arm.revise(self.actions, self.actions[0])
        self.assertTrue(np.array_equal(new[:65], self.actions[:65]))
        self.assertFalse(np.array_equal(new[65:], self.actions[65:]))
        self.assertLessEqual(np.sqrt(np.square(arm.offset).mean()), .75+1.e-12)
        changed = self.paths.copy()
        changed[0, -1] += 1.
        with self.assertRaises(ValueError):
            arm.update(self.actions, changed, self.goal)

    def test_mixed_observations_and_future_access_rejected(self):
        wrong = self.paths.copy()
        wrong[1, 0] += 1.
        memory = PathFeedback.write(self.first, "feedback_ring")
        with self.assertRaises(ValueError):
            memory.correct(wrong)
        with self.assertRaises(ValueError):
            FeedbackProposal("endpoint", memory)
        with self.assertRaises(ValueError):
            FeedbackProposal("feedback_sum", memory)
        with self.assertRaises(ValueError):
            PathFeedback.write(self.first[:-1], "feedback_ring")
        with self.assertRaises(ValueError):
            feature(self.paths, np.nan, "ring")


if __name__ == "__main__":
    unittest.main()
