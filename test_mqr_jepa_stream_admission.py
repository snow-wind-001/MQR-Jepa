"""Offline tests for batch-causal discovery and delayed admission."""
import unittest
from unittest.mock import Mock

import numpy as np

from mqr.jepa.stream_admission import StreamAdmission, choose


def probes(*positions):
    x = np.zeros((len(positions), 16))
    x[:, 0] = positions
    return x


def scores(readout=.995, grow=.99):
    return {k: dict(objective=v, brier=.20)
            for k, v in (("keep", 1.), ("readout", readout), ("grow", grow))}


class AdmissionChoiceTests(unittest.TestCase):
    def test_cost_margins_are_strict_and_relative_to_the_current_winner(self):
        self.assertEqual(choose(scores(), True), "keep")
        self.assertEqual(choose(scores(.994, .99), True), "readout")
        self.assertEqual(choose(scores(.8, .99*.8), True), "readout")
        self.assertEqual(choose(scores(.8, .99*.8 - 1e-6), True), "grow")
        self.assertEqual(choose(scores(.8, .7), False), "readout")
        self.assertEqual(choose(scores(1., .98), False), "keep")
        self.assertEqual(choose(scores(1., .98), True), "grow")

    def test_brier_guard_references_the_original_policy(self):
        result = scores(.8, .7)
        bound = result["keep"]["brier"] + .01
        result["readout"]["brier"] = bound
        result["grow"]["brier"] = np.nextafter(bound, 1.)
        self.assertEqual(choose(result, True), "readout")
        result["readout"]["brier"] = .22
        self.assertEqual(choose(result, True), "keep")
        result["grow"]["brier"] = bound
        self.assertEqual(choose(result, True), "grow")

    def test_reject_incomplete_nonfinite_or_out_of_range_losses(self):
        result = scores()
        del result["grow"]
        with self.assertRaises(ValueError):
            choose(result, False)
        for field, value in (("objective", np.nan), ("objective", np.inf), ("objective", -.1),
                             ("brier", -np.inf), ("brier", np.nan), ("brier", -.1), ("brier", 1.1)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                result = scores()
                result["grow"][field] = value
                choose(result, True)


class StreamAdmissionTests(unittest.TestCase):
    def test_unlabelled_routes_are_frozen_before_any_feedback(self):
        stream = StreamAdmission(support=3)
        x = probes(2., 2.1, -2.)
        routes, revisit = stream.begin(x)
        np.testing.assert_array_equal(routes, [-1, -1, -1])
        self.assertFalse(revisit.any())
        self.assertFalse(stream.regions)
        # Neither caller-owned array can redirect the pending feedback.
        x[:] = 99.
        routes[:] = 5
        rows = [object(), object(), object()]
        self.assertEqual(stream.finish(rows, self.fail, self.fail), [])
        self.assertEqual(len(stream.regions), 2)
        first, second = stream.regions
        np.testing.assert_array_equal(first.center, probes(2.)[0])
        self.assertEqual(first.support, rows[:2])
        self.assertEqual(second.support, rows[2:])
        later = [object(), object()]
        routes, revisit = stream.begin(probes(-2., 2.2))
        np.testing.assert_array_equal(routes, [1, 0])
        self.assertFalse(revisit.any())
        routes[:] = 1
        train = Mock()
        stream.finish(later, train, self.fail)
        train.assert_called_once_with(0, [*rows[:2], later[1]])
        self.assertEqual(second.support, [rows[2], later[0]])
        np.testing.assert_array_equal(first.center, probes(2.)[0])

    def test_validation_only_uses_later_batches_and_committed_regions_stop_learning(self):
        for expected, result in (("grow", scores(.8, .7)), ("readout", scores(.8)), ("keep", scores())):
            with self.subTest(decision=expected):
                stream = StreamAdmission(support=2, validation=2)
                train, validate = Mock(), Mock(return_value=result)
                stream.begin(probes(0., 0., 0., 0.))
                events = stream.finish([1, 2, 3, 4], train, validate)
                self.assertEqual(events, [dict(batch=0, region=0, event="trial")])
                train.assert_called_once_with(0, [1, 2])
                validate.assert_not_called()
                region = stream.regions[0]
                self.assertEqual(region.validation, [])
                stream.begin(probes(.1))
                self.assertEqual(stream.finish([5], train, validate), [])
                validate.assert_not_called()
                stream.begin(probes(0., 0.))
                events = stream.finish([6, 7], train, validate)
                validate.assert_called_once_with(0, [5, 6])
                self.assertEqual(events, [dict(batch=2, region=0, event=expected,
                                               limited=choose(result, False), scores=result)])
                stream.begin(probes(0., .1, .2))
                self.assertEqual(stream.finish([8, 9, 10], self.fail, self.fail), [])
                self.assertEqual((region.status, region.seen, region.last), (expected, 10, 3))
                self.assertEqual((region.support, region.validation), ([], []))

    def test_capacity_preserves_old_routes_and_only_first_packet_marks_revisit(self):
        stream = StreamAdmission(radius=.25, capacity=2, support=1, validation=1)
        train = Mock()
        validate = Mock(return_value=scores(.8, .7))
        stream.begin(probes(0., 1.))
        stream.finish([0, 1], train, validate)
        stream.begin(probes(1., 0.))
        stream.finish([2, 3], train, validate)
        self.assertEqual([r.status for r in stream.regions], ["grow", "grow"])
        for x, indices, flags in (
                ((1., 2.), [1, -1], [False, False]),
                ((2., .25, .1), [-1, 0, 0], [False, True, True]),
                ((0., 1., .2501), [0, 1, -1], [False, True, False])):
            routes, revisit = stream.begin(probes(*x))
            np.testing.assert_array_equal(routes, indices)
            np.testing.assert_array_equal(revisit, flags)
            self.assertEqual(stream.finish(list(x), self.fail, self.fail), [])
        self.assertEqual(len(stream.regions), 2)
        np.testing.assert_array_equal([r.center for r in stream.regions], probes(0., 1.))
        self.assertEqual([r.seen for r in stream.regions], [5, 4])

    def test_missing_duplicate_and_wrong_length_feedback_do_not_advance(self):
        stream = StreamAdmission()
        with self.assertRaises(RuntimeError):
            stream.finish([], self.fail, self.fail)
        stream.begin(probes(.5, 1.))
        with self.assertRaises(RuntimeError):
            stream.begin(probes(2.))
        for bad in ([0], [0, 1, 2]):
            with self.assertRaises(RuntimeError):
                stream.finish(bad, self.fail, self.fail)
            self.assertEqual(stream.batch, 0)
            self.assertFalse(stream.regions)
        stream.finish([0, 1], self.fail, self.fail)
        with self.assertRaises(RuntimeError):
            stream.finish([0, 1], self.fail, self.fail)
        self.assertEqual(stream.batch, 1)
        self.assertEqual([r.support for r in stream.regions], [[0], [1]])

    def test_invalid_configuration_and_probes_leave_no_pending_batch(self):
        for kwargs in (dict(radius=np.inf), dict(radius=np.nan), dict(radius=0.),
                       dict(capacity=0), dict(support=-1), dict(validation=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                StreamAdmission(**kwargs)
        stream = StreamAdmission()
        for x in (probes(), np.ones(16), np.ones((2, 15)), probes(np.nan, 1.), probes(np.inf)):
            with self.assertRaises(ValueError):
                stream.begin(x)
            self.assertIsNone(stream.pending)
        self.assertEqual(stream.batch, 0)


if __name__ == "__main__":
    unittest.main()
