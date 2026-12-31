"""Precision diagnostics must expose even changes smaller than a physical command unit."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_marker_precision as audit
from test_mqr_jepa_marker_runtime import prepared

run = audit.run


def capture(width=2, empty=False):
    _, init, _, u, (values, prev, scale) = prepared(width)
    live = np.asarray([True, False, True]) & (not empty)
    stop = np.asarray([1, 7, 25] if empty else [25, 7, 25])
    first = dict(commands=u, requests=values.actions, paths=values.predictions,
                 start=values.start[:, 0], history=init[2])
    subset = type(values)(*(x[live] for x in values))
    ref = dict(live=live)
    if not empty:
        ref.update(run.base.policy.propose(subset, prev[live], scale, "cpu"))
    return (*run.collect(first, *init[3:], stop, ref, subset, scale, "cpu"), ref, u[:, 0], stop, scale)


class PrecisionTests(unittest.TestCase):
    def test_counts_scalar_differences_signed_zero_and_empty_uniform(self):
        x = np.asarray([[0., 1.], [2., 3.]])
        y = x.copy()
        y[0] = [-0., np.nextafter(1., 2.)]
        z = audit.compare(x, y)
        self.assertEqual((z["different"], z["rows"], z["exact_batches"]), (2, 1, 0))
        self.assertEqual(z["max_abs"], np.finfo(float).eps)
        audit.add(z, audit.compare(x, x))
        self.assertEqual((z["elements"], z["batches"], z["exact_batches"]), (8, 2, 1))
        self.assertEqual(audit.compare(x[:, :0], y[:, :0])["different"], 0)
        for v in (x[:, :1], x.astype(np.float32), x * np.nan):
            with self.assertRaises(ValueError):
                audit.compare(x, v)

    def test_subset_and_prefix_trace(self):
        for width in (2, 5):
            args = capture(width)
            receipt = audit.inspect(*args)
            self.assertEqual(receipt["events"]["different"], 0)
            for mode in audit.MODES:
                self.assertEqual(audit.summary(receipt[mode]), dict(exact_commands=True, exact_fields=True))
            args[0]["ring_prefix"][0, 0] += 1
            with self.assertRaises(ValueError):
                audit.inspect(*args)

    def test_changed_approval_and_queue_do_not_pass(self):
        args = capture()
        args[2]["eligible"][0, 0] ^= True
        self.assertFalse(audit.summary(audit.inspect(*args)["ring"])["exact_commands"])
        args[0]["ring_queue"][1, 10, 0] += 1
        with self.assertRaises(ValueError):
            audit.inspect(*args)

    def test_diagnostics_are_separate_from_control(self):
        args = capture()
        w = args[0]["ring_weights"]
        w[1, 9] = np.nextafter(w[1, 9], np.inf)
        status = audit.summary(audit.inspect(*args)["ring"])
        self.assertEqual(status, dict(exact_commands=True, exact_fields=False))

    def test_no_replan_has_no_equivalence(self):
        args = capture(empty=True)
        self.assertEqual(audit.inspect(*args), {})
        self.assertIsNone(audit.summary({})["exact_commands"])
        args[0]["ring_queue"] = np.empty((0, 25, 2))
        with self.assertRaises(ValueError):
            audit.inspect(*args)


if __name__ == "__main__":
    unittest.main()
