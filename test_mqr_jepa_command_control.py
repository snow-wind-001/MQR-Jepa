import unittest

import numpy as np

from analysis import mqr_jepa_command_control as audit

run = audit.run


class CommandControlTest(unittest.TestCase):
    def test_changes_in_later_input_slots(self):
        def item():
            return dict(first=np.zeros((100, 5, 10)), prefix=np.zeros((27, 100, 11)))
        traces = {k:item() for k in ("frozen", "ring")}
        entries = {k:dict(receipt=dict(calls=[dict(inputs={})])) for k in traces}
        traces["ring"]["prefix"][7, 94, 0] = 1.
        run.validate("ring", traces, entries)
        traces["ring"]["prefix"][6, 94, 0] = 1.
        with self.assertRaises(ValueError):
            run.validate("ring", traces, entries)

    def test_compare_only_issued_prefix(self):
        def item():
            return dict(stops=np.array([25, 50, 50]), success=np.array([1, 0, 1], bool),
                        sent=np.zeros((3, 50, 2)))
        a, b = item(), item()
        a["sent"][0, 31:] = 1.
        a["sent"][1, 49, 1] = 1.
        b["success"][1] = True
        first, peak, _ = audit.replay.difference(a, b)
        np.testing.assert_array_equal(first, [0, 50, 0])
        np.testing.assert_array_equal(peak, [0., 1., 0.])
        a["success"][2] = False
        with self.assertRaises(ValueError):
            audit.replay.difference(a, b)

    def test_weighted_source_denominator(self):
        neutral = dict(stop=50, success=0, first=0, peak=0., rms=0., issued="a",
                       first_to_primary=0, peak_to_primary=0., final_error=[1., 1., .1])
        rows = []
        for w in (0, 42, 3072):
            for i in range(600):
                arms = dict.fromkeys(run.ARMS, neutral)
                if i == 0:
                    for key in arms:
                        if key == "ring":
                            arms[key] = dict(neutral, success=1, stop=25, first=6, peak=1., issued="b")
                        else:
                            arms[key] = dict(neutral, first_to_primary=6, peak_to_primary=1.)
                rows.append(dict(draw=i//100, weight=w, source=i, start=3, slot=i%100, arms=arms))
        report = audit.score(rows)
        self.assertEqual(report["groups"]["ring"]["prefix"], 3)
        diff = report["primary_minus"]["frozen"]
        self.assertEqual([diff["net"], diff["rescued"], diff["lost"]], [3, 3, 0])
        self.assertEqual(diff["signs"]["p"], 1.)
        self.assertEqual(diff["weights"], [1, 1, 1])
        rows[-1]["source"] = 100
        with self.assertRaises(ValueError):
            audit.score(rows)


if __name__ == "__main__":
    unittest.main()
