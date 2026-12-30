"""Independent checks for closed-loop predictions, physical decisions and pairing."""
import unittest

import numpy as np

from analysis import mqr_jepa_predictor_control as audit


class TestScore(unittest.TestCase):
    def test_pusher_must_also_reach(self):
        target = np.zeros(7)
        state = np.array([0., 20., 0., 0., 0., 0., 0.])
        self.assertFalse(audit.status(state, target)[0])
        state[:4] = [11., 0., 17., 0.]
        self.assertFalse(audit.status(state, target)[0])
        state[:4] = [11., 0., 16., 0.]
        self.assertTrue(audit.status(state, target)[0])

    def test_angles_and_velocity(self):
        target = np.zeros(7)
        state = np.array([0., 0., 0., 0., np.pi/9., 100., 200.])
        self.assertFalse(audit.status(state, target)[0])
        state[4] = 2*np.pi-.01
        ok, residual = audit.status(state, target)
        self.assertTrue(ok)
        self.assertAlmostEqual(residual[-1], .01)

    def test_unreached_commands_do_not_count(self):
        a = dict(sent=np.zeros((2, 50, 2)), success=np.array([1, 0]), stops=np.array([8, 50]))
        u = a["sent"].copy()
        u[0, 8:] = 1000.
        u[1, 49] = [3., 4.]
        b = dict(a, sent=u)
        first, peak, rms = audit.difference(a, b)
        self.assertEqual(first.tolist(), [0, 50])
        self.assertEqual(peak.tolist(), [0., 5.])
        self.assertAlmostEqual(rms[1], 5./np.sqrt(50))

    def test_different_outcome_needs_changed_action(self):
        a = dict(sent=np.zeros((1, 50, 2)), success=np.array([1]), stops=np.array([50]))
        with self.assertRaises(ValueError):
            audit.difference(a, dict(a, stops=np.array([17])))
        with self.assertRaises(ValueError):
            audit.difference(a, dict(a, success=np.array([0])))

    def records(self):
        data = []
        baseline = dict(stop=50, success=0, issued="base")
        for w in audit.TRAIN:
            for i in range(600):
                alt = dict(issued="changed", first=6, peak=1., rms=.1, final_error=[0., 0., 0.],
                           success=int(i == 0), stop=50)
                data.append(dict(draw=i//100, slot=i%100, source=i, start=5, weight=w,
                                 arms=dict(frozen=baseline, test=alt)))
        return data

    def test_weight_effects_cluster_same_source(self):
        result = audit.paired(self.records()[::-1], "test", "frozen")
        self.assertEqual(result["weight_net"], [1, 1, 1])
        self.assertEqual(result["contrast"]["n"], 600)
        self.assertEqual(result["contrast"]["p"], .25)
        self.assertEqual(result["first_step"], {"6": 1800})
        self.assertEqual(result["rescued"], 3)

    def test_rejects_unmatched_or_partial_trials(self):
        data = self.records()
        with self.assertRaises(ValueError):
            audit.paired(data[:-1], "test", "frozen")
        data[1]["source"] = 0
        with self.assertRaises(ValueError):
            audit.paired(data, "test", "frozen")

    def test_rejects_unequal_weight_sample_sizes_and_duplicate_slots(self):
        data = self.records()
        data[599]["weight"] = audit.TRAIN[1]
        with self.assertRaises(ValueError):
            audit.paired(data, "test", "frozen")
        data = self.records()
        for i in (0, 600, 1200):
            data[i]["slot"] = 1
        with self.assertRaises(ValueError):
            audit.paired(data, "test", "frozen")


if __name__ == "__main__":
    unittest.main()
