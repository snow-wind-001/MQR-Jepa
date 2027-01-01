"""CPU-only contracts for the paired Reacher planner."""
import unittest

import numpy as np

from mqr.jepa.skills07_intact import ARMS, Calibration, RegionalCalibration, response


def sample(n=8):
    rng = np.random.default_rng(907)
    first, second = [dict(seen=rng.normal(size=(n, 7, 192)).astype(np.float32),
                          nominal=rng.normal(size=(n, 5, 10)).astype(np.float32)) for _ in range(2)]
    x, y = first["seen"][:, 0], first["seen"][:, -1]
    second["seen"][:, 0] = y+.2*(y-x)
    return first, second


class TestIntact07(unittest.TestCase):
    def test_frozen_before_first_completed_batch(self):
        model = Calibration()
        data = sample()
        plans, errors = model.propose(*data)
        self.assertEqual(set(ARMS), set(plans))
        np.testing.assert_array_equal(plans["direct"], data[1]["nominal"])
        self.assertEqual(model.count, 0)
        self.assertTrue(all(np.all(y == 0) for y in model.rhs.values()))
        for name in ("ring", "mean", "swap"):
            np.testing.assert_array_equal(plans["frozen"], plans[name])
            self.assertEqual(errors[name], errors["frozen"])
        with self.assertRaises(RuntimeError):
            model.propose(*data)
        model.commit()
        self.assertEqual(model.count, 8)
        with self.assertRaises(RuntimeError):
            model.commit()
        changed, loss = model.propose(*data)
        np.testing.assert_array_equal(changed["frozen"], plans["frozen"])
        self.assertGreater(np.linalg.norm(changed["ring"]-plans["ring"]), 0)
        self.assertLess(loss["ring"], errors["ring"])

    def test_simultaneous_neighbors_cannot_influence_one_another(self):
        a, b = Calibration(), Calibration()
        data = sample()
        a.propose(*data)
        b.propose(*data)
        a.commit()
        b.commit()
        first, second = data
        before = a.propose(first, second)[0]
        second["seen"][1:, 0] *= -50
        second["nominal"][1:] *= 5
        after = b.propose(first, second)[0]
        for name in ARMS:
            np.testing.assert_array_equal(before[name][0], after[name][0])

    def test_delay_correction_is_capped_and_acts_on_standardized_plan(self):
        first, second = sample()
        z = first["seen"]
        np.testing.assert_allclose(response(z, second["seen"][:, 0]), .2, atol=1.e-6)
        second["seen"][:, 0] = z[:, 0]
        np.testing.assert_array_equal(response(z, second["seen"][:, 0]), [-.5]*8)
        model = Calibration()
        for _ in range(3):
            plans, _ = model.propose(first, second)
            model.commit()
            for x in plans.values():
                self.assertTrue(np.all(np.abs(x) <= np.abs(second["nominal"])*1.10001))

    def test_swapping_and_validity(self):
        model = Calibration()
        first, second = sample()
        x = model.keys(first["seen"], first["nominal"])
        np.testing.assert_allclose(np.linalg.norm(x["ring"][:, :-1], axis=1), 1., atol=1.e-6)
        self.assertGreater(np.linalg.norm(x["ring"]-x["swap"]), .01)
        second["nominal"][1, 0, 5] = np.nan
        with self.assertRaises(ValueError):
            model.propose(first, second)
        self.assertEqual(model.count, 0)
        with self.assertRaises(RuntimeError):
            model.commit()


class TestRegional(unittest.TestCase):
    @staticmethod
    def batch():
        first = {k:np.repeat(v[:1], 8, axis=0) for k, v in sample()[0].items()}
        second = {k:v.copy() for k, v in first.items()}
        return first, second

    def test_delayed_admission_and_separate_second_plan_route(self):
        memory = RegionalCalibration()
        first, second = self.batch()
        fixed = Calibration().propose(first, second)[0]["frozen"]
        for event in ("trial", "grow"):
            outputs = memory.propose(first, second)
            for v in outputs.values():
                np.testing.assert_array_equal(v, fixed)
            with self.assertRaises(RuntimeError):
                memory.propose(first, second)
            record = memory.commit()
            self.assertEqual(record["events"][0]["event"], event)
        self.assertEqual(record["events"][0]["limited"], "readout")
        adapted = memory.propose(first, second)
        self.assertGreater(np.linalg.norm(adapted["limited"]-fixed), 0)
        self.assertGreater(np.linalg.norm(adapted["regional"]-adapted["limited"]), 0)
        record = memory.commit()
        self.assertEqual(record["used"]["regional"]["grow"], 8)
        second["nominal"] *= -1
        shifted = memory.propose(first, second)
        fixed = Calibration().propose(first, second)[0]["frozen"]
        for v in shifted.values():
            np.testing.assert_array_equal(v, fixed)
        record = memory.commit()
        self.assertEqual((record["first_matched"], record["second_matched"]), (8, 0))
        with self.assertRaises(RuntimeError):
            memory.commit()

    def test_short_packets_cannot_admit_within_one_batch(self):
        model = RegionalCalibration()
        first, second = self.batch()
        for i in range(2):
            model.propose(*({k:v[:3] for k, v in row.items()} for row in (first, second)))
            log = model.commit()
            self.assertEqual(log["statuses"], [["collect"], ["trial"]][i])
        self.assertEqual(model.choices["regional"], {})
        fresh = RegionalCalibration()
        self.assertEqual(len(fresh.discovery.regions), 0)
        self.assertEqual(len(fresh.trials), 0)


if __name__ == "__main__":
    unittest.main()
