"""Sensor memory invariants for the same 224x224 interface as upstream Direct."""
import unittest

import numpy as np

from mqr.jepa.sensor_memory import SensorMemory, GRID, FIT, basis


class TestSensorMemory(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((224, 224))
        self.view = np.stack((64+x//8, 77+y//8, 87+(x+y)//8), -1).astype("u1")[None]
        self.shifted = self.view+np.uint8(7)

    def test_orthogonality_on_actual_anchors(self):
        u = basis(4)[GRID]
        np.testing.assert_allclose(u.T@u, np.eye(4), atol=1.e-14, rtol=0.)
        self.assertEqual(FIT.sum(), 128)

    def test_compact_owned_storage(self):
        img = self.view.copy()
        bank = SensorMemory.store(img)
        self.assertEqual(bank.samples.nbytes, 768)
        img.fill(2)
        self.assertFalse((bank.samples == 2).any())
        self.assertFalse(bank.samples.flags.writeable)

    def test_unmodified_on_zero_evidence(self):
        kept = SensorMemory.store(self.view)
        current = self.view.copy()
        current[:, 20:32, 67:78] = 255
        for name in ("dct", "flat", "negative"):
            out, status = kept.correct(current, name)
            self.assertEqual(status["on"], [False])
            np.testing.assert_array_equal(current, out)

    def test_direction_and_color_protection(self):
        current = self.shifted.copy()
        current[:, 110:121, 85:115] = [190, 12, 12]
        bank = SensorMemory.store(self.view)
        out, report = bank.correct(current, "dct")
        wrong, alt = bank.correct(current, "negative")
        self.assertEqual(report["on"], [True])
        self.assertEqual(report["on"], alt["on"])
        self.assertGreater(report["changed"][0], 35000)
        self.assertLessEqual(report["max_change"][0], 7)
        np.testing.assert_array_equal(out[:, 110:121, 85:115], current[:, 110:121, 85:115])
        self.assertLess(out.mean(), current.mean())
        self.assertGreater(wrong.mean(), current.mean())

    def test_subset_does_not_borrow_evidence(self):
        reference = np.concatenate((self.view, self.shifted, self.view))
        current = np.concatenate((self.shifted, self.shifted, self.view))
        bank = SensorMemory.store(reference)
        all_rows, _ = bank.correct(current, "dct")
        selected, _ = bank.select([0, 2]).correct(current[[0, 2]], "dct")
        np.testing.assert_array_equal(all_rows[[0, 2]], selected)
        for indices in ([], [-1], [0, 0], [1, 0], [3]):
            with self.assertRaises(ValueError):
                bank.select(indices)

    def test_wrong_parity_is_rejected(self):
        current = self.view.copy()
        loc = (GRID[:, None], GRID)
        current[0, loc[0], loc[1]] += np.where(FIT[:, :, None], 5, -5).astype("u1")
        y, info = SensorMemory.store(self.view).correct(current, "dct")
        self.assertEqual(info["on"], [False])
        np.testing.assert_array_equal(y, current)

    def test_constant_half_step_is_rounded_to_even_in_replay(self):
        from analysis.mqr_jepa_sensor_memory import reconstruct

        current = np.zeros_like(self.view)
        for offset, expected in ((2, 2), (3, 4)):
            reference = np.full_like(current, offset)
            reference[:, 112:] += 1
            out, report = SensorMemory.store(reference).correct(current, "flat")
            restored, _ = reconstruct(reference, current, "flat", report)
            self.assertTrue(report["on"][0])
            self.assertTrue((out == expected).all())
            np.testing.assert_array_equal(restored, out)

    def test_no_shape_coercion(self):
        with self.assertRaises(ValueError):
            SensorMemory.store(self.view.astype(float))
        with self.assertRaises(ValueError):
            SensorMemory.store(self.view).correct(self.view[:, 1:], "flat")


if __name__ == "__main__":
    unittest.main()
