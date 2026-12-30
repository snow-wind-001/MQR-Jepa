"""Check probe input clocks, scale, and independently reconstructed diagnostic labels."""
import unittest
import numpy as np

from analysis import mqr_jepa_observer_vision as audit

run = audit.run


class TestVisualDiagnostics(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(31191)
        self.src = {k:self.rng.normal(size=(17, 11, 8)) for k in ("cls", "original")}
        self.tables = {mode+"_forecast":self.rng.normal(size=(17, 5, 16)) for mode in run.MODES}
        self.basis = dict(center_cls=np.zeros(8), center_z=np.zeros(8), scale_r=.2, scale_z=.9, project=np.eye(8))
        self.labels = self.rng.normal(size=(17, 6, 8))

    def test_measured_coordinates_fixed_under_readout_intervention(self):
        data = run.sequences(self.src, self.basis, self.tables)["joint"]
        for name in ("ring_r", "ring_reset_r", "forecast_only_r", "start", "zero"):
            np.testing.assert_array_equal(data[name][:, :, :8], data["actual"][:, :, :8])
        np.testing.assert_array_equal(data["ring_r"][:, :, 8:], self.tables["ring_forecast"][:, -1:, 8:])
        np.testing.assert_array_equal(data["ring_full"], self.tables["ring_forecast"][:, -1:])

    def test_later_frames_are_unavailable(self):
        old = run.sequences(self.src, self.basis, self.tables)
        for x in self.src.values():
            x[:, 6:] = np.nan
        after = run.sequences(self.src, self.basis, self.tables)
        for level in run.LEVELS:
            for name in old[level]:
                np.testing.assert_array_equal(old[level][name], after[level][name])

    def test_no_labels_on_fit_partition(self):
        with self.assertRaises(ValueError):
            run.states("fit")

    def test_different_estimators_agree_including_shuffled_labels(self):
        x = run.sequences(self.src, self.basis)["joint"]
        query = run.sequences(self.src, self.basis, self.tables)["joint"]
        for kernel in run.KERNELS:
            saved = run.predict(x, query, self.labels, kernel, "cpu")
            self.assertLess(audit.replay(x, self.labels, query, kernel, saved), 1.e-8)
            saved["shifted_labels"] *= -1
            with self.assertRaises(ValueError):
                audit.replay(x, self.labels, query, kernel, saved)


if __name__ == "__main__":
    unittest.main()
