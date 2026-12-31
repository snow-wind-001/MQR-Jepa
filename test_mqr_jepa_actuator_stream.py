"""Hidden channel identifiability and continuity without external inputs."""
import unittest

import numpy as np

from analysis import mqr_jepa_actuator_stream as audit

run = audit.run


class ActuatorTests(unittest.TestCase):
    def setUp(self):
        self.u = np.random.default_rng(398).normal(size=(50, 2)).astype("f")

    def test_fir_or_recurrence(self):
        for channel in "ABCD":
            x = run.applied(self.u, channel)
            np.testing.assert_array_equal(x, audit.filtered(self.u, channel))
            self.assertTrue((np.abs(x)<=1).all())
        np.testing.assert_array_equal(run.applied(self.u, "A"), self.u.clip(-1.,1.))

    def test_stage_continuity_and_no_future(self):
        changed = self.u.copy()
        changed[25:] = -2.
        for channel in "ABCD":
            x = run.applied(self.u, channel)
            np.testing.assert_array_equal(x[:25], run.applied(changed, channel)[:25])
            differs = (x[25:] != run.applied(self.u[25:], channel)).any()
            self.assertEqual(differs, channel in "CD")

    def test_same_dc_and_mean_delay(self):
        impulse = np.zeros((240, 2))
        impulse[0, 0] = 1.
        b, c, d = [run.applied(impulse, x).astype(float) for x in "BCD"]
        for y in (c, d):
            np.testing.assert_allclose(y.sum(0), b[0], atol=1.e-7)
            np.testing.assert_allclose(np.arange(240) @ y, 4*b[0], atol=1.e-6)
        self.assertGreater(np.linalg.norm(c-d), .6)

    def test_balanced_revisits(self):
        s = run.environments(0)
        self.assertEqual(len(s), 128)
        for j in range(4):
            path = s[32*j:32*j+32]
            events = [k for t,k in enumerate(path) if not t or k != path[t-1]]
            self.assertEqual(sorted(events), list("AABBCCDD"))


if __name__ == "__main__":
    unittest.main()
