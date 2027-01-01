"""Contact, command and replay invariants for the two-face PiPER fixture."""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

ASSETS = Path(__file__).resolve().parent / ".external/jepa-study/letters/act-8533bf3"


@unittest.skipUnless((ASSETS / "sim/jepa.xml").is_file() and find_spec("mujoco")
                     and find_spec("scipy"), "requires local PiPER assets, MuJoCo and SciPy")
class TestCubeRig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mqr.jepa.bimanual_cube import CubeRig
        cls.rig = CubeRig(ASSETS)

    def test_only_arm_actuators(self):
        m = self.rig.model
        self.assertEqual((m.nu, m.nq, m.neq, m.nmocap), (16, 18, 0, 0))
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(16))
        self.assertTrue(np.all(m.jnt_stiffness[-2:] == 0))
        self.assertTrue(np.all(m.dof_damping[-2:] > 0))
        self.assertEqual([m.joint(i).name for i in (16, 17)], ["Lturn", "Rturn"])

    def test_signed_opposing_turns_and_contact(self):
        frames, observations = [], []

        def choose(a):
            observations.append(a)
            return -a

        row = self.rig.run((-90., 180.), choose, frames.append)
        self.assertTrue(row["success"])
        self.assertEqual(row["unexpected"], [])
        self.assertEqual(frames[0].shape, (300, 18))
        np.testing.assert_allclose(observations, [-np.pi/2, np.pi], atol=1e-10)
        np.testing.assert_allclose(row["contact_turn_deg"], [90., -180.], atol=.2)
        self.assertGreater(min(row["bilateral_ticks"]), 300)
        np.testing.assert_allclose(row["signed_final_yaws"], 0., atol=.002)
        np.testing.assert_allclose(frames[0][-1, 16:], row["signed_final_yaws"], atol=.0001)
        self.assertLess(np.max(np.abs(np.diff(frames[0][:, 16:], axis=0))), .09)

    def test_no_turn_no_motion(self):
        row = self.rig.run((-90, 90), lambda angle: 0.)
        self.assertFalse(row["success_10deg"])
        self.assertGreater(min(row["bilateral_ticks"]), 300)
        np.testing.assert_allclose(row["final_deg"], [-90, 90], atol=.01)

    def test_no_hidden_geometric_correction_and_replay(self):
        def partial(angle):
            return -angle + np.deg2rad(7)

        a = self.rig.run((86., -94.), partial)
        self.assertFalse(a["success"])
        self.assertTrue(a["success_10deg"])
        np.testing.assert_allclose(a["final_deg"], 7., atol=.2)
        self.assertEqual(a, self.rig.run((86., -94.), partial))

    def test_invalid_inputs(self):
        for initial in ((1., 2., 3.), np.nan, [np.inf, 0.]):
            with self.assertRaises(ValueError):
                self.rig.run(initial)
        with self.assertRaises(ValueError):
            self.rig.run(90, lambda angle: np.nan)


if __name__ == "__main__":
    unittest.main()
