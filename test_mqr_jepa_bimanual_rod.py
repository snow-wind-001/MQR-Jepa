"""Physical and structural invariants for the dual-arm dowel transfer."""
import os
import unittest

import numpy as np

from mqr.jepa.bimanual_rod import ASSETS, RADIUS, TARGET, carry, make_model, run, spawn

HAVE_ASSETS = (ASSETS / "sim/jepa.xml").is_file()
HAVE_RENDER = os.environ.get("MUJOCO_GL") in ("egl", "osmesa") or os.environ.get("DISPLAY")


class RodTest(unittest.TestCase):
    def test_spawn_is_deterministic(self):
        np.testing.assert_array_equal(spawn(4), spawn(4))
        self.assertFalse(np.array_equal(spawn(4), spawn(5)))

    def test_ik_finite_and_ordered(self):
        for seed in range(24):
            q = carry(np.r_[spawn(seed), RADIUS, .008]).reshape(2, 8)
            self.assertTrue(np.isfinite(q).all())
            np.testing.assert_array_equal(q[:, 6:], np.full((2, 2), .008))

    @unittest.skipUnless(HAVE_ASSETS, "Install the pinned PiPER scene locally")
    def test_free_dowel(self):
        m = make_model()
        self.assertEqual((m.nu, m.nq, m.neq, m.nmocap), (16, 23, 0, 0))
        self.assertEqual(m.body("dowel").dofnum[0], 6)
        self.assertNotIn(m.joint("wood").id, m.actuator_trnid[:, 0])
        self.assertGreater(m.body("dowel").mass[0], .13)

    @unittest.skipUnless(HAVE_ASSETS and HAVE_RENDER, "Requires offline assets and a GL backend")
    def test_lift_and_intervene_after_grasp(self):
        baseline, blocked = [], []
        a = run(73, trace=baseline)
        b = run(73, lambda yaw: 0., trace=blocked)
        self.assertTrue(a["success"])
        self.assertFalse(b["success"])
        self.assertGreater(a["dual_lift_mm"], 60)
        self.assertGreater(b["yaw_error_deg"], 20)
        self.assertEqual(len(baseline), 250)
        np.testing.assert_array_equal(baseline[:101], blocked[:101])
        np.testing.assert_allclose(baseline[-1][16:19], TARGET, atol=.005)

    @unittest.skipUnless(HAVE_ASSETS and HAVE_RENDER, "Requires offline assets and a GL backend")
    def test_single_arm_is_not_joint_lifting(self):
        row = run(73, active="L")
        self.assertFalse(row["success"])
        self.assertEqual(row["pads_frames"][2], 0)
        self.assertLess(row["lift_mm"], 60)


if __name__ == "__main__":
    unittest.main()
