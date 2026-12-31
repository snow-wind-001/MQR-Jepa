"""Contracts for native second-solve velocity evidence."""
from types import SimpleNamespace
import unittest

import numpy as np

from analysis import mqr_jepa_coast_plans as audit

run = audit.run


class CoastPlansTest(unittest.TestCase):
    def test_first_hit_on_boundary_excluded(self):
        np.testing.assert_array_equal(run.alive(np.array([False, True, True, False]),
                                                np.array([25, 25, 1, 25])), [0, 3])
        for invalid in ([24, 25], [26, 24], [25, 0]):
            with self.assertRaises(ValueError):
                run.alive(np.array([False, True]), np.array(invalid))

    def test_no_synthetic_terminal_actions(self):
        slots = run.alive(np.ones(4, dtype=bool), np.full(4, 25))
        self.assertEqual(len(slots), 0)
        hit, t, pts = run.execute(None, None, [], np.empty((4,25,2)), slots, np.empty((0,25,2)))
        self.assertEqual((len(hit), len(t), pts.shape), (0, 0, (0,50,2)))

    def test_mass_from_two_different_operations(self):
        try:
            import mujoco
        except ImportError:
            self.skipTest("MuJoCo is required for this diagnostic")
        m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><body>
        <joint type='hinge'/><geom type='sphere' pos='.5 0 0' size='.05'/>
        <body pos='.2 0 0'><joint type='hinge'/><geom type='sphere' pos='.5 0 0' size='.03'/>
        </body></body></worldbody></mujoco>""")
        d = mujoco.MjData(m)
        d.qpos[:] = [.7, -.6]
        mujoco.mj_forward(m, d)
        physics = SimpleNamespace(model=SimpleNamespace(ptr=m), data=SimpleNamespace(ptr=d))
        full = run.mass(physics)
        self.assertGreater(abs(full[0, 1]), 0.)
        np.testing.assert_array_equal(full, audit.independent_mass(physics))


if __name__ == "__main__":
    unittest.main()
