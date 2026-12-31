"""Numerical contracts for the frozen-plan velocity diagnostic."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from analysis import mqr_jepa_hidden_velocity as audit

run = audit.run


class HiddenVelocityTest(unittest.TestCase):
    def test_complete_uses_original_unissued_suffix(self):
        initial = np.ones((3, 5, 10), np.float32)
        final = np.full((2, 5, 10), 3., np.float32)
        stats = np.array([[0., 0.], [1., 1.]])
        stops = np.array([25, 26, 50])
        sent = np.zeros((3, 50, 2), np.float32)
        sent[:, :25] = 1.
        sent[1, 25] = 3.
        sent[2, 25:] = 3.
        full = run.complete(initial, final, [1, 2], stats, stops, sent)
        self.assertTrue(np.isnan(full[0, 25:]).all())
        self.assertTrue((full[1, 26:] == 3.).all())
        with self.assertRaises(ValueError):
            run.complete(initial, final, [0, 2], stats, stops, sent)
        sent[1, 27] = 1.
        with self.assertRaises(ValueError):
            run.complete(initial, final, [1, 2], stats, stops, sent)

    def test_isolate_push_channels(self):
        v = np.array([3., 4., 1.5])
        arms = run.variants("pusht", v)
        np.testing.assert_array_equal(arms["no_spin"], [3., 4., 0.])
        np.testing.assert_array_equal(arms["no_slide"], [0., 0., 1.5])
        arms["writeback"][0] = 0.
        self.assertEqual(v[0], 3.)
        with self.assertRaises(ValueError):
            run.variants("reacher", v)

    def test_angle_and_joint_thresholds(self):
        t = np.zeros(5)
        state = np.array([0., 0., 1., 1., 2.*np.pi-.01])
        self.assertTrue(audit.criterion("pusht", state, t))
        np.testing.assert_allclose(audit.discrepancy("pusht", state, t), [np.sqrt(2.), .01])
        state[1] = 20.
        self.assertFalse(audit.criterion("pusht", state, t))
        self.assertFalse(audit.criterion("reacher", np.array([0., .05]), np.zeros(2)))
        self.assertTrue(audit.criterion("reacher", np.array([.049, -.049]), np.zeros(2)))

    def test_reacher_refresh_matches_forward(self):
        try:
            import mujoco
        except ImportError:
            self.skipTest("MuJoCo is required for the physical cache test")
        xml = """<mujoco><worldbody><body><joint type='hinge' damping='.5'/>
        <joint type='slide' axis='1 0 0' damping='.75'/>
        <geom type='sphere' size='.1'/></body></worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        d.qpos[:] = [.3, .4]
        d.qvel[:] = [1., -1.]
        mujoco.mj_step1(m, d)
        flow = SimpleNamespace(model=SimpleNamespace(ptr=m), data=SimpleNamespace(
            ptr=d, time=d.time, qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl))
        env = SimpleNamespace(env=SimpleNamespace(physics=flow))
        previous = d.qfrc_passive.copy()
        run.install(env, "reacher", np.array([-2., .5]))
        current = d.qfrc_passive.copy()
        self.assertFalse(np.array_equal(previous, current))
        mujoco.mj_forward(m, d)
        np.testing.assert_array_equal(current, d.qfrc_passive)
        self.assertEqual(d.time, 0.)

    def test_full_denominator_includes_last_step(self):
        rows = [dict(origin=[i, 7], hit=True, stop=22, changes={}) for i in range(100)]
        rows[0].update(hit=False, stop=50, changes={"zero": dict(
            hit=True, stop=50, response=[[.1], [.3]], error=[.3, .4])})
        x = audit.summarize({"e1-reacher-s0-e34031": rows}, "reacher", "e1", 1)
        self.assertEqual((x["live"], x["rows"], x["direct"]), (1, 100, 99))
        self.assertEqual((x["arms"]["zero"]["changed_time"], x["arms"]["zero"]["gained"]), (1, 1))

    def test_resampling_keeps_all_repeats_of_a_source(self):
        np.testing.assert_allclose(audit.interval(np.tile([0, 1], 5), np.repeat(np.arange(5), 2)), [.5, .5])


if __name__ == "__main__":
    unittest.main()
