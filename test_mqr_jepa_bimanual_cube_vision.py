"""Colour, depth, isolation and physical controls for the PiPER visual fixture."""
from __future__ import annotations

from dataclasses import replace
from importlib.util import find_spec
import os
from pathlib import Path
import unittest

import numpy as np

ASSETS = Path(__file__).resolve().parent / ".external/jepa-study/letters/act-8533bf3"


@unittest.skipUnless(find_spec("mujoco") and find_spec("scipy"), "requires MuJoCo and SciPy")
class TestReadout(unittest.TestCase):
    @staticmethod
    def frame():
        """Ideal calibrated RGB-D plane at the stand's front, no MuJoCo renderer."""
        from mqr.jepa.letter_scene import RGBD
        color = np.zeros((96, 192, 3), dtype=np.uint8)
        color[:, :96] = (206, 161, 4)
        color[:, 96:] = (4, 131, 59)
        # Optical axis points toward +y. Image rows increase downward.
        return RGBD(color, np.full(color.shape[:2], .4), np.array([0., -.316, .30]),
                    np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]), 800.)

    def test_hue_decides_orientation(self):
        from mqr.jepa.bimanual_cube_vision import read_bearings
        frame = self.frame()
        a = read_bearings(frame)
        b = read_bearings(replace(frame, color=frame.color[:, ::-1]))
        np.testing.assert_allclose([v.angle for v in a], [-np.pi/2, 0.], atol=1e-10)
        np.testing.assert_allclose([v.angle for v in b], [0., -np.pi/2], atol=1e-10)

    def test_depth_resolves_small_offset(self):
        from mqr.jepa.bimanual_cube_vision import read_bearings
        frame = self.frame()
        # Tilt about +x by three degrees. Compute ray-plane intersections.
        theta = np.deg2rad(3)
        dz = (48.-np.arange(96)-.5)/800.
        depth = (.436-.036/np.cos(theta)+.020*np.tan(theta))/(1.+np.tan(theta)*dz)
        readings = read_bearings(replace(frame, depth=np.tile(depth[:, None], (1, 192))))
        np.testing.assert_allclose([v.angle for v in readings], [-np.pi/2+theta, theta], atol=1e-10)

    def test_missing_view_refuses_prediction(self):
        from mqr.jepa.bimanual_cube_vision import read_bearings
        frame = self.frame()
        for missing in (replace(frame, color=np.zeros_like(frame.color)),
                        replace(frame, depth=np.zeros_like(frame.depth)),
                        replace(frame, color=np.full_like(frame.color, (250, 0, 0)))):
            with self.assertRaises(ValueError):
                read_bearings(missing)


@unittest.skipUnless((ASSETS / "sim/jepa.xml").is_file() and find_spec("mujoco")
                     and find_spec("scipy") and (os.getenv("DISPLAY") or
                     os.getenv("MUJOCO_GL") in ("egl", "osmesa")),
                     "needs PiPER assets and a graphics backend")
class TestVisualRig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco as mj
        from mqr.jepa.bimanual_cube_vision import CubeRig, read_bearings, sense
        cls.rig = CubeRig(ASSETS)
        cls.pair = (-86., 178.)
        with mj.Renderer(cls.rig.model, height=720, width=960) as renderer:
            cls.obs = read_bearings(sense(cls.rig, renderer, cls.pair))

    def test_planner_sees_only_measured_angles(self):
        from mqr.jepa.bimanual_cube_vision import plan
        seen = []

        def callback(angle):
            seen.append(angle)
            return -angle

        commands, _ = plan(self.rig.away, self.rig.close, self.obs, callback)
        self.assertEqual(commands.shape, (240, 16))
        self.assertEqual(seen, [v.angle for v in self.obs])
        np.testing.assert_allclose(np.rad2deg(seen), self.pair, atol=.2)

    def test_wrong_image_fails_without_true_angle_repair(self):
        from mqr.jepa.bimanual_cube_vision import execute, plan
        commands, _ = plan(self.rig.away, self.rig.close, self.obs, lambda a: -a)
        matched = execute(self.rig, self.pair, commands)
        # Change the true left colour by one quadrant, same physical grip.
        wrong = execute(self.rig, (self.pair[0]+90, self.pair[1]), commands)
        self.assertTrue(matched["success"])
        self.assertFalse(wrong["success"])
        self.assertGreater(wrong["error_deg"][0], 89.)
        self.assertLess(wrong["error_deg"][1], .2)
        self.assertGreater(min(wrong["bilateral_ticks"]), 100)


if __name__ == "__main__":
    unittest.main()
