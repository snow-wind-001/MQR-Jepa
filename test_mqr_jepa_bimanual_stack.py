"""Offline invariants and optional local MuJoCo tests for the three-cube tower."""
from __future__ import annotations

import os
import unittest

import mujoco as mj
import numpy as np

from mqr.jepa.bimanual_stack import ASSETS, GOAL, NAMES, SIDE, Tower, locate, run, scatter
from mqr.jepa.letter_scene import RGBD
from mqr.jepa.letter_vision import rotation


class TestTower(unittest.TestCase):
    def test_seeded_poses_clear_the_goal_and_each_other(self) -> None:
        for seed in range(128):
            pose = scatter(seed)
            np.testing.assert_array_equal(scatter(seed), pose)
            self.assertTrue(np.all(np.abs(pose[:, 3]) < np.pi / 4))
            xy = np.vstack((pose[:, :2], GOAL[0, :2]))
            distances = np.linalg.norm(xy[None] - xy[:, None], axis=-1)
            self.assertGreater(distances[np.triu_indices(4, 1)].min(), np.sqrt(2) * SIDE)

    def test_camera_fit_and_insufficient_evidence(self) -> None:
        h, w = 200, 280
        frame = RGBD(np.zeros((h, w, 3), dtype=np.uint8), np.full((h, w), .3),
                     np.array([0., 0., .3 + SIDE]), np.eye(3), 400.)
        y, x = np.indices((h, w))
        xy = frame.xyz(y.ravel(), x.ravel())[:, :2]
        centre = np.array([.016, -.024])
        for yaw in (-.65, -.15, .19, .65):
            local = (xy - centre) @ rotation(yaw)
            mask = (np.abs(local).max(1) <= SIDE / 2).reshape(h, w)
            result = locate(frame, mask)
            np.testing.assert_allclose(result[:2], centre, atol=.0004)
            self.assertLess(abs(result[2] - yaw), .015)
        self.assertIsNone(locate(frame, np.zeros((h, w), dtype=bool)))


@unittest.skipUnless((ASSETS / "sim/jepa.xml").is_file(), "Pinned PiPER assets absent")
class TestTowerPhysics(unittest.TestCase):
    def test_blocks_are_free_and_unactuated(self) -> None:
        scene = Tower()
        m = scene.model
        self.assertEqual((m.nu, m.neq, m.nmocap), (16, 0, 0))
        self.assertTrue(np.all((m.actuator_trnid[:, 0] >= 0) & (m.actuator_trnid[:, 0] < 16)))
        for name in NAMES:
            self.assertEqual(m.joint(name).type[0], mj.mjtJoint.mjJNT_FREE)
            self.assertEqual(m.body_gravcomp[m.body(name).id], 0.)
        scene.close()

    @unittest.skipUnless(os.environ.get("MUJOCO_GL") in ("egl", "osmesa") or os.environ.get("DISPLAY"),
                         "Enable a MuJoCo renderer for physical replay")
    def test_bilateral_lifts_and_action_intervention(self) -> None:
        track = []
        good = run(0, poses=track)
        self.assertTrue(good["success"])
        self.assertEqual(good["dwell"], 20)
        self.assertEqual(len(track), 1 + 5 * good["steps"])
        self.assertTrue(min(good["lift_m"]) > .03)
        bad = run(0, turn=lambda yaw: -yaw + np.deg2rad(10))
        self.assertFalse(bad["success"])
        self.assertEqual(bad["angles"], good["angles"])
        self.assertTrue(min(bad["lift_m"]) > .03)
        self.assertLess(max(bad["per_block_mm"]), 5.)
        np.testing.assert_allclose(np.rad2deg(bad["signed_final_yaws"]), 10., atol=.2)


if __name__ == "__main__":
    unittest.main()
