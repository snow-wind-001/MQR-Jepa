"""Unit tests for the MuJoCo 3.3.7 Partially Observable TwoRoom benchmark."""

from __future__ import annotations

import unittest

import numpy as np

from mqr.jepa.mujoco_tworoom import (
    MuJoCoTwoRoomEnv,
    TwoRoomConfig,
    generate_tworoom_continual_stream,
    generate_tworoom_quartet_dataset,
    verify_tworoom_quartets,
)


class TestMuJoCoTwoRoom(unittest.TestCase):
    """Verify real MuJoCo physics collisions, bit-identical decision observations, and continual streams."""

    def test_open_door_passes_and_closed_door_physically_blocks(self) -> None:
        env = MuJoCoTwoRoomEnv(TwoRoomConfig())
        for open_door in (-1, 1):
            pass_res = env.rollout_expert(open_door=open_door, chosen_door=open_door)
            self.assertTrue(pass_res["reached"], f"Expert through open door {open_door} must reach goal")
            self.assertFalse(pass_res["hit_closed_gate"])
            self.assertGreater(pass_res["obs"][-1, 0], 1.0)

            block_res = env.rollout_expert(open_door=open_door, chosen_door=-open_door)
            self.assertFalse(block_res["reached"], f"Trying closed door {-open_door} must NOT reach goal")
            self.assertTrue(block_res["hit_closed_gate"], f"Trying closed door {-open_door} must physically collide")
            self.assertLess(block_res["obs"][-1, 0], 0.0)

    def test_quartet_bit_identity_across_delays_and_distractor_modes(self) -> None:
        for mode in ("silent", "continuous"):
            for delay in (8, 32):
                cfg = TwoRoomConfig(delay=delay, distractor_mode=mode)
                eps = generate_tworoom_quartet_dataset(seed=1234, n_quartets=4, config=cfg, task_id=0)
                report = verify_tworoom_quartets(eps, full_observable=False)
                self.assertTrue(report["physics_verified"])
                self.assertEqual(report["n_episodes"], 16)
                self.assertEqual(report["seq_len"], cfg.n_cue_steps + delay + 1)
                # Verify first-action target flips when relevant cue flips, stays same when irrelevant flips
                for q_start in range(0, len(eps), 4):
                    q = eps[q_start : q_start + 4]
                    # cells: (--, -+, +-, ++)
                    self.assertEqual(q[0].open_door, q[1].open_door)
                    self.assertEqual(q[2].open_door, q[3].open_door)
                    self.assertEqual(q[0].open_door, -q[2].open_door)
                    self.assertGreater(q[2].first_action_target[1], 0.0)
                    self.assertLess(q[0].first_action_target[1], 0.0)

    def test_no_cue_control_has_bit_identical_full_observation_sequences(self) -> None:
        cfg = TwoRoomConfig(delay=16, no_cue=True)
        eps = generate_tworoom_quartet_dataset(seed=5678, n_quartets=3, config=cfg, task_id=0)
        for q_start in range(0, len(eps), 4):
            q = eps[q_start : q_start + 4]
            for ep in q[1:]:
                self.assertTrue(np.array_equal(ep.obs_seq, q[0].obs_seq))

    def test_full_observable_exposes_latch_at_decision_step(self) -> None:
        cfg = TwoRoomConfig(delay=8, full_observable=True)
        eps = generate_tworoom_quartet_dataset(seed=777, n_quartets=2, config=cfg, task_id=0)
        for ep in eps:
            self.assertEqual(ep.obs_seq[-1, 9], float(ep.open_door))

    def test_continual_stream_covers_all_five_tasks(self) -> None:
        stream = generate_tworoom_continual_stream(seed=99, delay=8)
        self.assertEqual(len(stream["phases"]), 8)
        self.assertEqual(set(stream["sealed"].keys()), {0, 1, 2, 3, 4})
        # Task 3 (D) is XOR of relevant and irrelevant cues
        for ep in stream["sealed"][3]:
            self.assertEqual(ep.open_door, ep.relevant_cue * ep.irrelevant_cue)
        # Task 4 (E) has 7 early cue steps creating the Q^6=-I collision challenge
        self.assertEqual(len(stream["sealed"][4][0].cue_sequence), 7)
        self.assertEqual(stream["sealed"][4][0].open_door, stream["sealed"][4][0].cue_sequence[0])


if __name__ == "__main__":
    unittest.main()
