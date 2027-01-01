"""CPU-only causal transfer checks. No assets, training data or network access."""
from __future__ import annotations

import json
import math
from itertools import groupby
import unittest
from unittest.mock import patch

import numpy as np

from experiments import mqr_jepa_bimanual_blind as blind
from mqr.jepa.bimanual_memory import Alignment, BlindAlignment, TurnBank, replay_policy


def readings(bias: float, yaw: float = .3) -> list[tuple[float, float, float]]:
    """Synthetic rigid-body post-release observations in radians."""
    return [(yaw + dx, a, yaw + dx + a - bias)
            for dx, a in ((0., -.25), (.04, .5), (-.08, .2))]


ZERO = [(0., 0., 0.)]
SHIFT = math.radians(11.)
NEG = math.radians(-10.)


class TestTurnBank(unittest.TestCase):
    def test_forward_validation_uses_only_support_to_fit(self) -> None:
        bank = TurnBank("grow", ZERO, device="cpu")
        with self.assertRaises(ValueError):
            bank.admit("stack", readings(SHIFT), [])
        self.assertFalse(bank.admit("stack", readings(SHIFT), readings(NEG, .28))["accepted"])
        self.assertFalse(bank.slots)
        candidate = Alignment.empty(871)
        candidate.fit(readings(SHIFT), bank.base, device="cpu")
        self.assertTrue(bank.admit("stack", readings(SHIFT), readings(SHIFT + .006, .28))["accepted"])
        np.testing.assert_array_equal(bank.slots["stack"].weights, candidate.weights)
        self.assertAlmostEqual(bank.turn("rod", .3), -.3)

    def test_fixed_capacity_matches_insertions_and_preserves_other_tasks(self) -> None:
        grow = TurnBank("grow", ZERO, device="cpu")
        fixed = TurnBank("fixed", ZERO, device="cpu")
        self.assertEqual((len(grow.slots), len(fixed.slots)), (0, 4))
        for task, shift in (("stack", SHIFT), ("rod", NEG)):
            old = {key: grow.turn(key, .3) for key in blind.TASKS if key != task}
            for bank in (grow, fixed):
                self.assertTrue(bank.admit(task, readings(shift), readings(shift, .25))["accepted"])
            for key in blind.TASKS:
                self.assertEqual(grow.turn(key, .3), fixed.turn(key, .3))
                if key != task:
                    self.assertEqual(grow.turn(key, .3), old[key])
        self.assertEqual((len(grow.slots), len(fixed.slots)), (2, 4))

    def test_single_overwrites_and_geometry_is_fixed(self) -> None:
        one = TurnBank("single", ZERO, device="cpu")
        geometry = TurnBank("geometry", ZERO, device="cpu")
        for task, shift in (("stack", SHIFT), ("rod", NEG)):
            self.assertTrue(one.admit(task, readings(shift), readings(shift, .25))["accepted"])
            self.assertEqual(len(one.slots), 1)
            self.assertAlmostEqual(one.turn("stack", .3), -.3 + shift, delta=.004)
            self.assertFalse(geometry.admit(task, readings(shift), readings(shift, .25))["accepted"])
            self.assertAlmostEqual(geometry.turn(task, .3), -.3)

    def test_compact_deployment_reproduces_offset_once(self) -> None:
        bank = TurnBank("grow", readings(.01), device="cpu")
        bank.admit("stack", readings(SHIFT), readings(SHIFT, .25))
        checkpoint = dict(mode="grow", bias_deg={"stack": 11., "letters": 0.},
                          slots={k: v.weights.tolist() for k, v in bank.slots.items()},
                          base=bank.base.weights.tolist())
        for task, bias in (("stack", SHIFT), ("letters", 0.)):
            turn = replay_policy(json.loads(json.dumps(checkpoint)), task)
            for theta in (-3.03, .2, 3.):
                self.assertAlmostEqual(turn(theta), bank.turn(task, theta + bias), places=14)
        with self.assertRaises(ValueError):
            replay_policy(dict(checkpoint, mode="fixed"), "stack")


class TestBlindAlignment(unittest.TestCase):
    def test_pending_is_inactive_then_admitted_on_independent_confirmation(self) -> None:
        bank = BlindAlignment(ZERO, "ring", device="cpu")
        original = bank.turn(.26)
        first = bank.feedback(readings(SHIFT))
        self.assertEqual((first["action"], first["slots"]), ("stage", 0))
        self.assertEqual(bank.turn(.26), original)
        pending = bank.pending
        second = bank.feedback(readings(SHIFT, .26))
        self.assertEqual((second["action"], second["before"], second["after"]), ("admit", 0, 1))
        self.assertIs(bank.heads[1], pending)
        self.assertIsNone(bank.pending)
        self.assertAlmostEqual(second["prediction_sse"], 2 - 2 * math.cos(SHIFT))
        self.assertAlmostEqual(bank.turn(.26), -.26 + SHIFT, delta=.004)

    def test_transient_anomaly_is_discarded(self) -> None:
        bank = BlindAlignment(ZERO, "ring", device="cpu")
        self.assertEqual(bank.feedback(readings(SHIFT))["action"], "stage")
        self.assertEqual(bank.feedback(readings(0.))["action"], "keep")
        self.assertIsNone(bank.pending)
        self.assertEqual(bank.feedback(readings(SHIFT))["action"], "stage")
        self.assertEqual(bank.feedback(readings(NEG))["action"], "stage")
        self.assertEqual(len(bank.heads), 1)
        with self.assertRaises(ValueError):
            bank.feedback([])

    def test_recall_reuses_existing_head_without_refit(self) -> None:
        for mode in ("cache", "ring"):
            controller = BlindAlignment(ZERO, mode, device="cpu")
            for shift in (SHIFT, NEG):
                controller.feedback(readings(shift))
                controller.feedback(readings(shift, .27))
            self.assertEqual(len(controller.heads), 3)
            learned = controller.heads[1]
            weights = learned.weights.copy()
            with patch.object(Alignment, "fit", side_effect=AssertionError("refit on revisit")):
                status = controller.feedback(readings(SHIFT, .22))
            self.assertEqual((status["action"], status["before"], status["after"]),
                             ("recall", 2, 1))
            self.assertIs(controller.heads[controller.active], learned)
            np.testing.assert_array_equal(learned.weights, weights)
            self.assertEqual(len(controller.heads), 3)

    def test_replace_immediate_and_frozen(self) -> None:
        for mode, decisions in (("replace", ["stage", "admit"]),
                                ("immediate", ["update", "keep"]),
                                ("frozen", ["keep", "keep"])):
            controller = BlindAlignment(ZERO, mode, device="cpu")
            transitions = [controller.feedback(readings(SHIFT, y)) for y in (.3, .29)]
            self.assertEqual([s["action"] for s in transitions], decisions)
            self.assertEqual(len(controller.heads), 1)
            expected = -.29 + (0. if mode == "frozen" else SHIFT)
            self.assertAlmostEqual(controller.turn(.29), expected, delta=.004)


class TestBlindStream(unittest.TestCase):
    def test_schedule_unique_and_every_regime_sees_all_four_macros(self) -> None:
        seen = set()
        for seed in range(4):
            entries = blind.schedule(seed)
            self.assertEqual(entries, blind.schedule(seed))
            for _, i, _ in entries:
                self.assertNotIn(i, seen)
                seen.add(i)
            for _, group in groupby(entries, key=lambda row: row[2]):
                self.assertEqual({row[0] for row in group}, set(blind.TASKS))

    def test_stream_actions_precede_observations_and_use_executed_turns(self) -> None:
        schedule = [("stack", 0, 11.), ("rod", 1, 11.), ("letters", 2, 11.),
                    ("cube", 3, 0.), ("rod", 4, 0.)]
        issued = []

        def execute(task, index, turn):
            # An independent actuator offset tests that feedback uses the executed angle.
            yaw = .2
            value = turn(yaw)
            issued.append(value)
            applied = value + .08
            return dict(success=False, signed_final_yaws=[yaw + applied], applied=[applied])

        def make_cpu(source, mode):
            return BlindAlignment(source, mode, device="cpu")

        with (patch.object(blind, "schedule", return_value=schedule),
              patch.object(blind, "execute", side_effect=execute),
              patch.object(blind, "BlindAlignment", side_effect=make_cpu)):
            rows = blind.run("ring", 0, ZERO)
        self.assertEqual([r["action"] for r in rows], ["stage", "admit", "keep", "recall", "keep"])
        self.assertEqual(issued[0], issued[1])
        self.assertAlmostEqual(issued[0], -.2 - SHIFT)
        self.assertAlmostEqual(issued[2], -.2, delta=.004)
        self.assertGreater(abs(issued[3] + .2), .1)
        self.assertAlmostEqual(issued[4], -.2)


if __name__ == "__main__":
    unittest.main()
