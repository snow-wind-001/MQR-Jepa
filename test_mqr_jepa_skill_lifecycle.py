"""CPU-only paired admission tests with synthetic closed-loop outcomes."""
from dataclasses import FrozenInstanceError, replace
import unittest

import numpy as np

from mqr.jepa.skill_lifecycle import SkillBank, Trial, choose_skill


SUCCESS = (True, False)
MISS = (False, False)
CRASH = (False, True)
OLD = {"a": SUCCESS, "b": MISS}


def candidate(name, op, outcomes, *, old=OLD, prefix="v", payload=None):
    return Trial(name, op, {f"{prefix}{i}": y for i, y in enumerate(outcomes)},
                 old, payload if payload is not None else name.encode())


def stage(bank, trials, support="s"):
    bank.stage({t.name: (t.operation, t.payload) for t in trials}, support_ids=[support])


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.keep = candidate("base", "keep", [SUCCESS, MISS, MISS])
        self.grow = candidate("new", "grow", [SUCCESS, SUCCESS, SUCCESS])

    def test_growth_must_beat_best_alternative(self):
        fixed = candidate("fixed", "fixed", [SUCCESS] * 3)
        result = choose_skill([fixed, self.grow, self.keep], support_ids=["s"])
        self.assertEqual(result.winner, "fixed")
        self.assertEqual(result.reasons["new"], "insufficient_gain")
        simpler = candidate("adjust", "readout", [MISS, SUCCESS, SUCCESS])
        rows = [simpler, self.keep, self.grow]
        out = choose_skill(rows, support_ids=["s"])
        self.assertEqual((out.operation, out.best_small), ("grow", "adjust"))
        self.assertEqual(out.counts["adjust"]["saved"], 2)
        self.assertEqual(out.counts["adjust"]["lost"], 1)
        # Gain of two against keep, but only one against the feasible readout.
        self.assertEqual(choose_skill(rows, support_ids=["s"], min_gain=2).operation, "keep")

    def test_paired_old_success_and_collision_constraints(self):
        for old in ({"a": MISS, "b": SUCCESS}, {"a": SUCCESS, "b": CRASH}):
            unsafe = replace(self.grow, old=old)
            choice = choose_skill([unsafe, self.keep], support_ids=["s"])
            self.assertEqual(choice.winner, "base")
            self.assertEqual(choice.reasons["new"], "old_regression")
        crash = candidate("bad", "readout", [SUCCESS, SUCCESS, CRASH])
        choice = choose_skill([self.keep, crash, self.grow], support_ids=["s"])
        self.assertEqual(choice.best_small, "base")
        self.assertEqual(choice.reasons["bad"], "more_collisions")

    def test_order_independent_pairs_and_cost_ties(self):
        wake = replace(self.grow, operation="wake", name="old",
                       target={k: np.array(v) for k, v in reversed(list(self.grow.target.items()))})
        menu = [self.keep, self.grow, wake]
        out = choose_skill(menu, support_ids=["s"])
        self.assertEqual(out.operation, "wake")
        self.assertEqual(out, choose_skill(menu[::-1], support_ids=["s"]))

    def test_reject_invalid_panel_or_overlap(self):
        for bad in (replace(self.grow, target={"v0": SUCCESS}), replace(self.grow, old={}),
                    replace(self.grow, name="base"), replace(self.grow, operation="keep"),
                    replace(self.grow, operation="unknown"),
                    replace(self.grow, old={"a": (1, 1), "b": MISS}),
                    replace(self.grow, old={"a": (float("nan"), 0), "b": MISS})):
            with self.assertRaises(ValueError):
                choose_skill([self.keep, bad], support_ids=["s"])
        for ids in ([], ["s", "s"], ["v1"], ["a"]):
            with self.assertRaises(ValueError):
                choose_skill([self.keep, self.grow], support_ids=ids)
        with self.assertRaises(ValueError):
            choose_skill([self.keep, self.grow], support_ids=["s"], min_gain=0)
        with self.assertRaises(ValueError):
            choose_skill([replace(self.keep, old=self.keep.target)], support_ids=["s"])


class VersionTests(unittest.TestCase):
    def setUp(self):
        self.bank = SkillBank(b"base")
        self.first = [candidate("base", "keep", [MISS]), candidate("new", "grow", [SUCCESS])]

    def test_recall_uses_same_snapshot_and_rollback_is_exact(self):
        original = self.bank.active
        stage(self.bank, self.first)
        self.assertIs(original, self.bank.active)
        result = self.bank.commit(self.first)
        self.assertEqual(result.operation, "grow")
        new = self.bank.active
        self.assertEqual((new.payload, new.version), (b"new", 1))
        self.assertEqual(self.bank.sleeping, (original,))
        with self.assertRaises(FrozenInstanceError):
            new.payload = b"changed"
        revisit = [candidate("new", "keep", [MISS], prefix="r"),
                   candidate("base", "wake", [SUCCESS], prefix="r")]
        stage(self.bank, revisit, "s2")
        self.bank.commit(revisit)
        self.assertIs(self.bank.active, original)
        self.assertEqual(self.bank.sleeping, (new,))
        self.assertIs(self.bank.rollback(), new)
        with self.assertRaises(RuntimeError):
            self.bank.rollback()

    def test_changed_candidate_abort_and_unknown_wake(self):
        stage(self.bank, self.first)
        with self.assertRaises(ValueError):
            self.bank.commit([self.first[0], replace(self.first[1], payload=b"newer")])
        self.assertEqual(self.bank.active.payload, b"base")
        with self.assertRaises(RuntimeError):
            stage(self.bank, self.first)
        self.bank.abort()
        with self.assertRaises(RuntimeError):
            self.bank.commit(self.first)
        with self.assertRaises(ValueError):
            stage(self.bank, [self.first[0], replace(self.first[1], operation="wake")])
        with self.assertRaises(TypeError):
            SkillBank(bytearray(b"base"))

    def test_stale_baseline_and_changed_anchor_are_rejected(self):
        stage(self.bank, self.first)
        self.bank.commit(self.first)
        with self.assertRaises(ValueError):
            stage(self.bank, self.first)
        # Faking a weaker incumbent must not hide a regression on old start a.
        weak = {"a": MISS, "b": MISS}
        rows = [candidate("new", "keep", [MISS], old=weak, prefix="w"),
                candidate("extra", "grow", [SUCCESS], old=weak, prefix="w")]
        stage(self.bank, rows)
        with self.assertRaisesRegex(ValueError, "incumbent outcome"):
            self.bank.commit(rows)
        self.assertEqual(self.bank.active.version, 1)
        with self.assertRaises(RuntimeError):
            self.bank.rollback()
        self.bank.abort()
        self.assertEqual(self.bank.rollback().version, 0)

    def test_missing_anchor_rejected_on_fresh_target(self):
        stage(self.bank, self.first)
        self.bank.commit(self.first)
        rows = [candidate("new", "keep", [MISS], old={"a": SUCCESS}, prefix="fresh")]
        stage(self.bank, rows)
        with self.assertRaisesRegex(ValueError, "missing old anchors"):
            self.bank.commit(rows)

    def test_failed_trials_consume_validation_and_cannot_refit_anchors(self):
        rows = [self.first[0], replace(self.first[1], target={"v0": MISS})]
        stage(self.bank, rows)
        self.assertEqual(self.bank.commit(rows).operation, "keep")
        self.assertEqual(self.bank.sleeping, ())
        with self.assertRaises(ValueError):
            stage(self.bank, self.first, "a")
        for invalid in (self.first, [replace(t, target={"s": SUCCESS}) for t in self.first]):
            stage(self.bank, invalid, "s2")
            with self.assertRaises(ValueError):
                self.bank.commit(invalid)
            self.bank.abort()
        self.assertEqual(self.bank.active.payload, b"base")


if __name__ == "__main__":
    unittest.main()
