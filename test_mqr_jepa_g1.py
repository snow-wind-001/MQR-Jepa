"""Offline checks of G1's split, intervention boundary, and attribution."""
from __future__ import annotations

import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analysis import mqr_jepa_g1 as audit
from analysis.mqr_jepa_visual_rescues import aggregate, counts
from experiments import mqr_jepa_g1 as g1


class GuardedStudyTests(unittest.TestCase):
    def test_full_and_smoke_cells_do_not_overlap(self):
        official = g1.cells(False)
        smoke = g1.cells(True)
        self.assertEqual(len(set(official)), 90)
        self.assertEqual(len(set(smoke)), 10)
        self.assertTrue(set(official).isdisjoint(smoke))
        self.assertEqual({s for _, s, _ in official}, {0, 1, 42})
        self.assertEqual({s for _, s, _ in smoke}, {32171})
        self.assertEqual({s for s, _, _ in official}, {0, 42, 3072})
        self.assertEqual(len({g1.tag(*x) for x in official + smoke}), 100)

    def test_schedule_is_single_factor(self):
        for mode, expected in (("first_ring", ("ring", "neutral")),
                               ("late_ring", ("neutral", "ring")),
                               ("both_ring", ("ring", "ring")),
                               ("late_neutral", ("neutral", "neutral")),
                               ("both_recent", ("recent", "recent"))):
            self.assertEqual(tuple(g1.schedule(mode, i) for i in range(2)), expected)
        for mode, step in (("plain", 0), ("first_swap", 0), ("both_ring", -1), ("both_ring", 2)):
            with self.assertRaises(ValueError):
                g1.schedule(mode, step)

    def test_scheduled_instance_resets_at_second_call(self):
        state = g1.Scheduled("first_ring")
        seen = []
        def record(obj, *args):
            seen.append(obj.mode)
            obj.selection.append({})
        with patch.object(g1.proposal.Intervention, "solve", record):
            state.solve(None, None, [0, 1])
            state.solve(None, None, [1])
            with self.assertRaises(ValueError):
                state.solve(None, None, [1])
        self.assertEqual(seen, ["ring", "neutral"])

    def test_shifted_survivors_and_time_order(self):
        def fake(lengths, success):
            return dict(train_seed=0, eval_seed=1, starts=[[0, 0], [0, 1], [1, 0], [2, 4]],
                        trace=dict(live_steps=lengths), episode_successes=success)
        a = fake([50, 50, 25, 27], [0, 0, 1, 1])
        b = fake([25, 28, 50, 29], [1, 1, 0, 1])
        original = np.zeros((50, 4, 2))
        changed = original.copy()
        changed[0, [0, 2]] = .5
        changed[26, [1, 3]] = .8
        with patch.object(audit, "executed", side_effect=[original, changed]):
            records = audit.changes(a, b)
        self.assertEqual([r["shifted"] for r in records], [False, True, False, False])
        self.assertEqual([r["first_changed"] for r in records], [True, False, True, False])
        self.assertEqual([r["second_changed"] for r in records], [False, True, False, True])
        result = audit.summarize(records)
        self.assertEqual((result["delta"], result["rescued"], result["harmed"]), (.25, 2, 1))
        self.assertEqual(result["queries"], 7*385)
        self.assertEqual(result["source"]["unique_episodes"], 3)
        self.assertEqual(result["source"]["unique_starts"], 4)
        with patch.object(audit, "executed", return_value=original), self.assertRaises(ValueError):
            audit.changes(a, b)

    def test_three_training_weights_exact_test(self):
        data = [dict(source=3, start=2, weight=w, base=0, result=1, early_ref=False, early=True,
                     first_changed=True, second_changed=False, common=False, shifted=False)
                for w in (0, 42, 3072)]
        result = audit.summarize(data)
        self.assertEqual(result["two_sided"], .25)
        self.assertEqual(result["source"]["unique_episodes"], 1)
        self.assertEqual((result["queries_base"], result["queries"]), (6*385, 3*385))
        with self.assertRaises(ValueError):
            audit.summarize(data + [data[-1]])

    def test_attempt_id_binds_sidecar_and_retains_earlier_failures(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            folder = home/"trial"
            target = home/"cache/upstream/trial"
            coords = [3072, 32171, "plain"]
            key = g1.tag(*coords)
            for stamp in (11, 12):
                trial = f"{key}-{stamp}"
                g1.panel.create(folder/"requests"/(trial+".json"),
                                dict(key=coords, selection="smoke", issued_ns=stamp, attempt_id=trial))
            accepted = target/(trial+".txt.json")
            stream = target/(trial+".stdout")
            side = dict(metrics=dict(episode_successes=[1]), eval_episodes=[1], eval_start_steps=[2])
            g1.panel.create(accepted, side)
            stream.write_text("log")
            row = dict(train_seed=coords[0], eval_seed=coords[1], mode="plain", attempt_id=trial,
                       selection_sha256="smoke", rollout_started_ns=13, rollout_finished_ns=14,
                       upstream=str(accepted.relative_to(home)), stdout_sha256=g1.e1.sha256_file(stream),
                       starts=[[1, 2]], episode_successes=[1])
            result = audit.check_attempts(folder, home, row)
            self.assertEqual([r["accepted"] for r in result], [False, True])
            self.assertIsNone(result[0]["sidecar"])
            with self.assertRaises(ValueError):
                audit.check_attempts(folder, home, dict(row, attempt_id=key+"-11"))
            g1.panel.create(target/(key+"-11.txt.json"), dict(side, metrics=dict(episode_successes=[0])))
            with self.assertRaises(ValueError):
                audit.check_attempts(folder, home, row)

    def test_measured_actions_are_not_independent_rescues(self):
        arms = ("first", "second")
        def row(source, direct, first, second):
            return dict(direct=direct, source=source, weight=42, gate=True, live=True,
                        y=dict(first=first, second=second))
        rows = [row(7, 0, 1, 1), row(7, 0, 0, 1), row(8, 1, 0, 1)]
        result = counts(rows, arms)
        self.assertEqual(result["any_rescue"], 2)
        self.assertEqual(result["source_any_rescue"], 1)
        self.assertEqual(result["any_harm"], 1)
        self.assertEqual(result["per_arm"]["first"]["unique_rescue"], 0)
        self.assertEqual(result["per_arm"]["second"]["unique_rescue"], 1)
        with self.assertRaises(ValueError):
            counts(rows, (*arms, "missing"))
        rows[1]["live"] = False
        with self.assertRaises(ValueError):
            aggregate(rows, arms)


if __name__ == "__main__":
    unittest.main()
