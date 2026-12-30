"""Deterministic causal controls for memory used across batches."""
import math
import unittest

import numpy as np
import torch

from mqr.jepa.intact_stream import HeadingConfig, HeadingMemory, query_heading, turn_plan
from experiments.mqr_jepa_intact_stream import BATCH, evidence, sample_stream


class HeadingTests(unittest.TestCase):
    def test_retrieval_is_bitwise_old_and_precedes_further_learning(self):
        bank = HeadingMemory(HeadingConfig("bank"))
        self.assertEqual(bank.begin()["heading"], 0.)
        first = bank.finish([.35]*5)
        self.assertEqual(first["operation"], "allocate")
        original = bank.begin()
        self.assertEqual(original["version"], 1)
        self.assertEqual(bank.finish([-.35]*5)["operation"], "recall")
        self.assertEqual(bank.begin()["heading"], 0.)
        self.assertEqual(bank.finish([.28]*5)["operation"], "recall")
        entry = bank.begin()
        self.assertEqual(entry["version"], 1)
        self.assertEqual(entry["heading"], original["heading"])
        self.assertEqual(entry["slot"], original["slot"])
        self.assertEqual(bank.finish([.09]*7)["operation"], "refine")
        self.assertNotEqual(bank.begin()["heading"], original["heading"])

    def test_causality_and_censored_feedback(self):
        bank = HeadingMemory(HeadingConfig("bank"))
        with self.assertRaisesRegex(RuntimeError, "Begin"):
            bank.finish([.2]*10)
        for batch in ([], [.5]*3, [.4, -.4]*6, [.059]*12, [-.11, .07, .10, -.06, -.49]):
            state = bank.begin()
            with self.assertRaisesRegex(RuntimeError, "pending"):
                bank.begin()
            with self.assertRaisesRegex(ValueError, "finite"):
                bank.finish([float("nan")])
            out = bank.finish(batch)
            self.assertEqual(out["operation"], "hold")
            self.assertEqual(out["after"]["vectors"], state["vectors"])

    def test_capacity_recycle_preserves_origin_and_ablation_controls(self):
        for rule in ("off", "ema", "replace", "bank"):
            bank = HeadingMemory(HeadingConfig(rule=rule, capacity=3))
            bank.begin()
            out = bank.finish([.30]*8)
            target = {"off": 0, "ema": .15, "replace": .3, "bank": .3}[rule]
            self.assertAlmostEqual(out["after"]["heading"], target)
            for correction in (.3, -.9, .75, .55, -.52, .3):
                self.assertLessEqual(bank.begin()["count"], 3)
                row = bank.finish([correction]*7)
                self.assertLessEqual(abs(bank.heading), math.pi/3)
                if rule == "bank":
                    self.assertEqual(row["after"]["vectors"][0], [1., 0.])
                else:
                    self.assertEqual(row["after"]["count"], 1)
            if rule == "bank":
                self.assertEqual(row["after"]["count"], 3)

    def test_no_mixing_of_primitives_and_exact_neutrality(self):
        generator = torch.Generator().manual_seed(130)
        blocks = torch.randn((8,5,10), generator=generator, dtype=torch.float64)
        mean = np.array([1.35, -.48])
        std = np.array([.31, 2.3])
        self.assertIs(turn_plan(blocks, 0., mean, std), blocks)
        corrected = turn_plan(blocks, math.pi/3, mean, std)
        undone = turn_plan(corrected, -math.pi/3, mean, std)
        torch.testing.assert_close(undone, blocks, rtol=1e-13, atol=1e-13)
        raw = blocks.numpy().reshape(-1, 2)*std+mean
        actual = corrected.numpy().reshape(-1, 2)*std+mean
        np.testing.assert_allclose(actual[:, 0]+1j*actual[:, 1], (raw[:, 0]+1j*raw[:, 1])*np.exp(1j*np.pi/3))

    def test_delayed_readout_uses_no_peer_evidence(self):
        bank = HeadingMemory(HeadingConfig("bank"))
        for correction in (.3, -.6):
            bank.begin()
            bank.finish([correction]*10)
        snap = bank.begin()
        self.assertEqual(snap["slot"], 2)
        for scope in ("origin", "active"):
            self.assertEqual(query_heading(snap, .32, True, scope, .15), (-1, 0.))
        idx, turn = query_heading(snap, .32, True, "bank", .15)
        self.assertEqual(idx, 1)
        self.assertAlmostEqual(turn, -.02)
        self.assertEqual(query_heading(snap, .32, False, "bank", .15), (-1, 0.))
        self.assertEqual(query_heading(snap, -.05, True, "origin", .15), (0, .05))

    def test_ineligible_trajectories_and_hidden_labels_are_excluded(self):
        lengths = np.arange(2000, dtype=int)
        available = list(range(1900))
        sets = []
        for smoke in (False, True):
            train, stream = sample_stream(lengths, available, smoke)
            trials = [(i, t) for _, _, pairs in stream for i,t in pairs]
            ids = {i for i, _ in trials}
            self.assertEqual(len(ids), len(stream)*BATCH)
            self.assertTrue(all(t >= 0 and t+25 < lengths[i] for i,t in trials))
            self.assertFalse(ids.intersection(train))
            self.assertTrue(ids.issubset(available))
            sets.append(ids)
        self.assertFalse(sets[0].intersection(sets[1]))
        r = {"trace": {"plans": [{}, {"signed_primitive_rotation": [.1, .2],
                                      "accepted": [False, True]}]}}
        self.assertEqual(evidence(r), [.2])
        r.update(hidden="ccw20", episode_successes=[0, 1], task="other")
        self.assertEqual(evidence(r), [.2])


if __name__ == "__main__":
    unittest.main()
