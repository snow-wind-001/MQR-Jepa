"""Tests of the learned two-image controller without a simulator, dataset, or GPU."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_visual_live as audit
from experiments import mqr_jepa_visual_live as study
from mqr.jepa import visual_live as policy
from test_mqr_jepa_reacher_live import FakePolicy, FakeRecorder
from test_mqr_jepa_visual_port import history


class HistoryRecorder(FakeRecorder):
    def take(self, n: int) -> policy.ElitePlan:
        z = torch.randn(n, 6, 192, generator=torch.Generator().manual_seed(177+n))
        if n < 3:
            z[:, 1:] = torch.nan
        return policy.ElitePlan(z, torch.full((n, 5, 10), torch.nan))


class Online(unittest.TestCase):
    def test_trimmed_observer_matches_full_and_has_no_future_heads(self) -> None:
        torch.manual_seed(116)
        h = history()
        full = policy.vp.Observer().double()
        live = policy.VisualResponse(full)
        self.assertEqual(live.nbytes, 76832)
        self.assertEqual(sum(p.numel() for p in live.parameters()), 9411)
        self.assertFalse(any(p.requires_grad for p in live.parameters()))
        self.assertFalse(hasattr(live, "read"))
        self.assertTrue(torch.equal(live(h), full.estimate(policy.vp.features(h)).residual))
        with self.assertRaises(ValueError):
            policy.VisualResponse(policy.vp.Observer("gru"))

    def test_no_unissued_actions_new_images_or_late_prediction_paths(self) -> None:
        torch.manual_seed(18)
        rec = HistoryRecorder()
        model = policy.VisualResponse(policy.vp.Observer())
        actor = policy.LearnedMomentumPolicy(FakePolicy(rec), rec, model)
        env = SimpleNamespace(num_envs=3)
        actor.set_env(env)
        for i in range(50):
            obs = dict(terminated=np.array([i >= 7, i >= 27, False]), action=object(), qvel=object())
            if i in (0, 25):
                obs.update(pixels=object(), goal=object())
            a = actor.get_action(obs)
            if not i:
                self.assertEqual(actor.state_bytes, 4825*3)
            if 25 <= i < 30:
                self.assertFalse((a[2] == .2).all())
            else:
                np.testing.assert_array_equal(a[2], np.full(2, .2, "f"))
        self.assertFalse(actor.history[0, 7:].any())
        self.assertFalse(actor.equivalent[0].any())
        self.assertIsNone(actor._first)
        self.assertEqual(rec.calls, 150)
        self.assertEqual(actor.state_bytes, 217*3)
        with self.assertRaises(RuntimeError):
            actor.get_action({})
        actor.set_env(env)
        self.assertFalse(actor.history.any() or actor.equivalent.any())

    def test_full_recorder_captures_terminal_and_preserves_scores(self) -> None:
        class World(torch.nn.Module):
            def get_cost(self, info, u):
                return info["cost"]
        rec = policy.FullRecorder(World())
        g = torch.Generator().manual_seed(61)
        z = torch.randn(1, 300, 6, 192, generator=g)
        u = torch.randn(1, 300, 5, 10, generator=g)
        cost = torch.rand(1, 300, generator=g)
        for _ in range(30):
            self.assertIs(rec.get_cost(dict(predicted_emb=z, cost=cost), u), cost)
        ids = cost.topk(30, largest=False, dim=1).indices[0]
        p = rec.take(1)
        self.assertTrue(torch.equal(p.trajectory[0], z[0, ids].mean(0)))
        self.assertTrue(torch.equal(p.commands[0], u[0, ids].mean(0)))

    def test_source_redraws_do_not_multiply_the_denominator(self) -> None:
        pool = np.arange(557)
        seen = set(np.random.default_rng(study.live.study.SERIES).permutation(pool)[:503])
        rows = study.extension(pool, seen)
        self.assertEqual(len(rows), 3)
        for g in rows.values():
            self.assertEqual(rows["r0"]["selection"], g["selection"])
            self.assertEqual(len(g["selection"]), 50)
            self.assertFalse(seen.intersection(e for _, e, _ in g["selection"]))
        with self.assertRaises(ValueError):
            study.extension(pool, seen | {rows["r1"]["selection"][0][1]})
        results = {}
        for key in rows:
            results[key+"-original"] = dict(first=[0, 0, 0, 0, 21])
            results[key+"-ring"] = dict(first=[50, 37, 39, 40, 21])
        report = audit.primary(results, list(rows))
        self.assertEqual((report["n"], report["p"]), (5, .125))
        self.assertFalse(report["passed"])


if __name__ == "__main__":
    unittest.main()
