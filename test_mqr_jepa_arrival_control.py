"""Actor calibration changes the command, never the predictor's incoming state."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from analysis.mqr_jepa_actor_control import compare
from experiments import mqr_jepa_clean_pusht as clean
from mqr.jepa.arrival_memory import Path
from mqr.jepa.arrival_control import Readout, plan


class CountingActor:
    def __init__(self):
        self.calls = []

    def action_mean(self, z, intent, prev):
        self.calls.append((z.clone(), intent.clone(), prev.clone()))
        return .2*z+.5*intent+.25*prev


class Model:
    def __init__(self):
        self.intent_actor = CountingActor()
        self.predictor = SimpleNamespace(pos_embedding=torch.zeros(1, 3))
        self.calls = []

    def goal_intent(self, z, goal, remaining):
        return goal-z

    def action_encoder(self, u):
        return u

    def rollout_one_step(self, z, u, past, size):
        self.calls.append((z.clone(), u.clone(), past.clone(), size))
        return (torch.cat((z, z[:, -1:]+u[:, None]), 1), torch.cat((past, u[:, None]), 1))


class ArrivalControlTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y, self.h = torch.randn(3, 7, 3, dtype=torch.float64,
                                            generator=torch.Generator().manual_seed(111))
        self.scalar = Readout("scale", (torch.tensor([-.25]),)*4)

    def test_new_commands_feed_raw_dynamics_and_history(self):
        model = Model()
        controls, predicted, inputs = plan(model, self.x, self.y, self.h, self.scalar, None)
        self.assertEqual((len(model.calls), len(model.intent_actor.calls)), (5, 5))
        raw, last = self.x, self.h
        for k, ((states, u, history, size), (z, intent, prev)) in enumerate(
                zip(model.calls, model.intent_actor.calls, strict=True)):
            self.assertEqual(size, 3)
            torch.testing.assert_close(states[:, -1], raw)
            torch.testing.assert_close(history[:, -1], last)
            torch.testing.assert_close(z, inputs[:, k])
            torch.testing.assert_close(z, .75*raw+.25*self.x)
            torch.testing.assert_close(intent, self.y-z)
            torch.testing.assert_close(prev, last)
            torch.testing.assert_close(u, controls[:, k])
            last = .2*z+.5*(self.y-z)+.25*last
            torch.testing.assert_close(u, last)
            raw = raw+last
            torch.testing.assert_close(predicted[:, k], raw)

    def test_intervention_timing_and_exact_identity(self):
        frozen = Readout.fitted("frozen", {}, "cpu")
        zero = Readout("scale", (torch.zeros(1),)*4)
        raw = plan(Model(), self.x, self.y, self.h, frozen, None)
        neutral = plan(Model(), self.x, self.y, self.h, zero, None)
        for a, b in zip(raw, neutral, strict=True):
            self.assertTrue(torch.equal(a, b))
        changed = plan(Model(), self.x, self.y, self.h, self.scalar, None)
        self.assertTrue(torch.equal(raw[0][:, 0], changed[0][:, 0]))
        self.assertFalse(torch.equal(raw[0][:, 1], changed[0][:, 1]))

    def test_prior_key_corresponds_to_specific_slots(self):
        g = torch.Generator().manual_seed(125)
        first = Path(self.x, torch.randn(7, 5, 3, generator=g, dtype=self.x.dtype),
                     torch.randn(7, 5, 3, generator=g, dtype=self.x.dtype))
        ar = [torch.tensor([0., 0., .5, .5])]+[None]*3
        controller = Readout("ring", tuple(ar))
        ix = torch.tensor([0, 3, 6])
        context = controller.retain(first).select(ix)
        a = plan(Model(), self.x[ix], self.y[ix], self.h[ix], controller, context)
        b = plan(Model(), self.x, self.y, self.h, controller, controller.retain(first))
        for small, full in zip(a, b, strict=True):
            torch.testing.assert_close(small, full[ix])
        c = plan(Model(), self.x[ix], self.y[ix], self.h[ix], controller, controller.retain(first).select(ix.flip(0)))
        self.assertFalse(torch.equal(a[0], c[0]))
        self.assertTrue(torch.equal(a[0][:, 0], c[0][:, 0]))

    def test_early_readout_stops_before_fourth_call(self):
        fits = {f"1_{k}_scale": {"coef": {"joint": [-.25]}} for k in range(1, 5)}
        readout = Readout.fitted("early_scale", fits, "cpu")
        _, raw, used = plan(Model(), self.x, self.y, self.h, readout, None)
        self.assertTrue(torch.equal(used[:, 3:], raw[:, 2:4]))
        self.assertFalse(torch.equal(used[:, 1:3], raw[:, :2]))
        with self.assertRaises(ValueError):
            readout.current(Path(self.x, raw, raw), None)

    def test_split_is_independent_of_old_episode_order_and_reset_seeds_are_unique(self):
        pool = np.arange(7500)
        lengths = np.arange(7500) % 150
        train, test = clean.allocate(pool, lengths)
        train2, test2 = clean.allocate(pool[::-1], lengths)
        self.assertEqual(len(set((d+i) for d in clean.DRAWS for i in range(100))), 4800)
        self.assertTrue(np.array_equal(train, train2) and np.array_equal(test, test2))
        self.assertEqual(len(np.unique(test)), 4800)
        self.assertGreater(int(lengths[test].min()), 25)
        self.assertFalse(np.intersect1d(train, test).size)
        with self.assertRaises(ValueError):
            clean.allocate(np.r_[pool, 3], lengths)

    def test_clustered_results_retain_early_successes(self):
        rows = []
        for w in (0, 42, 3072):
            rows.append(dict(source=1, start=0, weight=w, steps=22, direct=True))
            rows.append(dict(source=2, start=7, weight=w, steps=50, direct=False,
                             results=dict(frozen=dict(success=False, first_change=None),
                                          ring=dict(success=True, first_change=31))))
        measured = compare(rows, ("frozen", "ring"))
        self.assertEqual((measured["n"], measured["sources"], measured["direct_live_t30"]), (6, 2, 3))
        self.assertEqual(measured["methods"]["ring"]["rescued"], 3)
        self.assertEqual(measured["methods"]["ring"]["p"], .25)
        self.assertEqual(measured["methods"]["ring"]["delta"], .5)
        with self.assertRaises(ValueError):
            compare(rows[:-1], ("frozen", "ring"))


if __name__ == "__main__":
    unittest.main()
