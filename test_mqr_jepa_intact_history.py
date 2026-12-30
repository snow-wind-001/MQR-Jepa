"""Causality and controls for real-history visual JEPA adaptation."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.mqr_jepa_intact_history import N, forecast, history_split
from mqr.jepa.intact_history import (
    FITS, OnlineVisualHistory, choose_growth, half_turn_towards, read_error_frame,
    residual_memory, unit, write_error_frame,
)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(814)
        self.sample = lambda *shape: torch.randn(*shape, dtype=torch.float64, generator=self.gen)

    def test_five_disjoint_splits_and_window_bounds(self):
        lengths = np.random.default_rng(24).integers(50, 101, 6500)
        split = history_split(lengths, {7, 8, 901})
        pools = [set(group) for group in (split.statistics, split.development, split.mixed, split.formal)]
        pools.append({e for e,t in split.starts})
        self.assertEqual(len(pools[-1]), N)
        self.assertTrue(all(0 <= t and t+50 < lengths[e] for e,t in split.starts))
        self.assertEqual(sum(map(len,pools)), len(lengths))
        self.assertEqual(set.union(*pools), set(range(len(lengths))))
        self.assertEqual(split, history_split(lengths, {7, 8, 901}))
        with self.assertRaises(ValueError):
            history_split(lengths[:1000], {9})

    def test_upstream_context_and_causal_forward_order(self):
        class Model:
            predictor = SimpleNamespace(pos_embedding=torch.zeros(1,3,4))
            def rollout_one_step(self, z, a, history, width):
                h = history.clone()
                h[:, -1] = a
                nxt = (z[:, -width:]+h[:, -width:]).sum(1, keepdim=True)
                return torch.cat([z,nxt], 1), torch.cat([h,a[:,None]], 1)
        z, commands = self.sample(3,6,4), self.sample(3,10,4)
        original = forecast(Model(), z, commands)
        for t in range(5):
            a = max(0, t-2)
            self.assertTrue(torch.equal(original["one_step"][:,t],
                                        (z[:,a:t+1]+commands[:,a:t+1]).sum(1)))
        torch.testing.assert_close(original["context"][:,0], (z[:,3:]+commands[:,3:6]).sum(1))
        torch.testing.assert_close(original["cold"][:,0], z[:,5]+commands[:,5])
        commands[:, -1] += 10.
        other = forecast(Model(), z, commands)
        self.assertTrue(torch.equal(original["one_step"], other["one_step"]))
        self.assertTrue(torch.equal(original["context"][:, :-1], other["context"][:, :-1]))
        with self.assertRaises(ValueError):
            forecast(Model(), torch.cat((z,z), 1), commands)

    def test_unit_radius_and_equivalent_normalized_sum(self):
        q = unit(self.sample(8, 13))
        for _ in range(250):
            u = self.sample(8, 12)
            by_rotation = half_turn_towards(q, u)
            bisect = unit(q+torch.nn.functional.pad(unit(u), (0,1)))
            torch.testing.assert_close(by_rotation, bisect, rtol=1e-11, atol=1e-11)
            q = by_rotation
        self.assertLess(float((q.norm(dim=1)-1.).abs().max()), 1e-11)
        self.assertTrue(torch.equal(half_turn_towards(q, torch.zeros_like(u)), q))
        antipode = torch.nn.functional.pad(-unit(u), (0,1))
        self.assertTrue(torch.equal(half_turn_towards(antipode, u), antipode))

    def test_competitors_equal_scale_and_order(self):
        history = self.sample(5,4,10)
        v = residual_memory(history)
        flipped = residual_memory(history[:, [0,2,1,3]])
        self.assertFalse(torch.allclose(v["ring"], v["swap"]))
        torch.testing.assert_close(v["ring"], flipped["swap"])
        torch.testing.assert_close(v["sum"], flipped["sum"])
        for value in v.values():
            torch.testing.assert_close(value.norm(dim=-1), history.square().sum(2).mean(1).sqrt())
        for value in residual_memory(torch.zeros_like(history)).values():
            self.assertFalse(torch.count_nonzero(value))

    def test_issued_batch_and_no_post_freeze_updates(self):
        learner = OnlineVisualHistory(device="cpu")
        z, one, future = self.sample(3,6,12), self.sample(3,5,12), self.sample(3,5,12)
        preds = learner.predict(z, one, future)
        for pred in preds.values():
            torch.testing.assert_close(pred, future[:,[0,2,4]], atol=0, rtol=0)
        with self.assertRaises(RuntimeError):
            learner.predict(z, one, future)
        with self.assertRaises(RuntimeError):
            learner.freeze()
        with self.assertRaises(ValueError):
            learner.observe(future)
        learner.observe(future[:,[0,2,4]] + .3*(z[:,-1:]-one[:,-1:]))
        before = learner.coefficients()
        self.assertTrue(torch.isfinite(before).all())
        self.assertFalse(torch.count_nonzero(before[0,:,-1]))
        self.assertGreater(float(before[FITS.index("recent"),0,2]), .1)
        learner.freeze()
        y = learner.predict(z, one, future)
        z[1:] *= -1
        y2 = learner.predict(z, one, future)
        for k in y:
            self.assertTrue(torch.equal(y[k][0], y2[k][0]))
        with self.assertRaises(RuntimeError):
            learner.observe(future[:,[0,2,4]])
        self.assertTrue(torch.equal(learner.coefficients(), before))

    def test_all_horizons_required_for_insertion(self):
        recent = torch.ones(8,3)
        self.assertTrue(choose_growth(recent, recent*.95))
        self.assertFalse(choose_growth(recent, recent*.999))
        err = .95*recent
        err[:3,2] = 1.
        self.assertFalse(choose_growth(recent, err))
        err[0,1] = float("nan")
        with self.assertRaises(ValueError):
            choose_growth(recent, err)

    def test_frame_independent_axes_and_interleaving(self):
        err, action = self.sample(7,4,12), self.sample(7,4,2)
        eye = torch.eye(2, dtype=torch.float64)
        for mode in ("ring", "swap", "misaligned"):
            frame = write_error_frame(err, action, mode)
            gram = frame.transpose(-1,-2) @ frame
            torch.testing.assert_close(gram, eye.expand_as(gram), rtol=0, atol=1e-12)
        order = [0,2,1,3]
        ring = write_error_frame(err, action, "ring")
        swap = write_error_frame(err, action, "swap")
        self.assertGreater(float((ring-swap).norm()), .01)
        torch.testing.assert_close(write_error_frame(err[:,order], action[:,order], "ring"), swap)
        torch.testing.assert_close(write_error_frame(err, action[:,order], "ring"),
                                   write_error_frame(err, action, "misaligned"))
        free = write_error_frame(err, action, "free")
        self.assertGreater(float(((free.transpose(-1,-2) @ free)-eye).norm()), .01)

    def test_two_axis_future_command_horizon(self):
        err, past = self.sample(4,4,11), self.sample(4,4,2)
        frame = write_error_frame(err, past, "ring")
        future = self.sample(4,5,2)
        before = read_error_frame(frame, err, future)
        future[:,3:] *= -1.
        after = read_error_frame(frame, err, future)
        self.assertTrue(torch.equal(before[:2], after[:2]))
        self.assertGreater(float((before[-1]-after[-1]).norm()), .1)
        self.assertFalse(torch.count_nonzero(read_error_frame(frame, err, torch.zeros_like(future))))
        learner = OnlineVisualHistory(device="cpu", multi_axis=True)
        z, o, f = self.sample(4,6,11), self.sample(4,5,11), self.sample(4,5,11)
        with self.assertRaises(ValueError):
            learner.predict(z, o, f)
        with self.assertRaises(ValueError):
            learner.predict(z, o, f, self.sample(4,10,5))
        command = self.sample(4,10,2)
        responses = learner.predict(z, o, f, command)
        self.assertIn("free", responses)
        self.assertIn("misaligned", responses)
        learner.observe(self.sample(4,3,11))
        learner.freeze()
        issued = learner.predict(z, o, f, command)
        command[:,8:] *= -3.
        changed = learner.predict(z, o, f, command)
        for name in responses:
            torch.testing.assert_close(issued[name][:,:2], changed[name][:,:2], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
