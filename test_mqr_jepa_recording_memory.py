"""Causality, order and online solve checks for the UR5 recording readout."""
import unittest

import torch

from mqr.jepa import recording_memory as m


class RecordingMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73791)
        self.z, self.past, self.forecast = [torch.randn(*s, dtype=torch.double) for s in
                                           ((16, 6, 12), (16, 25, 2), (16, 5, 12))]
        self.prefix = m.Prefix(self.z, self.past, self.forecast)
        self.x = torch.randn(23, 8, dtype=torch.double)
        self.y = torch.randn(23, 9, dtype=torch.double)
        self.ids = torch.tensor([1, 1, 2, 3, 3, 4, 4])

    def test_unit_and_noncommuting(self):
        x = self.prefix.raw_events()
        state = m.encode(x, "ring").reshape(16, 12, 4)
        torch.testing.assert_close(state.norm(dim=-1), torch.ones_like(state[..., 0]), atol=1.e-14, rtol=0.)
        for mode in ("sum", "plane", "last", "ring"):
            error = (m.encode(x, mode) - m.encode(x[:, [0, 2, 1, 3, 4]], mode)).abs().max()
            if mode == "ring":
                self.assertGreater(error, .01)
            else:
                self.assertLess(error, 1.e-14)

    def test_preserves_inner_product(self):
        v = self.x[:, :3, None].repeat(1, 1, 3)
        a = self.y[:, None, :4].expand(-1, 3, -1)
        b = self.y[:, None, 4:8].expand_as(a)
        torch.testing.assert_close((m.rotation(a, v) * m.rotation(b, v)).sum(-1), (a*b).sum(-1))

    def test_real_history_only(self):
        with self.assertRaises(ValueError):
            m.Prefix(self.z[:, :5], self.past, self.forecast)
        with self.assertRaises(ValueError):
            m.Prefix(self.z, self.past[:, :20], self.forecast)
        with self.assertRaises(ValueError):
            self.prefix.prediction(self.past[:, :10], self.z[:, 0])
        with self.assertRaises(ValueError):
            self.prefix.policy(self.z[:, :2])

    def test_batched_inputs_independent_of_neighbors(self):
        terms = self.prefix.policy(self.z[:, 0])
        stats = m.Support.fit(self.prefix, terms)
        row = m.Prefix(self.z[:1], self.past[:1], self.forecast[:1])
        for mode in m.MEMORIES:
            torch.testing.assert_close(stats.inputs(row, row.policy(self.z[:1, 0]), mode),
                                       stats.inputs(self.prefix, terms, mode)[:1])
        ring = stats.inputs(self.prefix, terms, "ring")
        self.assertLessEqual(float(ring.norm(dim=1).max()), 3.00000001)
        self.assertGreater(float((stats.inputs(self.prefix, terms, "ring", "swap")-ring).abs().max()), .001)

    def test_no_prediction_is_blind(self):
        p = self.prefix
        terms = p.prediction(self.past, self.z[:, 0])
        support = m.Support.fit(p, terms)
        changed = m.Prefix(p.frames, p.past, -p.forecasts)
        altered = changed.prediction(self.past, self.z[:, 1])
        for mode in ("no_jepa", "ring"):
            diff = support.inputs(p, terms, mode) - support.inputs(changed, altered, mode)
            self.assertEqual(bool(diff.abs().max() == 0.), mode == "no_jepa")

    def test_matches_full_refit_with_delayed_targets(self):
        learner = m.StreamingKernel(self.x[:9], self.y[:9])
        initial = learner.nbytes()
        truth, sham = self.y[:9], self.y[:9]
        center = truth.mean(0)
        for j, at in enumerate((9, 16)):
            out = learner.submit(j, self.x[at:at+7])
            for key, y in (("online", truth), ("wrong", sham), ("frozen", self.y[:9])):
                train = self.x[:len(y)]
                k = m.kernel(train, train) + m.REGULARIZATION * torch.eye(len(train), dtype=train.dtype)
                ref = center + m.kernel(self.x[at:at+7], train) @ torch.linalg.solve(k, y-center)
                torch.testing.assert_close(out[key], ref, atol=1.e-12, rtol=1.e-12)
            green = self.y[at:at+7]
            truth = torch.cat((truth, green))
            sham = torch.cat((sham, green[m.permute_targets(self.ids)]))
            learner.reveal(j, green, self.ids)
        self.assertGreater(learner.nbytes(), initial)

    def test_labels_only_change_later_batches(self):
        a, b = (m.StreamingKernel(self.x[:9], self.y[:9]) for _ in range(2))
        xa = self.x[9:16].clone()
        u = a.submit(0, xa)
        xa.zero_()
        v = b.submit(0, self.x[9:16])
        a.reveal(0, self.y[9:16], self.ids)
        b.reveal(0, -self.y[9:16], self.ids)
        for key in u:
            torch.testing.assert_close(u[key], v[key])
        u, v = a.submit(1, self.x[16:]), b.submit(1, self.x[16:])
        torch.testing.assert_close(u["frozen"], v["frozen"])
        self.assertFalse(torch.allclose(u["online"], v["online"]))

    def test_duplicate_or_mistimed_submission_rejected(self):
        obj = m.StreamingKernel(self.x[:9], self.y[:9])
        with self.assertRaises(ValueError):
            obj.reveal(0, self.y[9:16], self.ids)
        obj.submit(0, self.x[9:16])
        with self.assertRaises(ValueError):
            obj.submit(0, self.x[9:16])
        with self.assertRaises(ValueError):
            obj.reveal(1, self.y[9:16], self.ids)
        obj.reveal(0, self.y[9:16], self.ids)
        with self.assertRaises(ValueError):
            obj.reveal(0, self.y[9:16], self.ids)

    def test_strict_label_mismatch(self):
        p = m.permute_targets(self.ids)
        self.assertTrue(bool((self.ids[p] != self.ids).all()))
        self.assertEqual(p.unique().numel(), len(self.ids))
        for ids in (self.ids.flip(0), torch.tensor([1, 1, 1, 2])):
            with self.assertRaises(ValueError):
                m.permute_targets(ids)

    def test_mismatched_change_retains_starting_frame(self):
        obj = m.StreamingKernel(self.x[:9], self.y[:9], change_control=True)
        obj.submit(0, self.x[9:16])
        y = self.y[9:16]
        z = y - .25
        with self.assertRaises(ValueError):
            obj.reveal(0, y, self.ids)
        obj.reveal(0, y, self.ids, z)
        proposal = obj.submit(1, self.x[16:])
        torch.testing.assert_close(proposal["online"], proposal["wrong_change"])
        self.assertFalse(torch.allclose(proposal["online"], proposal["wrong"]))


if __name__ == "__main__":
    unittest.main()
