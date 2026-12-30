"""No-ID camera compensation, causal confirmation and frozen readout invariants."""
import math
import unittest

import torch

from mqr.jepa import camera_memory as memory


class CameraMemoryTest(unittest.TestCase):
    def setUp(self):
        self.start = torch.zeros(12, 39, dtype=torch.double)
        self.cold = memory.CameraBank.cold(self.start)
        self.stream = torch.Generator().manual_seed(257221)
        self.positive = self.observation(24.)
        self.negative = self.observation(-19.)

    def observation(self, degree, n=6):
        t = math.radians(degree)
        uv = torch.tensor([math.cos(t), math.sin(t)], dtype=torch.double).repeat(n, 1)
        return memory.observe(uv, self.start+degree)

    def test_signed_coordinate_recovery_and_preserved_norm(self):
        v = torch.randn(17, 25, 2, generator=self.stream, dtype=torch.double)
        angle = torch.linspace(-.8, .8, len(v), dtype=torch.double)
        u = memory.turn(v, angle)
        raw = memory.phase_evidence(v.sum(1), u.sum(1), .01)
        phi, keep = memory.valid(raw)
        self.assertTrue(keep.all())
        torch.testing.assert_close(phi, angle, atol=1.e-13, rtol=0.)
        torch.testing.assert_close(v.norm(dim=2), u.norm(dim=2), atol=1.e-13, rtol=0.)
        torch.testing.assert_close(memory.turn(u, -angle), v, atol=1.e-13, rtol=0.)

    def test_pending_cannot_influence_the_confirming_batch(self):
        proposal = self.cold.advance(self.positive)
        self.assertEqual(proposal.slots, self.cold.slots)
        raw = torch.tensor([[.9, .4]], dtype=torch.double)
        self.assertEqual(proposal.route(raw, self.start[:1])[0]["bank"].item(), 0.)
        confirmed = proposal.advance(self.positive)
        self.assertEqual(confirmed.active, 1)
        self.assertEqual(confirmed.route(raw, self.start[:1])[0]["bank"].item(), self.positive.angle)
        self.assertEqual(len(proposal.slots), 1)

    def test_failed_confirmation_expires_and_weak_evidence_abstains(self):
        b = self.cold.advance(self.positive)
        self.assertEqual(len(b.advance(self.negative).slots), 1)
        self.assertIsNone(b.advance(self.observation(24, 4)).pending)
        raw = torch.tensor([[0., 0.], [.001, .001], [0., 1.], [-1., 0.]], dtype=torch.double)
        self.assertFalse(memory.valid(raw)[1].any())
        self.assertFalse(b.advance(self.positive).route(raw, self.start[:4])[0]["bank"].any())
        weak = memory.observe(torch.vstack((torch.eye(2, dtype=torch.double),
                                             torch.zeros(8, 2, dtype=torch.double))), self.start)
        self.assertFalse(weak.accepted)

    def test_conflict_and_capacity(self):
        a = torch.tensor([[.7, .7], [.7, -.7]], dtype=torch.double)
        self.assertFalse(memory.observe(a.repeat(10, 1), self.start+1).accepted)
        bank = self.cold
        for x in (14., 30., -19., -35.):
            row = self.observation(x)
            bank = bank.advance(row).advance(row)
        self.assertEqual(len(bank.slots), 4)
        self.assertIsNone(bank.pending)

    def test_sleeping_version_and_matched_clear(self):
        a = self.cold.advance(self.positive).advance(self.positive)
        b = a.advance(self.negative).advance(self.negative)
        self.assertEqual(a.slots, b.slots[:2])
        raw = torch.tensor([[.9, .4], [.9, -.3], [1., 0.]], dtype=torch.double)
        turns, ids = b.route(raw, self.start[:3])
        self.assertEqual(ids[:, 0].tolist(), [1, 2, 0])
        self.assertEqual(ids[:, 2].tolist(), [1, 0, 0])
        self.assertEqual(turns["clear"][0].item(), 0.)
        self.assertEqual(turns["replace"][0].item(), turns["instant"][0].item())
        for k in ("clear", "replace"):
            self.assertTrue(torch.equal(turns[k][1:], turns["bank"][1:]))
        self.assertEqual(b.slots, b.advance(self.positive).slots)

    def test_only_border_and_rgb_queries_can_see_initial_appearance(self):
        b = self.cold.advance(self.positive).advance(self.positive)
        appearance = self.start[:3].clone()
        appearance[0, :3] = 24
        appearance[1, 3:] = 24
        _, ids = b.route(appearance.new_zeros(3, 2), appearance)
        self.assertFalse(ids[:, 0].any())
        self.assertEqual(ids[:, 3:].tolist(), [[1, 0], [0, 1], [0, 0]])

    def test_symmetric_magnitude_does_not_need_a_second_slot(self):
        b = self.cold.advance(self.positive)
        raw = torch.tensor([[.9, .4], [.9, -.4], [1., 0.]], dtype=torch.double)
        turns, _ = b.route(raw, self.start[:3])
        self.assertEqual(turns["symmetric"].tolist(), [self.positive.angle, -self.positive.angle, 0.])
        self.assertFalse(turns["bank"].any())
        b = b.advance(self.observation(23.))
        active = b.route(raw, self.start[:3])[0]["active_query"]
        self.assertEqual(active.tolist(), [b.slots[1].angle, 0., 0.])

    def test_matched_rank_and_rotation_free_branch(self):
        def random(*shape):
            return torch.randn(*shape, generator=self.stream)

        z, p, a = random(12, 8), random(12, 5, 8), random(12, 25, 2)
        heads, rows = memory.fit_readouts(z, p, a, 1.)
        for k in ("sum", "swap", "endpoint", "action_matched"):
            self.assertEqual(rows["adaptive"]["ranks"], rows[k]["ranks"])
        self.assertFalse(torch.equal(heads["adaptive"], heads["swap"]))
        row = memory.Feedback(z, p[:, -1], p[:, -1], random(12, 8), a, random(12, 25, 2), self.start, 1.)
        banks = {k: self.cold for k in memory.BANKS}
        res = memory.decide(row, heads, banks)
        self.assertEqual(len(res["physical"]), len(memory.ARMS))
        self.assertTrue(torch.equal(res["physical"][0], row.second))
        self.assertTrue(torch.equal(res["physical"][1], res["physical"][2]))
        self.assertFalse(res["radians"][0].any())
        self.assertTrue(torch.equal(res["physical"][1, :, :10], row.second[:, :10]))

    def test_peer_frames_and_feedback_are_not_inputs_to_query(self):
        b = self.cold.advance(self.positive).advance(self.positive)
        raw = torch.randn(12, 2, generator=self.stream, dtype=torch.double)
        base = torch.randn(12, 39, generator=self.stream, dtype=torch.double)
        turns, ids = b.route(raw, base)
        for j in range(len(raw)):
            one, other = b.route(raw[j:j+1], base[j:j+1])
            self.assertTrue(torch.equal(ids[j], other[0]))
            for k, value in turns.items():
                self.assertEqual(value[j].item(), one[k].item())

    def test_unrelated_feedback_cannot_change_any_controller_branch(self):
        def random(*shape):
            return torch.randn(*shape, generator=self.stream)

        heads = {k: random(8, 2).double() for k in memory.FAMILIES}
        bank = self.cold.advance(self.positive).advance(self.observation(23.))
        banks = {k: bank for k in memory.BANKS}
        observations = [random(12, 8) for _ in range(4)]
        observations.extend((random(12, 25, 2), random(12, 25, 2), random(12, 39)))
        prior = memory.decide(memory.Feedback(*observations, 1.), heads, banks)
        for x in observations:
            x[1:].copy_(100.*random(*x[1:].shape))
        updated = memory.decide(memory.Feedback(*observations, 1.), heads, banks)
        for k, value in prior.items():
            self.assertTrue(torch.equal(value[:, 0], updated[k][:, 0]), k)

    def test_repeated_source_cannot_confirm_its_own_proposal(self):
        from experiments.mqr_jepa_camera_memory import observations

        cells = {f"b{j}-front": dict(origins=[[e, 0] for e in range(100*j, 100*j+100)],
                                     draw=j, panel="validation" if j < 6 else "replication",
                                     weight=0, checkpoint=1, scale=2, original=f"b{j}") for j in range(12)}
        self.assertEqual(len(observations(cells, 0, "A"*12)), 12)
        cells["b2-front"]["origins"][0] = [177, 7]
        with self.assertRaises(ValueError):
            observations(cells, 0, "A"*12)

    def test_nonfinite_and_invalid_scales_rejected(self):
        with self.assertRaises(ValueError):
            memory.phase_evidence(self.start[:, :2], self.start[:, :2], 0.)
        with self.assertRaises(ValueError):
            self.cold.route(torch.full((12, 2), float("nan"), dtype=torch.double), self.start)
        with self.assertRaises(ValueError):
            memory.CameraBank.cold(self.start[:, :3])


if __name__ == "__main__":
    unittest.main()
