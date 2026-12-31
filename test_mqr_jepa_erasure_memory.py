"""Deterministic, offline invariants for the frozen LeWM motion experiment."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_erasure_training as audit
from mqr.jepa import erasure_memory as mem


class TestMotionMemory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8254)
        self.stats = torch.tensor([[.02, -.03], [.85, .87]])
        self.z = torch.randn(4, 81, 192)
        self.u = torch.randn(4, 81, 2)
        self.empty = torch.randn(1, 192)

    def test_permitted_views_are_owned_and_future_blind(self):
        chart = mem.Coordinates()
        for span in (2, 6, 10):
            view = mem.planner_view(self.z, self.u, self.empty, span)
            fake, u = self.z.clone(), self.u.clone()
            i = 55 - (span + 1) * 5
            fake[:, :i], fake[:, i+6:80] = torch.nan, torch.nan
            u[:, :i], u[:, 55:] = torch.inf, torch.nan
            other = mem.planner_view(fake, u, self.empty, span)
            for x, y in zip((*view.past, view.goal), (*other.past, other.goal)):
                self.assertTrue(torch.equal(x, y))
            self.assertTrue(torch.equal(view.past.images[:, 1], self.z[:, i + 5]))
            self.assertTrue(torch.equal(view.past.blocks[:, -1, -1], self.u[:, 54]))
            fake.fill_(0.)
            u.fill_(0.)
            self.assertTrue(torch.equal(view.past.blocks, other.past.blocks))
            for name in mem.ARMS:
                model = mem.Observer(name)
                a = model.infer(chart, view.past, self.empty, self.stats)
                b = model.infer(chart, other.past, self.empty, self.stats)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))

    def test_pair_rotations_preserve_norm_and_distinguish_order(self):
        h, a, b = [torch.randn(6, n, dtype=torch.double) for n in (128, 64, 64)]
        y = mem.turn(mem.turn(h, a), b, shifted=True)
        torch.testing.assert_close(h.norm(dim=1), y.norm(dim=1), atol=2e-14, rtol=0)
        undo = mem.turn(mem.turn(y, -b, shifted=True), -a)
        torch.testing.assert_close(undo, h, atol=2e-14, rtol=0)
        self.assertGreater((y - mem.turn(mem.turn(h, b, shifted=True), a)).norm().item(), 1.)
        torch.testing.assert_close(mem.turn(mem.turn(h, a), b), mem.turn(h, a+b))

    def test_independent_nonlinear_updates(self):
        for name in mem.ARMS:
            model = mem.Observer(name).double()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(.01 * torch.randn_like(p))
                x = torch.randn(8, 128, dtype=torch.double)
                u = torch.randn(8, 5, 2, dtype=torch.double)
                torch.testing.assert_close(model.advance(x, u), audit.direct_step(model, x, u),
                                           atol=1.e-13, rtol=0.)

    def test_identical_bias_at_initialization_and_gru_size(self):
        models = {k:mem.Observer(k).double() for k in mem.ARMS}
        n = audit.training.parameters
        self.assertLess(abs(n(models["ring"]) - n(models["gru"])), 32)
        self.assertEqual(n(models["ring"]), n(models["add"]))
        view = mem.raw_controls(self.u[:, :50].reshape(4, 10, 5, 2), self.stats).double()
        x = torch.randn(4, 2, dtype=torch.double)
        start = models["ring"].lift(x)
        target = models["ring"].lift(x + view.sum((1, 2))/20.)
        for model in models.values():
            h = start
            for block in view.unbind(1):
                h = model.advance(h, block)
            torch.testing.assert_close(h, target, atol=2.e-13, rtol=0.)
            self.assertTrue(torch.equal(h, model.advance(h, torch.zeros_like(block))))

    def test_seen_state_precedes_submission_and_implicit_reset(self):
        model, chart = mem.Observer("ring"), mem.Coordinates()
        view = mem.planner_view(self.z, self.u, self.empty, 6, visible=True)
        _, y = model.infer(chart, view.past, self.empty, self.stats)
        self.assertTrue(torch.equal(y, self.z[:, 55]))
        bad = view.past.images.clone()
        bad[:, 0] = self.empty
        with self.assertRaises(ValueError):
            model.infer(chart, mem.Prefix(bad, view.past.blocks), self.empty, self.stats)
        u = view.past.blocks.clone()
        before = model.trajectory(chart(view.past.images[:, :-1]), torch.ones(4, 7, 1, dtype=torch.bool), u)
        u[:, 5:] *= 2
        after = model.trajectory(chart(view.past.images[:, :-1]), torch.ones(4, 7, 1, dtype=torch.bool), u)
        self.assertTrue(torch.equal(before[:, :5], after[:, :5]))
        self.assertFalse(torch.equal(before[:, 5:], after[:, 5:]))

    def test_no_hidden_input_gradients(self):
        coord = torch.randn(4, 10, 2, requires_grad=True)
        seen = (torch.arange(10) < 2)[None, :, None].expand(4, -1, -1)
        net = mem.Observer("ring")
        y = net.trajectory(coord, seen, self.u[:, :50].view(4, 10, 5, 2))
        y[:, -1, 0].sum().backward()
        self.assertGreater(coord.grad[:, 1].abs().sum().item(), .01)
        self.assertFalse(coord.grad[:, 2:].any())
        self.assertGreater(net.transport[-1].weight.grad.abs().sum().item(), 0.)

    def test_training_bank_boundaries(self):
        lengths = np.array([51, 56, 81, 51, 77], dtype=np.int64)
        for seed in audit.training.SEEDS:
            seq = audit.training.schedule(lengths, seed, 1)
            audit.sampling(lengths, seed, 1, seq)
            seq[1][0][0, 0] = 1
            with self.assertRaises(ValueError):
                audit.sampling(lengths, seed, 1, seq)

    def test_raw_scale_and_zero_motion_consistency(self):
        inp = torch.randn(4, 10, 5, 2)
        p = torch.cat((torch.zeros(4, 1, 2), inp.sum(2).cumsum(1)/20.), 1)
        self.assertLess(float(mem.motion_loss(p-p.mean((0,1)), inp)), 1e-12)
        self.assertTrue(torch.equal(mem.raw_controls((inp-self.stats[0])/self.stats[1], self.stats) > 1.,
                                    torch.zeros_like(inp, dtype=torch.bool)))


if __name__ == "__main__":
    unittest.main()
