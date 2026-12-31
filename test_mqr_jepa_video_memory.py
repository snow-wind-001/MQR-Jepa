"""No-network timing, intervention and exposure tests for real video memory."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_video_memory as audit

run, vm = audit.run, audit.vm


class VideoMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(241)
        self.args = [torch.randn(7, n, d) for n, d in ((6, 192), (5, 10), (5, 192),
                                                       (5, 10), (5, 192))]
        self.x = vm.context(*self.args)
        self.scale = vm.fit_scale(self.x, torch.randn(7, 5, 192))
        self.data = vm.prepare(self.x, self.scale)

    def test_future_changes_do_not_change_earlier_predictions(self):
        for t in self.args[-2:]:
            t[-1, 2:] *= -4.
        altered = vm.prepare(vm.context(*self.args), self.scale)
        for a in vm.ARMS:
            net = vm.Predictor(a)
            y, w = net(self.data), net(altered)
            self.assertTrue(torch.equal(y[:-1], w[:-1]))
            self.assertTrue(torch.equal(y[-1, :2], w[-1, :2]))
            self.assertFalse(torch.equal(y[-1, 2:], w[-1, 2:]))

    def test_no_world_has_no_world_inputs(self):
        self.args[2] += 30.
        self.args[4] -= 5.
        x = vm.prepare(vm.context(*self.args), self.scale)
        for a, mode in (("ring", "mute_world"), ("no_world", "keep")):
            net = vm.Predictor(a)
            self.assertTrue(torch.equal(net(self.data, mode), net(x, mode)))

    def test_rotation_norm_and_order(self):
        x = torch.randn(12, 5, vm.WIDTH, dtype=torch.float64)
        h = vm.fold(x, "ring") + vm.initial(x)
        self.assertLess(float((h.square().sum(1)-48.).abs().max()), 1.e-12)
        for name in ("sum", "parallel"):
            torch.testing.assert_close(vm.fold(x, name), vm.fold(x.flip(1), name),
                                       atol=1.e-13, rtol=0.)
        self.assertGreater(float((vm.fold(x, "ring") - vm.fold(x.flip(1), "ring")).norm()), 1.)
        torch.testing.assert_close(vm.fold(x, "last"), vm.fold(x[:, -1:], "ring"))

    def test_candidate_endpoints_and_energy(self):
        rng = np.random.default_rng(808)
        u = rng.normal(size=(53, 5, 10)).astype("f")
        v, idx = audit.candidates(u, np.array([[.02, .01], [.4, .8]]))
        self.assertTrue((v == np.rint(v * run.GRID) / run.GRID).all())
        self.assertLessEqual(np.max(np.abs(v[np.arange(len(u)), idx]-u)), .5 / run.GRID)
        self.assertEqual(set(idx), set(range(4)))

    def test_no_label_from_current_or_later_batches(self):
        ids = np.repeat(np.arange(136), 2 + (np.arange(136) % 3))
        schedule = run.schedule(ids, 1, 0)
        self.assertEqual(len(schedule), 15)
        self.assertTrue((ids[schedule[0]] < 80).all())
        for k, step in enumerate(schedule[1:]):
            edge = 80 + 4*k
            self.assertTrue((ids[step] < edge+4).all())
            self.assertTrue((ids[step[:, :32]] >= edge).all())
            self.assertTrue((ids[step[:, 32:]] < edge).all())
        with self.assertRaises(ValueError):
            run.batches(ids[::-1], 0)

    @torch.no_grad()
    def test_explicit_replay(self):
        for arm in vm.ARMS:
            net = vm.Predictor(arm)
            for mode in (("keep",) + vm.INTERVENTIONS if arm == "ring" else ("keep",)):
                expected = audit.replay_model(net, self.data, mode)
                self.assertTrue(torch.equal(expected, net(self.data, mode)), arm + "/" + mode)
        with self.assertRaises(ValueError):
            net(self.data, "swap")


if __name__ == "__main__":
    unittest.main()
