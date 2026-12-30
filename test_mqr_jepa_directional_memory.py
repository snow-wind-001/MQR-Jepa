"""Causal and geometric checks for the local command-response model."""
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_secant_inputs as src
from mqr.jepa import directional_memory as dm


class DirectionalMemoryTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(9923)
        torch.manual_seed(83761)
        self.z = torch.randn(7, 7, 17, dtype=torch.double, generator=rng)
        self.u = torch.randn(7, 5, 10, dtype=torch.double, generator=rng)
        self.prev = torch.randn(7, 5, 2, dtype=torch.double, generator=rng)
        self.x = self.encode(self.z)
        self.q = dm.patterns(self.x)

    def encode(self, z):
        return dm.features(z[:, 0], z[:, 1], z[:, 2:], self.u, self.prev)

    def test_independent_latent_basis_and_translation(self):
        q, _ = torch.linalg.qr(torch.randn(7, 17, 17, dtype=torch.double))
        y = self.encode(self.z@q+torch.randn(7, 1, 17, dtype=torch.double))
        torch.testing.assert_close(self.x, y, atol=2.e-13, rtol=1.e-13)
        with self.assertRaises(ValueError):
            self.encode(self.z[..., :0])

    def test_each_rotation_preserves_norm_and_order_matters(self):
        for k in ("ring", "plane"):
            net = dm.DirectionalMemory(2, k).double()
            y = net(self.x, self.q)
            energy = y.state.square().sum(2)
            torch.testing.assert_close(energy, torch.full_like(energy, dm.STATE), rtol=0., atol=3.e-14)
            swap = net(self.x[:, [0, 2, 1, 3, 4]], self.q)
            if k == "plane":
                torch.testing.assert_close(y.state[:, 2:], swap.state[:, 2:], rtol=0., atol=3.e-15)
            else:
                self.assertGreater(float((y.state[:, 2:]-swap.state[:, 2:]).abs().max()), .02)

    def test_prefix_only_and_batch_isolation(self):
        mod = self.x.clone()
        mod[0] = -mod[0]
        mod[1:, 3:] = 5.
        for k in dm.KINDS:
            net = dm.DirectionalMemory(2, k).double()
            for ablation in (("keep", "reset", "swap") if k == "ring" else ("keep",)):
                for a, b in zip(net(self.x, self.q, ablation), net(mod, self.q, ablation), strict=True):
                    torch.testing.assert_close(a[1:, :2], b[1:, :2], rtol=0., atol=0.)

    def test_nontrivial_gradient_and_counterfactual_symmetry(self):
        for k in dm.KINDS:
            net = dm.DirectionalMemory(2, k).double()
            net.normalize_from(self.x)
            out = net(self.x, self.q)
            negative = net(self.x, -self.q)
            torch.testing.assert_close(out.slope, -negative.slope, rtol=0., atol=0.)
            torch.testing.assert_close(out.even, negative.even, rtol=0., atol=0.)
            self.assertEqual(tuple(out.slope.shape), (7, 4, 4, 2))
            loss = out.even.square().mean()+out.slope.square().mean()+out.base.square().mean()
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                and p.grad.abs().max() > 0. for p in net.parameters()))
            if k == "total":
                self.assertEqual(int(out.slope[:, -2:, 1:].count_nonzero()), 0)
            else:
                self.assertGreater(float(out.slope[:, -2:, 1:].detach().abs().max()), .001)

    def test_off_and_no_prediction_interventions(self):
        net = dm.DirectionalMemory(2, "commands").double()
        a = net(self.x, self.q)
        b = net(self.encode(self.z**2), self.q)
        for u, v in zip(a, b):
            self.assertTrue(torch.equal(u, v))
        with self.assertRaises(ValueError):
            net(self.x, self.q, "swap")
        with self.assertRaises(ValueError):
            net.eval().normalize_from(self.x)

    def test_no_early_stop_fabrication_or_double_counted_first_block(self):
        y = torch.randn(3, 5, 4, dtype=torch.double)
        y[:, 3:, 0] = y[:, 1:3, 0]
        valid = torch.ones_like(y, dtype=torch.bool)
        valid[0, 0, 1:] = False
        valid[1, 2, 2:] = False
        y[~valid] = torch.nan
        out = dm.contrasts(y, valid)
        self.assertEqual(int(out.single.sum()), 9)
        self.assertEqual(int(out.pair.sum()), 19)
        self.assertEqual(int(out.triple.sum()), 13)
        self.assertTrue(all(torch.isfinite(x).all() for x in out))
        self.assertTrue(out.pair[0, 1, 0] and not out.triple[0, 1, 0])
        y[0, 1, 0] += 1.
        with self.assertRaises(ValueError):
            dm.contrasts(y, valid)
        valid[0, 0, 2] = True
        with self.assertRaises(ValueError):
            dm.contrasts(y, valid)

    def test_odd_even_reconstruct_each_measured_progress(self):
        x, g = self.z[:, 0], self.z[:, 1]
        images = torch.randn(7, 5, 4, 17, dtype=x.dtype)
        images[:, 3:, 0] = images[:, 1:3, 0]
        out = dm.targets(x, g, images, x, g, images, torch.ones(7, 5, 4, dtype=torch.bool))
        for i, sign in ((1, 1), (2, -1)):
            measures = sum(dm.progress(x[:, None, None], g[:, None, None],
                                       images[:, i::2].transpose(1, 2), floor)
                           for floor in (.01, .001))*.5
            pred = out.base[..., None]+out.even+sign*out.odd
            torch.testing.assert_close(pred[out.triple], measures[out.triple])

    def test_command_identity_on_all_measured_arms_and_shapes(self):
        for task, d in (("cube", 5), ("pusht", 2)):
            axes, signs = src.series(task, True)
            nominal = np.random.default_rng(7021).normal(size=(len(axes), 5, 5*d)).astype(np.float32)
            tested = src.requests(nominal, axes, signs)
            idx = 1+(signs[:, None] == src.PATTERNS).all(2).argmax(1)
            u = torch.from_numpy(nominal)
            q = dm.patterns(u, torch.from_numpy(idx))
            for j in range(5):
                action = dm.revise(u, q, torch.from_numpy(axes), torch.full((len(u),), j))
                np.testing.assert_array_equal(action.numpy(), tested[:, j])
            with self.assertRaises(ValueError):
                dm.revise(u, q, torch.from_numpy(2*axes), torch.zeros(len(u), dtype=torch.long))

    def test_uncertain_fallback_and_sign_selection(self):
        slope = torch.tensor([[[0., 0.], [3., .2], [1., -2.]],
                              [[0., 0.], [-2., -.2], [.8, -1.]]])
        c = torch.zeros_like(slope)
        self.assertEqual(dm.choose(slope, c).choice.tolist(), [0, 0, 4])
        self.assertEqual(dm.choose(-slope, c).choice.tolist(), [0, 0, 3])
        self.assertEqual(dm.choose(slope, c, margin=1.2).choice.tolist(), [0, 0, 0])

    def test_parameter_counts(self):
        def count(k):
            return sum(p.numel() for p in dm.DirectionalMemory(5, k).parameters())
        basic = count("ring")
        for kind in ("plane", "sum", "last", "commands", "total"):
            self.assertEqual(count(kind), basic)
        self.assertGreater(count("gru"), basic)
        self.assertGreater(count("fifo"), basic)

    def test_ensemble_time_and_batch_axes_are_distinct(self):
        slopes = torch.randn(3, 7, 4, 2)
        c = torch.ones_like(slopes)*.08
        before = dm.rank(slopes, c)
        for j in range(7):
            one = dm.rank(slopes[:, j:j+1], c[:, j:j+1])
            for x, y in zip(before, one):
                self.assertTrue(torch.equal(x[j], y[0]))
        with self.assertRaises(ValueError):
            dm.rank(slopes[0], c[0])
        with self.assertRaises(ValueError):
            dm.DirectionalMemory(2).double()(self.x, self.q[:1])
        with self.assertRaises(ValueError):
            dm.DirectionalMemory(2).double()(self.x, self.q).project(self.x[:1, 0, :2])


if __name__ == "__main__":
    unittest.main()
