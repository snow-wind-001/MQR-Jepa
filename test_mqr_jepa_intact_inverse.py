"""Check causality and matched controls for E1 one-observation adaptation."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis.mqr_jepa_intact_inverse import command_change, operator
from experiments import mqr_jepa_intact_panel as panel
from mqr.jepa.intact_frame import FrameState, FrameWriter
from mqr.jepa.intact_inverse import MODES, InverseConfig, InverseFeedback, estimate


class InverseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.z = torch.zeros(2, 4, dtype=torch.float64)
        self.delta = torch.eye(4, dtype=torch.float64)[:2]
        self.basis = torch.eye(6, 2, dtype=torch.float64).expand(2, -1, -1).clone()
        self.prior = FrameState(self.z, self.delta, self.delta, self.z[:, :1], self.basis)

    def response(self, actual, mode="inverse_ring"):
        return estimate(self.prior, actual, self.delta[:, :2], InverseConfig(mode))

    def test_rank_one_damped_gain_and_nullspace(self) -> None:
        change, metrics = self.response(.75*self.delta)
        manual = torch.diag_embed(.5*.25/(1.+.05*2)*self.delta[:, :2])
        torch.testing.assert_close(change, manual)
        self.assertEqual(metrics["eligible"], [True, True])
        self.assertEqual(metrics["limited"], [False, False])
        torch.testing.assert_close(self.response(.75*self.delta, "inverse_parallel")[0], change)
        torch.testing.assert_close(self.response(.75*self.delta, "inverse_cross")[0], torch.zeros_like(change))
        torch.testing.assert_close(self.response(.75*self.delta, "inverse_reverse")[0], -change)
        self.assertEqual(int(self.response(self.delta)[0].count_nonzero()), 0)

    def test_common_scale_and_low_excitation(self) -> None:
        original = self.response(.7*self.delta, "inverse_sum")[0]
        self.prior.frame *= 7.
        torch.testing.assert_close(self.response(.7*self.delta, "inverse_sum")[0], original)
        self.prior.frame[:, :2] = 0.
        self.prior.frame[:, 2:4] = torch.eye(2)
        change, meta = self.response(.8*self.delta)
        self.assertEqual(meta["eligible"], [False, False])
        self.assertEqual(int(change.count_nonzero()), 0)
        self.assertGreater(self.response(.8*self.delta, "inverse_scalar")[0].sum(), 0.)

    def test_independent_float64_replay_all_controls(self) -> None:
        rng = np.random.default_rng(55391)
        for axes in (2, 3):
            z = rng.normal(size=(5, 7, 10))
            u = rng.normal(size=(5, 25, axes))
            obs = rng.normal(size=(5, 10))
            x, actions, actual = map(torch.from_numpy, (z, u, obs))
            results = {}
            for name in MODES:
                c = InverseConfig(name)
                writer = FrameWriter(x[:, 0], x[:, 1], axes, c.writer_config())
                for j in range(5):
                    writer.write(x[:, j+2], actions[:, 5*j:5*j+5])
                change, info = estimate(writer.seal(), actual, actions.mean(1), c)
                results[name] = change
                for i in range(5):
                    ref, meta = operator(z[i], u[i], obs[i], vars(c))
                    np.testing.assert_allclose(ref, change[i].numpy(), rtol=0., atol=1e-12)
                    self.assertEqual(meta["limited"], info["limited"][i])
                    self.assertLessEqual(np.linalg.norm(ref, 2), .35+1e-12)
            self.assertFalse(torch.allclose(results["inverse_ring"], results["inverse_swap"]))

    def test_first_plan_passthrough_and_private_slot_matrices(self) -> None:
        generator = torch.Generator().manual_seed(724)
        rand = lambda *shape: torch.randn(*shape, generator=generator)
        x = rand(4, 7, 18)
        scale = np.array([.1, 1., .3, .6, .4])
        mean = np.array([.2, -.3, .4, -.5, .6])
        plan = rand(4, 5, 25)
        adapter = InverseFeedback(InverseConfig("inverse_ring"), mean, scale)
        adapter.begin(x[:, 0], x[:, 1], 5, [7, 9, 10, 14])
        for i in range(5):
            adapter.write(x[:, i+2], plan[:, i])
        self.assertIsNone(adapter.correction)
        self.assertIs(adapter.finish(plan, [7, 9, 10, 14], {"forecast_bytes": 0}), plan)
        with self.assertRaises(ValueError):
            adapter.begin(rand(2, 18), x[:2, 1], 5, [10, 10])
        with self.assertRaises(ValueError):
            adapter.begin(rand(2, 18), x[:2, 1], 5, [10, 8])
        subset = [3, 0]
        actual = rand(2, 18)
        adapter.begin(actual, x[subset, 1], 5, [14, 7])
        correction = adapter.correction.clone()
        second = rand(2, 5, 25)
        for j in range(5):
            adapter.write(rand(2, 18), second[:, j])
        self.assertTrue(torch.equal(adapter.correction, correction))
        log = {"forecast_bytes": 0}
        emitted = adapter.finish(second, [14, 7], log)
        a = second.reshape(2, 25, 5).numpy()
        b = emitted.reshape(2, 25, 5).numpy()
        np.testing.assert_array_equal(a[:, :, 3:], b[:, :, 3:])
        for j, i in enumerate(subset):
            raw1 = plan[i].reshape(25, 5).numpy()*scale + mean
            op, _ = operator(x[i].numpy().astype(float), raw1[:, :3], actual[j].numpy(), vars(adapter.inverse))
            u = (a[j]*scale + mean)[:, :3]
            np.testing.assert_allclose((b[j]*scale + mean)[:, :3], u @ (np.eye(3)+op).T, atol=1e-6)
        with self.assertRaises(ValueError):
            adapter.begin(x[:1, 0], x[:1, 1], 5, [7])

    def test_trust_region_coordinate_angles_and_mixed_panel_rejection(self) -> None:
        op, summary = self.response(-10*self.delta)
        self.assertEqual(summary["limited"], [True, True])
        torch.testing.assert_close(torch.linalg.matrix_norm(op, ord=2), torch.tensor([.35, .35], dtype=op.dtype))
        a = np.array([[0., 1.], [0., 0.]])
        self.assertAlmostEqual(command_change(a, a[:, ::-1])["mean_degrees"], 90.)
        self.assertIsNone(command_change(a, np.zeros_like(a))["max_degrees"])
        with self.assertRaises(ValueError):
            InverseConfig("inverse_ring", max_relative=1.)
        with self.assertRaises(ValueError):
            panel.entrypoint(("inverse_swap", "replan_ring"))
        spec = panel.design("inverse_ring", ["inverse_parallel", "inverse_swap"], .5, .75, 12)
        self.assertEqual(panel.entrypoint(tuple(spec["modes"])), panel.INVERSE_PATH)
        self.assertEqual(panel.entrypoint(("inverse_swap",)), panel.INVERSE_PATH)
        self.assertEqual(spec["adapters"]["inverse_ring"], vars(InverseConfig("inverse_ring")))


if __name__ == "__main__":
    unittest.main()
