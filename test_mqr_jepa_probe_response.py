"""Offline invariants of the independent source probes, adapter and paired audit."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis.mqr_jepa_route_a_audit import check_comparisons, check_outcomes, family
from experiments import mqr_jepa_route_a_p1 as p1
from experiments.mqr_jepa_probe_response import trial
from experiments.mqr_jepa_source_ablation import independent_plans
from mqr.jepa.control_features import SourceScale, ridge_scores
from mqr.jepa.probe_adapt import ProbeSignals, ResponseConfig, SourceResponse, integrate_evidence, measure_probe


def signals(response: torch.Tensor) -> ProbeSignals:
    """Idealized additive predictor. Measured response depends only on the dominant command."""
    a = torch.tensor([[.5, 0.], [.5, 0.], [0., .75], [0., .75], [0., 0.]])
    a = a[None].expand(len(response), -1, -1)
    dy = a * response[:, None]
    vel = torch.cat([torch.zeros_like(dy[:, :1]), dy.cumsum(1)], 1)
    return ProbeSignals(a, vel, dy, dy, a, 0 * a, a, 0 * a)


class ProbeResponseTests(unittest.TestCase):
    def test_harmonic_readout_is_explicit_cosine_weighting(self):
        torch.manual_seed(1003)
        x = torch.randn(7, 10, 4, dtype=torch.double)
        ring = integrate_evidence(x, "ring")
        back = integrate_evidence(x, "reverse")
        torch.testing.assert_close(ring, integrate_evidence(x, "cosine"), rtol=0., atol=1e-13)
        torch.testing.assert_close(back, integrate_evidence(x.flip(1), "ring"), rtol=0., atol=1e-13)
        torch.testing.assert_close((back + ring) / 2, x.sum(1), rtol=0., atol=1e-13)

    def test_inverse_gain_is_bounded_and_neutral_at_source(self):
        source = signals(torch.ones(3, 2))
        target = signals(torch.tensor([[2., -1.], [.15, .9], [1., 1.]]))
        for memory in ("ring", "sum", "ema", "positive"):
            for signal in ("jepa", "latent", "velocity", "no_m"):
                model = SourceResponse.fit(source, ResponseConfig(signal=signal, memory=memory))
                estimate = model.estimate(target)
                expected = torch.tensor([[.25, -1], [2.6, 1.], [1., 1.]])
                torch.testing.assert_close(estimate.gain, expected)
                torch.testing.assert_close(estimate.apply(torch.ones(3, 2)), expected.clamp(-1, 1))
                torch.testing.assert_close(model.estimate(source).gain, torch.ones(3, 2), rtol=0., atol=0.)
                with self.assertRaises(ValueError):
                    estimate.apply(torch.ones(1, 2))

    def test_missing_axis_is_neutral_and_unexcited_reference_is_rejected(self):
        default = SourceResponse.fit(signals(torch.ones(2, 2)), ResponseConfig())
        data = signals(torch.zeros(2, 2))
        data.action[0, :, 1] = 0.
        self.assertFalse(default.estimate(data).enabled[0, 1])
        with self.assertRaises(ValueError):
            SourceResponse.fit(data, ResponseConfig())

    def test_no_cross_episode_or_future_information(self):
        torch.manual_seed(1004)
        model = p1.BidirectionalMQRJEPAWorldModel(p1.RouteAP1Config()).eval()
        o = torch.randn(4, 11, 16)
        a = torch.randn(4, 10, 2)
        before = measure_probe(model, o, a)
        a[1:] = -1
        o[1:] += 7
        a[0, 6:] = 0.
        o[0, 7:] = 0.
        after = measure_probe(model, o, a)
        for field in vars(before):
            torch.testing.assert_close(getattr(before, field)[0, :6], getattr(after, field)[0, :6],
                                       rtol=0., atol=0.)
        with self.assertRaises(ValueError):
            measure_probe(model, o[:, 1:], a)

    def test_exactly_paired_fixture_and_exclusion_from_estimator(self):
        env = p1.PushCubeV4Env(p1.make_p1_env_config())
        eps = [p1._build_probe_dynamics_episode(
            env, regime_name=reg, geom_seed=3109, phys_jitter_seed=2145+j, shift_split="nominal"
        ) for j, reg in enumerate(p1.ALL_REGIMES)]
        for attr in ("obs_seq", "proprio_seq"):
            self.assertEqual(len({getattr(ep, attr)[13:].tobytes() for ep in eps}), 1)
        self.assertEqual(len({ep.obs_seq[2:10].tobytes() for ep in eps}), 4)
        torch.manual_seed(93)
        model = p1.BidirectionalMQRJEPAWorldModel(p1.RouteAP1Config()).eval()
        goal = torch.tensor([.393, 0.])
        reference = trial(model, eps, goal)
        for ep in eps:
            ep.obs_seq[:, 10:12] += 1.
        relabeled = trial(model, eps, goal)
        for k, v in vars(reference).items():
            torch.testing.assert_close(v, getattr(relabeled, k), rtol=0, atol=0)
        clean = trial(model, eps)
        for ep in eps:
            ep.obs_seq[11:] = np.nan
            ep.nav_actions[:] = np.nan
            ep.hist_actions[10:] = np.nan
            ep.env_params.clear()
            ep.meta.clear()
        altered = trial(model, eps)
        for k, v in vars(clean).items():
            torch.testing.assert_close(v, getattr(altered, k), rtol=0, atol=0)
        for bad in (1e-4, np.nan):
            with self.assertRaises(ValueError):
                p1._stationary_reading(np.array([bad]), np.array([0.]))

    def test_real_zeros_are_not_missing_outcomes(self):
        check_outcomes([[0, 0], [0, 1], [1, 0]], 3, 1/3, 1/3)
        for bad in ([[1, 1]], [[0., np.nan]], [[0, .5]], [[2, 0]]):
            with self.assertRaises(ValueError):
                check_outcomes(bad, 1, bad[0][0])
        paired = family({"x": ([0., 0., 1.], [1., 1., 0.]), "y": ([1., 1., 1.], [0., 0., 0.])})
        self.assertEqual(paired["y"]["p_two"], .25)
        self.assertEqual(paired["y"]["p_holm"], .5)
        paired["y"]["p_holm"] = 0.
        with self.assertRaises(ValueError):
            check_comparisons(paired, 3)

    def test_sensor_normalization_folding_and_floor(self):
        torch.manual_seed(1005)
        obs = np.random.default_rng(211).normal(size=(6, 4)).astype(np.float32)
        obs[:, 2] = 0.
        record = p1.OnlineEpisodeRecord(obs, np.zeros((5, 2)), obs[-1], control_start=2)
        scale = SourceScale.fit([record])
        self.assertEqual(scale.scale[2], 1.)
        np.testing.assert_allclose(scale.mean, obs[2:-1].mean(0), atol=1e-7)
        layer = torch.nn.Linear(4, 8)
        expected = layer(torch.tensor(scale.transform(obs)))
        scale.fold_into(layer)
        torch.testing.assert_close(layer(torch.tensor(obs)), expected)
        np.testing.assert_array_equal(record.obs_seq, obs)
        with self.assertRaises(ValueError):
            SourceScale.fit([record], 0.)

    def test_independent_actions_and_train_only_readout(self):
        x = independent_plans(31, 8, 12)
        np.testing.assert_equal(x, independent_plans(31, 8, 12))
        self.assertLessEqual(np.abs(x).max(), 1.)
        z = torch.from_numpy(x).reshape(-1, 2)
        y = 2 * z + 3
        result = ridge_scores((z[:64], y[:64]), (z[64:], y[64:]))
        self.assertGreater(result["r2"], .999)
        perturbed = ridge_scores((z[:64], y[:64]), (z[64:], y[64:] + 100))
        self.assertGreater(perturbed["mse"], 9900.)


if __name__ == "__main__":
    unittest.main()
