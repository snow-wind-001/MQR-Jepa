"""Offline regression tests for Route A's temporal and paired evaluation contract."""

import unittest

import numpy as np
import torch

from experiments.mqr_jepa_route_a_p1 import exact_paired_stats
from mqr.jepa.route_a_p1_bidirectional import (
    BidirectionalMQRJEPAWorldModel,
    OnlineEpisodeRecord,
    RouteAP1Config,
    _compute_batch_losses,
    _control_windows,
    collate_episode_records,
    compute_multistep_jepa_errors,
    prediction_origin_mask,
)


def episode(length: int, start: int, reset: int | None = None) -> OnlineEpisodeRecord:
    return OnlineEpisodeRecord(
        obs_seq=np.zeros((length + 1, 16), np.float32),
        act_seq=np.ones((length, 2), np.float32),
        goal_obs=np.zeros(16, np.float32),
        control_start=start,
        reset_boundary_step=reset,
    )


class _Increment:
    def predict_next(self, z, memory, action):
        return z + memory + action


class RouteATimeTests(unittest.TestCase):
    def test_subsampling_only_restricts_origins(self):
        batch = collate_episode_records([episode(32, 16, 11), episode(22, 8, 3), episode(4, 1)])
        valid = batch["valid_mask"].bool()
        z = torch.zeros((3, 33, 2))
        for stride in (1, 2, 3, 5):
            starts = prediction_origin_mask(batch, stride)
            results = compute_multistep_jepa_errors(
                _Increment(), z, torch.ones_like(z), batch["act_seq"], valid,
                origin_mask=starts,
            )
            counts = _control_windows(batch, stride)
            for h, (mse, actual, pred) in results.items():
                all_origins, control_origins = [], 0
                for row, cs in zip(valid.tolist(), batch["control_starts"].tolist()):
                    eligible = [t for t in range(len(row) - h + 1)
                                if (t < cs or (t - cs) % stride == 0) and all(row[t:t + h])]
                    all_origins.append(len(eligible))
                    control_origins += sum(t >= cs for t in eligible)
                self.assertEqual(actual.tolist(), all_origins)
                self.assertEqual(counts[h], control_origins)
                self.assertTrue((pred == 2 * h).all())
                self.assertTrue((mse[actual > 0] == (2 * h) ** 2).all())
        self.assertGreater(_control_windows(batch, 2)[5], 0)
        with self.assertRaises(ValueError):
            prediction_origin_mask(batch, 0)

    def test_missing_successor_and_empty_horizons(self):
        ep = episode(1, 0)
        batch = collate_episode_records([ep])
        z = torch.zeros(1, 2, 2)
        values = compute_multistep_jepa_errors(
            _Increment(), z, z, batch["act_seq"], batch["valid_mask"], horizons=(3, 5)
        )
        self.assertEqual(set(values), {3, 5})
        self.assertEqual(tuple(values[5][2].shape), (0, 2))
        ep.obs_seq = ep.obs_seq[:-1]
        with self.assertRaises(ValueError):
            collate_episode_records([ep])

    @torch.no_grad()
    def test_online_is_causal_and_matches_batched_replay(self):
        torch.manual_seed(521)
        model = BidirectionalMQRJEPAWorldModel(RouteAP1Config()).eval()
        obs, actions = torch.randn(3, 11, 16), torch.randn(3, 10, 2)
        base = model.forward_sequence(obs, actions)
        model.grow_ring(seed=527)
        rollout = model.forward_sequence(obs, actions)
        torch.testing.assert_close(base["m_seq"], rollout["m_seq"], rtol=0, atol=0)
        state = model.reset_online_state(3)
        for t in range(11):
            prev = torch.zeros(3, 2) if t == 0 else actions[:, t - 1]
            _, _, state, _ = model.step_online_rings(obs[:, t], prev, state)
            torch.testing.assert_close(state.m_t, rollout["m_seq"][:, t], rtol=1e-5, atol=1e-6)
        actions[:, 4:] += 8
        obs[:, 5:] -= 9
        changed = model.forward_sequence(obs, actions)
        for k in ("m_seq", "delta_jepa_seq", "d_seq"):
            torch.testing.assert_close(changed[k][:, :5], rollout[k][:, :5], rtol=0, atol=0)

    def test_single_seed_is_descriptive_only(self):
        stat = exact_paired_stats([0.75], [0.5])
        self.assertEqual(stat["delta_mean"], 0.25)
        self.assertIsNone(stat["ci95"])
        self.assertIsNone(stat["p_two"])
        self.assertEqual(exact_paired_stats([1., 1.], [0., 0.])["p_two"], 0.5)
        with self.assertRaises(ValueError):
            exact_paired_stats([], [])

    def test_padding_cannot_change_source_loss_or_gradients(self):
        torch.manual_seed(43)
        model = BidirectionalMQRJEPAWorldModel(RouteAP1Config()).train()
        early, late = episode(6, 2), episode(13, 2)
        early.is_expert, early.success, early.delivered = True, 1., 1.
        rng = np.random.default_rng(234)
        for ep in (early, late):
            ep.obs_seq[:] = rng.standard_normal(ep.obs_seq.shape)
        batch = collate_episode_records([early, late])

        def loss_grad():
            torch.manual_seed(44)
            model.zero_grad(set_to_none=True)
            loss, _ = _compute_batch_losses(model, batch)
            loss.backward()
            grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
            self.assertTrue(torch.isfinite(grad).all())
            return loss.detach(), grad

        loss, grad = loss_grad()
        batch["obs_seq"][0, 7:] = -5.
        batch["act_seq"][0, 6:] = 2.5
        changed_loss, changed_grad = loss_grad()
        torch.testing.assert_close(changed_loss, loss, rtol=0, atol=0)
        torch.testing.assert_close(changed_grad, grad, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
