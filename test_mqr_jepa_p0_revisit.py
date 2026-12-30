"""P0 tests for actual update geometry, exact prefix replay, and resource accounting."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mqr.jepa.route_a_p0_memory import (
    MultiOrthoRingNet, P0OnlineArmRunner, P0ProtocolConfig, ServoOutcome,
    _collate_variable_u_batch,
)


def runner(name: str = "dynamic_noncomm_ortho_ring", capacity: int = 160) -> P0OnlineArmRunner:
    cfg = P0ProtocolConfig(replay_capacity=capacity)
    base = MultiOrthoRingNet(cfg, .3)
    return P0OnlineArmRunner(name, cfg, 241, .3, base.rings[0])


def fill(model, count=64):
    rng = np.random.default_rng(17)
    for i in range(count):
        ep = SimpleNamespace(delta_seq=rng.normal(size=(8 + i%3, 6)).astype(np.float32))
        side, _, _ = model.predict_episode(ep)
        model.observe_outcome_and_update(ep, ServoOutcome(side, True, True, False, 1, 0, .0, .0, ""),
                                         episode_idx=i, allow_structural_triggers=False)
    return ep


class RevisitTests(unittest.TestCase):
    def test_same_base_and_readout_initialization(self):
        a, b, c = runner(), runner("fixed_small_ortho_ring"), runner("fixed_final_ortho_ring")
        compare = lambda other: all(torch.equal(v, other.net.state_dict()[k])
                                    for k, v in a.net.state_dict().items())
        self.assertTrue(compare(b))
        self.assertTrue(compare(c))
        self.assertEqual(c.net.n_rings, 4)
        self.assertEqual(a.net.n_rings, 1)

    def test_actual_adam_displacement_orthogonal_after_weight_decay(self):
        model = runner()
        fill(model)
        model._commit_ogd_anchor()
        params = [(n, p) for n, p in model.net.readout.named_parameters() if p.requires_grad]
        before = torch.cat([p.detach().flatten() for _, p in params])
        basis = model.ogd_memories["readout"].snapshot()["basis"]
        self.assertGreater(basis.numel(), 0)
        torch.manual_seed(274)
        for _, p in params:
            p.grad = torch.randn_like(p)
        model._optimizer_step()
        step = torch.cat([p.detach().flatten() for _, p in params]) - before
        self.assertGreater(step.norm(), .001)
        self.assertLess((basis @ step).abs().max().item(), 2e-7)

    def test_restore_full_snapshot_and_protect_inactive_suffix(self):
        model = runner()
        fill(model)
        model._save_dynamic_checkpoint(63)
        before = {k: v.clone() for k, v in model.net.state_dict().items()}
        model.net.grow_ring(seed=1201)
        model._extend_optimizer_with_new_params()
        with torch.no_grad():
            for p in model.net.parameters():
                p.add_(.05)
        suffix = {k: v.clone() for k, v in model.net.state_dict().items() if k not in before}
        model._restore_prefix(model._checkpoints[1])
        for k, current in model.net.state_dict().items():
            torch.testing.assert_close(current, before[k] if k in before else suffix[k], rtol=0, atol=0)

    def test_switch_restores_old_weights_without_growth_or_refit(self):
        model = runner()
        ep = fill(model)
        before = model.predict_episode(ep)
        fingerprint = model._ring_digest(model.net.rings[0])
        model._save_dynamic_checkpoint(64)
        model.net.grow_ring(seed=1234)
        model._extend_optimizer_with_new_params()
        with torch.no_grad():
            for p in model.net.rings[0].parameters():
                p.add_(.2)
            for p in model.net.readout.parameters():
                p.zero_()
            # Make the current readout strictly worse than the saved prefix.
            model.replay.clear()
            for _ in range(32):
                model.replay.append((ep.delta_seq, float(before[0] > 0)))
            list(model.net.readout.parameters())[-1].fill_(-float(before[0]))
        for _ in range(64):
            model.replay.append((ep.delta_seq, float(before[0] > 0)))
        with patch.object(model, "_check_autonomous_capacity_trigger",
                          side_effect=model._try_wake_or_sleep_existing_rings):
            model.observe_outcome_and_update(ep, ServoOutcome(before[0], True, True, False, 1, 0, .0, .0, ""),
                                             episode_idx=159)
        self.assertEqual(model._deferred_ticks, 1)
        self.assertIsNotNone(model._pending_restore)
        model.predict_episode(ep, online=False)
        self.assertIsNotNone(model._pending_restore)
        self.assertEqual(model.net.n_active_rings, 1)
        self.assertEqual(model.net.n_rings, 2)
        self.assertEqual(model._ring_digest(model.net.rings[0]), fingerprint)
        self.assertEqual(model.predict_episode(ep), before)
        self.assertIsNone(model._pending_restore)
        event = model._sleep_wake_events[-1]
        self.assertEqual(event["first_prediction_sha256"], event["snapshot_sha256"])
        self.assertEqual(event["snapshot_age"], 95)
        self.assertEqual(model._sleep_wake_events[-1]["action"], "sleep_to_prefix")

    def test_replay_bytes_include_eviction_and_failed_delivery_is_uninformative(self):
        model = runner(capacity=4)
        ep = fill(model, count=14)
        info = model.resident_bytes_breakdown()
        size = sum(x.nbytes+4 for x, _ in model.replay)
        self.assertEqual(info["shared_replay_window_bytes"], size)
        self.assertEqual(info["total_resident_bytes"], info["non_replay_bytes"]+size)
        for i in range(100):
            model.observe_outcome_and_update(ep, ServoOutcome(1, False, False, True, 10, 0, 1., 0., ""),
                                             episode_idx=i+14)
        self.assertEqual(len(model.recent_outcomes), 14)
        self.assertEqual(model.feedback_used, 14)
        self.assertEqual(model._episodes_since_structural_change, 0)

    def test_padding_only_inserted_before_query(self):
        items = [(np.full((i, 6), i, dtype=np.float32), float(i>3)) for i in (3, 6)]
        items[0][0][-1] = 99
        x, y, lens = _collate_variable_u_batch(items)
        self.assertTrue((x[0, 2:-1] == 0).all())
        self.assertTrue((x[0, -1] == 99).all())
        self.assertEqual(lens.tolist(), [2, 5])

    def test_event_gru_uses_the_same_events_as_dense_gru_on_compacted_inputs(self):
        dense, sparse = runner("matched_gru"), runner("event_gru")
        torch.manual_seed(93)
        salient = torch.randn(4, 8, 6)
        sequence = torch.cat((salient[:, :4], torch.zeros(4, 19, 6), salient[:, 4:]), 1)
        expected = dense.net.forward_with_flops(salient)[0]
        actual = sparse.net.forward_with_flops(sequence)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(sparse.net.forward_with_flops(sequence[:1])[0],
                                   actual[:1], rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
