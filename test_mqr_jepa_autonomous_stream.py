"""Offline integration tests for causal routing and attribution."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments import mqr_jepa_autonomous_stream as auto
from mqr.jepa.interaction_ring import MemoryBranch


class AutonomousTests(unittest.TestCase):
    def test_hidden_changes_and_novel_panel(self):
        for novel in (False, True):
            names = auto.schedule(18103, novel)
            self.assertEqual(names, auto.schedule(18103, novel))
            self.assertEqual(set(names), set(auto.NOVEL if novel else auto.g.SETTINGS))
            self.assertTrue(any(names[i-1] != names[i] and i % auto.BATCH for i in range(1, len(names))))
        self.assertFalse(set(auto.NOVEL) & set(auto.g.SETTINGS))

    def test_sparse_batch_and_mixed_readouts_are_row_local(self):
        x = torch.randn((4, 22), generator=torch.Generator().manual_seed(8))
        first, second = [MemoryBranch("ring", i) for i in (1, 2)]
        with torch.no_grad():
            first.projection.weight.copy_(torch.eye(16))
            second.projection.weight.copy_(-torch.eye(16))
        roster = (first, None, second, first)
        routed = auto.RoutedDelta(roster)
        out = routed.read(routed.write(x, routed.initial(4)))
        for i, b in enumerate(roster):
            if b is None:
                self.assertEqual(torch.count_nonzero(out[i]), 0)
            else:
                torch.testing.assert_close(out[i:i+1], b.read(b.write(x[i:i+1], b.initial(1))))

    def test_strict_reuse_requires_prior_deployment_same_condition_and_gap(self):
        root = MemoryBranch("ring", 1)
        old = MemoryBranch("ring", 2)
        head = MemoryBranch("ring", 3)
        head.cell = root.cell
        live = (old, head, old, old)
        routes = np.array([0, 1, 0, 0])
        flags = np.array([True, True, False, True])
        data = dict(commands=np.array(list("abcd")), success=torch.tensor([1, 1, 1, 1]).bool(),
                    wall=torch.tensor([0, 0, 0, 0]).bool())
        runs = {"online": data, "mask_return": dict(data, success=~data["success"])}
        past = set()
        first = auto.score_returns(["a"]*4, past, routes, flags, live, root, runs)
        self.assertEqual(first["ring"]["n"], 0)
        self.assertEqual(first["readout"]["n"], 0)
        second = auto.score_returns(["a", "a", "a", "b"], past, routes, flags, live, root, runs)
        self.assertEqual(second["ring"]["n"], 1)
        self.assertEqual(second["readout"]["n"], 1)

    def test_keys_need_only_completed_probe(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            model = auto.g.p1.BidirectionalMQRJEPAWorldModel(auto.g.p1.RouteAP1Config()).eval()
        root = MemoryBranch("ring", 11).requires_grad_(False)
        env = auto.g.p1.PushCubeV4Env(auto.g.p1.make_p1_env_config())
        e = auto.fixture(env, 18103, "medium_fast", 2)
        view = SimpleNamespace(obs_seq=e.obs_seq[:11], hist_actions=e.hist_actions[:10])
        sign = np.array([-1])
        np.testing.assert_array_equal(auto.query(model, [e], sign, root), auto.query(model, [view], sign, root))


if __name__ == "__main__":
    unittest.main()
