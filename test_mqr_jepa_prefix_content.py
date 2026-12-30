"""Equal-clock interventions use synthetic histories only."""
import unittest

import numpy as np
import torch
from torch import nn

from analysis import mqr_jepa_prefix_content as audit
from experiments import mqr_jepa_prefix_content as run
from mqr.jepa import prefix_content as content
from mqr.jepa import predictor_history as history
from mqr.jepa.predictor_fusion import PredictorFusion
from test_mqr_jepa_predictor_fusion import ToyModel


class TestPrefixes(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24803)
        self.net = PredictorFusion("ring", width=12, action_dim=4, dim=8).double().eval()
        for p in self.net.parameters():
            nn.init.normal_(p, std=.17)
        self.model = ToyModel().double().eval()
        self.inputs = history.Prefix(torch.randn(7, 6, 12, dtype=torch.double),
                                     torch.randn(7, 5, 4, dtype=torch.double))
        self.donor = content.Early(self.inputs.z[:, :3].roll(1, 0), self.inputs.actions[:, :3].roll(1, 0))
        self.future = torch.randn_like(self.inputs.actions)
        self.goal = torch.randn_like(self.inputs.current)

    def test_preserve_clock_and_context(self):
        recent = history.HistoryPolicy(writes=2)
        before = history.forecast(self.model, self.net, self.inputs, self.future, recent)
        first = history.plan(self.model, self.net, self.inputs, self.goal, history.HistoryPolicy()).actions[:, 0]
        for name in content.CONDITIONS:
            p = content.replace_early(self.inputs, self.donor, name)
            self.assertTrue(torch.equal(p.z[:, 3:], self.inputs.z[:, 3:]))
            self.assertTrue(torch.equal(p.actions[:, 3:], self.inputs.actions[:, 3:]))
            after = history.forecast(self.model, self.net, p, self.future, recent)
            self.assertTrue(torch.equal(before, after))
            actions = history.plan(self.model, self.net, p, self.goal, history.HistoryPolicy()).actions
            self.assertTrue(torch.equal(first, actions[:, 0]))

    def test_no_further_information_in_angular_distance(self):
        d = content.trace(self.net, self.inputs)
        changed = content.trace(self.net, content.replace_early(self.inputs, self.donor, "support"))
        diff = (d-changed).norm(dim=2)
        torch.testing.assert_close(diff[:, 0], diff[:, 1], rtol=1.e-12, atol=1.e-12)
        self.assertGreater(float(diff[:, 1].detach().min()), .01)
        torch.testing.assert_close(d[:, 1], history.initialize(self.net, self.inputs,
                                   history.HistoryPolicy(), 2).h, rtol=0., atol=0.)

    def test_coordinate_implementation(self):
        params = {k: v.detach().numpy() for k,v in self.net.head.state_dict().items()}
        for name in ("own", "reverse", "repeat", "support"):
            p = content.replace_early(self.inputs, self.donor, name)
            independent = audit.rotate(p.z.numpy(), p.actions.numpy(), params)
            np.testing.assert_allclose(independent, content.trace(self.net, p).detach().numpy(),
                                       atol=1.e-13, rtol=1.e-13)

    def test_orthogonal_channels_and_reverse(self):
        x = self.inputs
        for method, zi, ui in (("support", True, True), ("support_images", True, False),
                               ("support_actions", False, True), ("own", False, False)):
            p = content.replace_early(x, self.donor, method)
            self.assertEqual(torch.equal(x.z, p.z), not zi)
            self.assertEqual(torch.equal(x.actions, p.actions), not ui)
        p = content.replace_early(x, self.donor, "reverse")
        self.assertTrue(torch.equal(p.z[:, :3], x.z[:, :3].flip(1)))
        self.assertTrue(torch.equal(p.actions[:, :3], x.actions[:, :3].flip(1)))
        p = content.replace_early(x, self.donor, "repeat")
        self.assertTrue(torch.equal(p.z[:, 0], x.z[:, 4]))

    def test_reject_excess_inputs(self):
        with self.assertRaises(ValueError):
            content.Early(self.inputs.z[:, :4], self.inputs.actions[:, :4])
        with self.assertRaises(ValueError):
            content.replace_early(self.inputs, self.donor, "extra")
        with self.assertRaises(ValueError):
            content.replace_early(history.Prefix(self.inputs.z[:, 1:], self.inputs.actions[:, 1:]),
                                  self.donor, "support")
        with self.assertRaises(ValueError):
            content.trace(PredictorFusion("last"), self.inputs)

    def test_support_donors_are_unique(self):
        d = np.concatenate([run.support_indices(0, 147), run.support_indices(147, 204)])
        self.assertEqual(len(set(d)), 351)
        self.assertEqual(d[0], 19)
        self.assertLess(int(d.max()), 558)
        with self.assertRaises(ValueError):
            run.support_indices(147, 205)

    def test_donor_assignment_ignores_continuation(self):
        rng = np.random.default_rng(48939)
        def create(n, first):
            return dict(z=rng.normal(size=(n,11,9)), actions=rng.normal(size=(n,10,4)),
                        starts=np.column_stack([first+np.arange(n)//10, np.arange(n)]))
        query, bank = create(147,80), create(558,0)
        bank["z"][7, 3] = query["z"][3, 3]
        bank["z"][8, 3] = query["z"][3, 3]
        alt = run.make_sources(query, bank, 0)
        self.assertEqual(alt["positions"][3, 1], 7)
        np.testing.assert_array_equal(alt["positions"], audit.positions(query, bank, 0))
        for d in (query, bank):
            d["z"][:, 4:] = np.nan
            d["actions"][:, 3:] = np.nan
        new = run.make_sources(query, bank, 0)
        for k in alt:
            if k == "positions":
                np.testing.assert_array_equal(alt[k], new[k])
            else:
                for old, after in zip(alt[k], new[k]):
                    np.testing.assert_array_equal(old, after)


if __name__ == "__main__":
    unittest.main()
