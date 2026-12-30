"""Ensure the frozen inverse and current-plus-history learning contracts agree."""
import unittest

import torch

from experiments import mqr_jepa_arrival_observer as study

ao = study.ao


class TestObserverTraining(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(64719)
        x = dict(original=torch.randn(19, 11, 8), cls=torch.randn(19, 11, 8),
                 command=torch.randn(19, 10, 10), prefix=torch.randn(19, 5, 8))
        self.coord = ao.Coordinates.fit(x["original"], x["cls"], x["command"],
                                       torch.tensor([.2, -.1]), torch.tensor([.95, 1.05])).float()
        self.x = study.representation(self.coord, x)

    def test_all_arms_first_update_and_frozen_basis(self):
        fixed = study.fit.hashes(self.coord)
        for mode in ao.MODES:
            net = ao.ArrivalObserver(mode, width=8, dim=6)
            opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001, foreach=False)
            first = study.step(net, self.coord, self.x, opt, 0)
            second = study.step(net, self.coord, self.x, opt, 1)
            self.assertEqual(first["encoder_grad"], 0., mode)
            self.assertGreater(second["visual_grad"], 0., mode)
            self.assertGreater(second["encoder_grad"], 0., mode)
            self.assertEqual(study.fit.hashes(self.coord), fixed)
            self.assertNotEqual(first["command"], second["command"], mode)

    def test_output_submission_before_target(self):
        net = ao.ArrivalObserver(width=8)
        pred, result = study.outputs(net, self.coord, self.x)
        old = study.losses(net, self.x, pred, result)
        altered = {k:v.clone() for k, v in self.x.items()}
        altered["visual"][:, 1:5] *= 7.
        altered["visual"][:, 6:10] += 100.
        altered["target"] += 4.
        p, r = study.outputs(net, self.coord, altered)
        self.assertTrue(torch.equal(p.predicted, pred.predicted))
        self.assertTrue(torch.equal(r.total, result.total))
        new = study.losses(net, altered, p, r)
        self.assertFalse(torch.equal(old["command"], new["command"]))
        self.assertFalse(torch.equal(old["observation"], new["observation"]))

    def test_teacher_loss_separate_from_controller_gradient(self):
        net = ao.ArrivalObserver("no_aux", width=8)
        p, result = study.outputs(net, self.coord, self.x)
        losses = study.losses(net, self.x, p, result)
        self.assertTrue(torch.equal(losses["total"], losses["command"]))
        losses["total"].backward()
        self.assertEqual(float(net.observation.weight.grad.abs().max()), 0.)
        self.assertGreater(float(net.output.weight.grad.norm()), 0.)

    def test_unchanged_observer_outputs_after_masking_teacher_endpoint(self):
        net = ao.ArrivalObserver("ring", width=8)
        p, _ = study.outputs(net, self.coord, self.x)
        self.x["visual"][:, 5:] = float("nan")
        other, action = study.outputs(net, self.coord, self.x)
        self.assertTrue(torch.equal(p.predicted, other.predicted))
        self.assertFalse(torch.isfinite(action.total).any())

    def test_isolated_branches_cannot_train_predictor_via_the_command_path(self):
        shared = None
        for mode in ao.ISOLATED:
            torch.manual_seed(129)
            net = ao.ArrivalObserver(mode, width=8)
            opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001, foreach=False)
            for i in range(3):
                study.step(net, self.coord, self.x, opt, i)
            pred, result = study.outputs(net, self.coord, self.x)
            if shared is not None:
                self.assertTrue(torch.equal(shared, pred.predicted))
            shared = pred.predicted
            net.zero_grad(set_to_none=True)
            result.total.sum().backward()
            self.assertIsNone(net.encoder.weight.grad)
            self.assertIsNone(net.observation.weight.grad)

    def test_linear_prediction_can_be_folded_when_both_paths_are_open(self):
        net = ao.ArrivalObserver(width=8, dim=6).double()
        for p in net.parameters():
            torch.nn.init.normal_(p, std=.2)
        x = {k:v.double() for k, v in self.x.items()}
        pred, result = study.outputs(net, self.coord.double(), x)
        w, bias = net.folded()
        v = x["visual"]
        merged = torch.cat((v[:, 10]-v[:, 5], v[:, 5]-pred.baseline[:, -1],
                            pred.memory[:, -1], result.past_error/5., x["known"][:, -1]), -1)
        corrected = 5.*torch.tanh(net.output(torch.tanh(merged @ w.T+bias)))
        torch.testing.assert_close(corrected, result.increment, atol=1.e-13, rtol=0.)


if __name__ == "__main__":
    unittest.main()
