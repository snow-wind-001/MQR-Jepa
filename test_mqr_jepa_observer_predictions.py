"""Guard assessment masks, control alignment and source-free deployment."""
import unittest

import numpy as np
import torch
from torch import nn

from experiments import mqr_jepa_observer_predictions as exp

ao = exp.ao


class TestRecordedArrival(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3367)
        self.src = dict(original=torch.randn(17, 11, 12), cls=torch.randn(17, 11, 12),
                        command=torch.randn(17, 10, 10), prefix=torch.randn(17, 5, 12))
        self.c = ao.Coordinates.fit(self.src["original"], self.src["cls"], self.src["command"],
                                    torch.tensor([.25, -.3]), torch.tensor([1.1, 2.4])).float()
        self.nets = {}
        for mode in ao.MODES:
            torch.manual_seed(8751)
            net = ao.ArrivalObserver(mode, width=12, dim=8)
            for p in net.parameters():
                nn.init.normal_(p, std=.08)
            self.nets[mode] = net.requires_grad_(False).eval()

    def predict(self):
        x = exp.observed(self.c, self.src["original"][:, ::5], self.src["cls"][:, ::5],
                         self.src["prefix"], self.src["command"][:, :5])
        return exp.submit(self.c, self.nets, x)

    def test_only_three_images_and_no_target_command_tensor(self):
        for stride, limit in ((1, 5), (5, 10)):
            with self.assertRaises(ValueError):
                exp.observed(self.c, self.src["original"][:, ::stride], self.src["cls"][:, ::stride],
                             self.src["prefix"], self.src["command"][:, :limit])

    def test_first_prediction_gradient_and_isolated_predictor(self):
        values = exp.study.representation(self.c, self.src)
        for mode in ("ring", "forecast_only"):
            checks = exp.connections(self.nets[mode], self.c, values)
            self.assertEqual(checks["first"] > 0, mode == "ring")

    def test_initial_gain_and_interventions(self):
        result, numerical = self.predict()
        self.assertLess(max(numerical["fold"]), 1.e-10)
        self.assertEqual(result["total"].shape, (17, len(exp.ARMS), 2))
        self.assertGreater(np.linalg.norm(result["total"][:, 0]-result["total"][:, 1]), 0.)
        def arm(name):
            return result["total"][:, exp.ARMS.index(name)]
        for name in ("ring_no_r_error", "ring_swap", "ring_reset", "ring_uncalibrated"):
            self.assertFalse(np.array_equal(arm("ring"), arm(name)), name)
        self.assertFalse(np.array_equal(arm("forecast_only"), arm("forecast_only_uncalibrated")))

    def test_no_teacher_commands_or_middle_images_in_forecast_or_control(self):
        original, _ = self.predict()
        for key in ("original", "cls"):
            self.src[key][:, 1:5] = float("nan")
            self.src[key][:, 6:10] = float("nan")
        self.src["command"][:, 5:] = float("nan")
        modified, _ = self.predict()
        for name in original:
            np.testing.assert_array_equal(original[name], modified[name], err_msg=name)

    def test_identical_calibration_required(self):
        self.nets["neither"].encoder.weight.add_(.2)
        with self.assertRaises(ValueError):
            self.predict()


if __name__ == "__main__":
    unittest.main()
