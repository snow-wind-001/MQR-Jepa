import unittest

import numpy as np
import torch

from analysis import mqr_jepa_projection_precision as precision


class ProjectionTest(unittest.TestCase):
    def test_both_sides_of_binade(self):
        prior = np.asarray([1024., 1024., -1024., -1024.], dtype=np.float32)
        delta = np.asarray([6.e-5, -6.e-5, 6.e-5, -6.e-5], dtype=np.float32)
        target = prior.astype(float)+delta
        report = precision.decompose(prior+delta, prior, delta, target)
        self.assertGreater(report["original"], precision.LIMIT)
        self.assertEqual(report["exceeded"], 2)
        self.assertEqual(report["correction"], 0.)
        self.assertEqual(report["outside"], 0.)

    def test_detect_preadd_error_despite_correct_rounding(self):
        prior = np.array([1024.], dtype=np.float32)
        delta = np.array([4.e-5], dtype=np.float32)
        self.assertTrue(np.array_equal(prior, prior+delta))
        with self.assertRaisesRegex(ValueError, "pre-addition"):
            precision.decompose(prior, prior, delta, prior.astype(float))

    def test_wrong_rounding_rejected(self):
        x = np.array([1., -1.], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "rounded"):
            precision.decompose(np.nextafter(x, np.float32(0.)), x, x*0, x.astype(float))

    def test_hook_reconstruction(self):
        torch.manual_seed(5811)
        current = torch.randn(4, 7, 192)
        nominal = torch.randn_like(current)*10.
        actions = torch.randn(4, 7, 10)
        for kind in ("gru", "ring", "instant", "frozen"):
            model = precision.MotionMemory(kind)
            if model.recurrent is not None:
                torch.nn.init.normal_(model.recurrent.output.weight, std=.02)
            params = precision.original.study.storage.state(model)
            for method in ("keep", "off", "current", "reset", "swap"):
                effect = precision.increments(current, actions, nominal, params, kind, method)
                predicted, _ = precision.audit.ref.rebuild(current.numpy(), actions.numpy(),
                                                           nominal.numpy(), params, kind, method)
                report = precision.decompose((nominal+effect).numpy(), nominal.numpy(), effect.numpy(), predicted)
                self.assertLess(report["correction"], 1.e-6)


if __name__ == "__main__":
    unittest.main()
