"""Synthetic input and derivative checks for order-conditioned forecast calibration."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_intervention_training as audit
from experiments import mqr_jepa_intervention_training as run


def artificial(n: int = 4) -> dict:
    rng = np.random.default_rng(229)
    z = rng.standard_normal((n, 192), dtype=np.float32)
    u = rng.standard_normal((n, 5, 10), dtype=np.float32)
    x, a = run.checked.run.paired.inputs(z, u)
    path = x[:, :, None] + rng.standard_normal((n, 4, 5, 192), dtype=np.float32)
    path[:, 1::2, 0] = path[:, ::2, 0]
    y = np.concatenate((x[:, :, None], path), 2)
    y[:, :, 1:] += .25 * rng.standard_normal(path.shape, dtype=np.float32)
    y[:, 1::2, 1] = y[:, ::2, 1]
    return dict(start=x, commands=a, frozen=path, truth=y)


class FitChecks(unittest.TestCase):
    def setUp(self):
        self.arrays = artificial()
        self.data = run.tensors(self.arrays, "cpu")
        self.units, self.beta = audit.constants(self.arrays)
        self.idx = run.order(0, count=4, pairs=2, epochs=2)

    def test_every_pair_preserved(self):
        for w in (0, 42, 3072):
            order = run.order(w)
            self.assertEqual(order.shape, (512, 64))
            self.assertTrue(torch.equal(order, audit.plan(w, 4096, False)))
            self.assertTrue(torch.equal(order[:, ::2] + 1, order[:, 1::2]))
            np.testing.assert_array_equal(order.reshape(8, -1).sort(1).values,
                                          np.tile(np.arange(4096), (8, 1)))
        with self.assertRaises(ValueError):
            run.order(42, count=66)

    def test_scale_and_own_branch_matching(self):
        z, p, _, y = self.data
        torch.testing.assert_close(run.memory.units(z[:, 0], p[:, 0], y[:, 0]), torch.tensor(self.units))
        np.testing.assert_allclose(run.memory.scale_fit(p, y), self.beta, atol=1.e-12)
        ids = self.idx[0]
        for loss in run.memory.LOSSES:
            actual = run.batch(self.data, ids, loss)
            expected = audit.independent_input(self.arrays, ids, loss == "own")
            for x, ref in zip(actual, expected, strict=True):
                self.assertTrue(torch.equal(x, ref))
        other = {k: v.copy() for k, v in self.arrays.items()}
        other["truth"][:, 1:] *= 18.
        self.assertEqual(audit.constants(other)[0], self.units)

    def test_differentiation_in_reference(self):
        for k in run.RECIPES:
            info = audit.method(self.arrays, 0, k, self.idx, self.units, None)
            self.assertEqual(set(info), {"0", "1"})
            self.assertLess(info["1"]["value"], 1.e-4)

    def test_neutrality_and_optimizer_all_methods(self):
        values = torch.tensor(self.units)
        for name in run.RECIPES:
            detail = run.train_one(0, name, self.data, self.idx, values, False, True)
            self.assertEqual(detail["updates"], 2)
        self.assertEqual(sum(p.numel() for p in run.build(0, "ring", values, "cpu").parameters()), 99392)

    def test_terminal_reference_matches_autograd(self):
        torch.manual_seed(8712)
        z, p, u, _ = run.batch(self.data, self.idx[0], "paired")
        for kind in run.memory.KINDS:
            net = run.build(0, kind, torch.tensor(self.units), "cpu").double()
            torch.nn.init.normal_(net.output.weight, std=.05)
            x = u.double().requires_grad_()
            path = p.double().requires_grad_()
            for mode in ("keep", "cut", "reset", "swap"):
                if kind == "instant" and mode == "swap":
                    continue
                actual = net(z.double(), path, x, mode)
                expected, h = audit.independent.predict(z.double(), path, x, net.state_dict(), kind, mode)
                torch.testing.assert_close(actual.memory, h, atol=1.e-12, rtol=1.e-12)
                torch.testing.assert_close(actual.prediction, expected, atol=1.e-12, rtol=1.e-12)
                grad = [torch.autograd.grad(t[:, -1].square().sum(), [path, x])
                        for t in (actual.prediction, expected)]
                for a, b in zip(*grad):
                    torch.testing.assert_close(a, b, atol=1.e-11, rtol=1.e-11)

    def test_round_trip_training_artifact(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(run, "CACHE", Path(folder)):
            ids = self.idx.repeat(256, 1)
            info = run.train_one(0, "ring", self.data, ids, torch.tensor(self.units), False, False)
            log = audit.method(self.arrays, 0, "ring", ids, self.units, info)
            self.assertEqual(set(log), {"0", "511"})
            info["weights"]["0"]["scale"] = "different"
            with self.assertRaises(ValueError):
                audit.method(self.arrays, 0, "ring", ids, self.units, info)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
