import unittest

import numpy as np
import torch

from analysis import mqr_jepa_command_forecasts as audit
from experiments import mqr_jepa_command_forecasts as run


class CommandForecastTest(unittest.TestCase):
    def setUp(self):
        self.n = 7
        self.panel = {k:{name:np.zeros((self.n, *shape), np.float32) for name,shape in
                      dict(roll=(7, 192), projected=(8, 192), plan=(5, 192), issued=(5, 10),
                           actor=(4, 10), response=(4, 10)).items()} for k in run.ARMS}

    def test_no_change_before_correction(self):
        self.panel["ring"]["issued"][:, 1:] = 3.
        run.consistent(self.panel, self.n)
        self.panel["ring"]["issued"][0, 0, 2] = 1.
        with self.assertRaises(ValueError):
            run.consistent(self.panel, self.n)

    def test_remove_and_reset_only_share_first_prediction(self):
        self.panel["reset"]["roll"][:, 1:] = 4.
        run.consistent(self.panel, self.n)
        self.panel["reset"]["roll"][0, 0, 0] = 2.
        with self.assertRaises(ValueError):
            run.consistent(self.panel, self.n)

    def test_projection_and_off_integrity(self):
        self.panel["off"]["plan"][0, -1, 0] = .1
        with self.assertRaises(ValueError):
            run.consistent(self.panel, self.n)

    def test_readout_alignment(self):
        rng = np.random.default_rng(4217)
        x = rng.normal(size=(22, 8, 192))
        y = rng.normal(size=(22, 8, 8))
        truth = rng.normal(size=(self.n, 8, 8))
        probe = audit.metrics.StateProbe.fit(x, y)
        data = self.panel["frozen"]
        data["projected"][:] = rng.normal(size=data["projected"].shape)
        data["roll"][:] = data["projected"][:, 1:]
        table, rows = audit.measure(data, probe, truth, np.zeros((self.n, 8, 10)))
        np.testing.assert_array_equal(table["latent"], 0.)
        q = np.concatenate((data["projected"][:, :1], data["roll"]), 1)
        pred, mu, std = audit.shape.ridge(*(torch.tensor(v, dtype=torch.float64) for v in (x, y, q)))
        e = (pred.numpy() - (truth-mu.numpy())/std.numpy())**2
        np.testing.assert_allclose(e[:, 5, 2:6].mean(-1), rows["geometry"], atol=1.e-9, rtol=0.)


if __name__ == "__main__":
    unittest.main()
