"""Synthetic, offline checks of training clips and causal world-model replay."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_window_cache as review

cache = review.run


class Tiny(torch.nn.Module):
    def action_encoder(self, u):
        return u.mean(-1, keepdim=True)

    def predictor(self, z, code):
        return (z+code).cumsum(1) / 2

    def pred_proj(self, h):
        return h.tanh()

    def predict(self, z, code):
        return self.pred_proj(self.predictor(z, code))


class CacheTests(unittest.TestCase):
    def test_partition(self):
        sizes = np.arange(700)%50+45
        index, end = cache.select(sizes)
        ok = review.split_check(sizes, index, end, False)
        self.assertEqual(ok["check_videos"], 512)
        with self.assertRaises(ValueError):
            cache.select(np.full(512, 101))
        bad = index.copy()
        bad[-1] = bad[0]
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            review.split_check(sizes, bad, end, False)

    def test_last_command_and_second_image(self):
        rng = torch.Generator().manual_seed(81)
        x = torch.randn((6, 2, 192), generator=rng)
        u = torch.randn((6, 11, 10), generator=rng)
        net = Tiny().eval()
        z = cache.forecast(net, x, u)
        self.assertTrue(torch.equal(z, review.explicit(net, x, u)))
        r = u.clone()
        r[:, 8:] += 4.
        a = cache.forecast(net, x, r)
        self.assertTrue(torch.equal(z[:, :8], a[:, :8]))
        self.assertFalse(torch.equal(z[:, 8], a[:, 8]))
        x[:, 1] += 2.
        b = cache.forecast(net, x, u)
        self.assertTrue(torch.equal(z[:, 0], b[:, 0]))
        self.assertFalse(torch.equal(z[:, 1], b[:, 1]))

    def test_no_hidden_images(self):
        rng = np.random.default_rng(8493)
        data = dict(z=rng.normal(size=(56, 192)), actions=rng.normal(size=(56, 2)))
        x, u = cache.context(data, np.array([0]))
        data["z"][6:] = 100.
        data["actions"][-1] = -70.
        y, a = cache.context(data, np.array([0]))
        self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(u, a))


if __name__ == "__main__":
    unittest.main()
