"""No datasets needed for causal spectral updates or cohort accounting."""
import unittest

import numpy as np
from scipy.fft import dct

from analysis import mqr_jepa_push_stream as review
from analysis import mqr_jepa_room_excitation as excitation

run, m = review.run, review.run.memory


class TemporalMemoryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.scale = np.array([[.15, -.3], [.8, .62]])
        self.u = rng.normal(size=(25, 7, 2)).astype("f")
        self.hit = np.zeros((25, 7), dtype=bool)
        self.hit[[0, 2, 8, 13, 24], np.arange(5)] = True
        self.alive = np.cumsum(self.hit, axis=0) == self.hit.astype(int)
        self.data = dict(sent=self.u, alive=self.alive, hit=self.hit)

    def test_time_rotation_matches_dct(self):
        h = m.Resonators(7)
        for x in self.u:
            old = h.state.copy()
            old[..., 0] += x[..., None]
            h.insert(x)
            np.testing.assert_allclose((h.state**2).sum(-1), (old**2).sum(-1), atol=2.e-13)
        y = dct(self.u.transpose(1, 2, 0).astype(float), norm="ortho")
        np.testing.assert_allclose(h.project(), y, atol=8.e-14, rtol=1.e-14)
        with self.assertRaises(ValueError):
            h.insert(self.u[0])
        with self.assertRaises(ValueError):
            m.Resonators(1).project()

    def test_support_is_not_synthetic(self):
        init = m.Memory.initial()
        np.testing.assert_allclose(init.power, review.smooth(), atol=1.e-14)
        for name in m.ADAPTIVE:
            y = init.learn(name, self.u, self.alive, self.hit, self.scale)
            x = review.update(self.data, self.scale, name)
            self.assertEqual(len(x), 7 if name == "unfiltered" else 5)
            self.assertEqual(y.count, 25+len(x))
            np.testing.assert_allclose(y.power, np.mean([review.smooth()]*25+x, 0), atol=1.e-13)
            self.assertEqual(init.count, 25)
            with self.assertRaises(ValueError):
                init.total[0] = 0.

    def test_censoring_invariance_and_feedback(self):
        init = m.Memory.initial()
        censored = self.u.copy()
        censored[~self.alive] = np.nan
        censored[:, 5:] = 1.e8
        x = init.learn("online", self.u, self.alive, self.hit, self.scale)
        y = init.learn("online", censored, self.alive, self.hit, self.scale)
        np.testing.assert_array_equal(x.power, y.power)
        z = init.learn("unfiltered", censored, self.alive, self.hit, self.scale)
        self.assertFalse(np.allclose(x.power, z.power))
        with self.assertRaises(ValueError):
            init.learn("online", self.u[:24], self.alive[:24], self.hit[:24], self.scale)

    def test_empty_positive_and_cold_start(self):
        init = m.Memory.initial()
        y = init.learn("online", self.u, np.ones_like(self.alive), np.zeros_like(self.hit), self.scale)
        np.testing.assert_array_equal(y.power, init.power)
        for j in range(12):
            self.assertEqual(run.key(j, "online") == run.key(j, "smooth"), j%4 == 0)

    def test_shuffling_keeps_endpoints_and_inactive_suffix(self):
        a, _ = m.requests(self.u, self.alive, self.hit, self.scale)
        b = m.shuffled(a, self.alive.sum(0))
        self.assertFalse(np.array_equal(a, b))
        for i, n in enumerate(self.alive.sum(0)):
            np.testing.assert_array_equal(a[i, 0], b[i, 0])
            np.testing.assert_array_equal(a[i, n-1:], b[i, n-1:])
            self.assertEqual(sorted(map(tuple, a[i])), sorted(map(tuple, b[i])))

    def test_allocation_removes_whole_source(self):
        lengths = np.arange(26, 55)
        ep = np.repeat(np.arange(len(lengths)), lengths)
        times = np.concatenate([np.arange(x) for x in lengths])
        groups = run.allocate(ep, times, lengths, np.array([2, 7]), (3, 4, 8), 8)
        x = np.array(groups)
        self.assertTrue((np.diff(x[:, :, 0], axis=1) > 0).all())
        self.assertEqual(np.unique(x[:, :, 1]).size, 24)
        self.assertFalse(np.isin(x[:, :, 1], [2, 7]).any())
        self.assertTrue((x[:, :, 2]+25 < lengths[x[:, :, 1]]).all())

    def test_cluster_unit_not_episodes(self):
        row = dict(net=50, paired=[1]*50, saved=50, lost=0, changed=50)
        d = review.statistics([dict(methods={k:dict(success=50, first=50, plans=50, steps=100)
                                                  for k in review.NAMES},
                                    contrasts={k:row for k in ("online-smooth", "spectrum-original",
                                                                "smooth-original")})]*12)
        self.assertEqual(d["effects"]["online-smooth"]["p_stream"], .25)
        self.assertEqual(d["effects"]["smooth-original"]["holm"], 4./4096)
        self.assertEqual(d["effects"]["online-smooth"]["after_start"], 450)

    def test_block_aliasing(self):
        coarse = np.repeat(self.u[:5].transpose(1, 0, 2), 5, axis=1)
        d = excitation.diagnostic(coarse, 5)
        self.assertLess(d["response_rms"], 1.e-12)
        self.assertLess(d["rank"], 10)
        self.assertEqual(excitation.diagnostic(self.u.transpose(1, 0, 2), 5)["rank"], 10)


if __name__ == "__main__":
    unittest.main()
