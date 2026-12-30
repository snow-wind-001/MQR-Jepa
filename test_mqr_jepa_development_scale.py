import unittest
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import StandardScaler

from experiments import mqr_jepa_development_scale as cache


class DevelopmentScaleTest(unittest.TestCase):
    def test_old_affine_coordinates_are_unchanged(self):
        generator = np.random.default_rng(54)
        trained = StandardScaler().fit(generator.normal(size=(700, 2)))
        stats = np.stack([trained.mean_, trained.scale_])
        new = cache.restore(stats, cache.digest(stats))
        for dtype in (np.float32, np.float64):
            x = generator.normal(size=(500, 2)).astype(dtype)
            for name in ("transform", "inverse_transform"):
                self.assertTrue(np.array_equal(getattr(new, name)(x), getattr(trained, name)(x)))

    def test_accept_only_known_positive_scale(self):
        stats = np.asarray([[1., -2.], [1., 3.]])
        with self.assertRaises(ValueError):
            cache.restore(stats, cache.digest(stats[::-1]))
        stats[1, 0] = 0
        with self.assertRaises(ValueError):
            cache.restore(stats, cache.digest(stats))

    def test_loader_never_reads_hdf5_and_rejects_between_draw_drift(self):
        stats = np.array([[0., .2], [.7, 1.2]])
        table = {str(i):dict(panel=cache.physical.PANELS[i//18]) for i in range(36)}
        cells = {k:dict(scale=stats.tolist()) for k in table}

        def ref(k, m):
            return dict(trace=dict(action_statistics_sha256=cache.digest(np.array(cells[k]["scale"]))))

        with patch.object(cache, "read", return_value=dict(cells=cells)), \
                patch.object(cache.physical, "baseline", ref):
            self.assertEqual(set(cache.scaling(None, table)), set(cache.physical.PANELS))
            cells["11"]["scale"][1][0] += .01
            with self.assertRaises(ValueError):
                cache.scaling(None, table)


if __name__ == "__main__":
    unittest.main()
