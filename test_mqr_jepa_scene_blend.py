"""Fixed-population risk and decision tests without any external dataset."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_scene_blend as ref
from analysis.mqr_jepa_scene_blend_first import by_scene, components
from experiments import mqr_jepa_scene_blend as run


class BlendTests(unittest.TestCase):
    def test_mean_and_disagreement_are_distinct(self) -> None:
        g = np.random.default_rng(730)
        z, v, target = g.normal(size=(8, 192)), g.normal(size=(3, 8, 192)), g.normal(size=(8, 192))
        first = components(z, v, target, False)
        second = components(z, v, target, True)
        for k in first:
            np.testing.assert_allclose(first[k], second[k], atol=5.e-15, rtol=0.)
        self.assertTrue((first["mixed"] < first["cost"]).all())
        np.testing.assert_array_equal(by_scene(np.array([[3, 0, 0, 0]]), np.array([2, 1, 1, 1])), [[0, 3]])

    def test_same_risk_preserves_baselines(self) -> None:
        gen = torch.Generator().manual_seed(449)
        z = torch.randn(300, 192, generator=gen)
        v = torch.randn(300, 192, generator=gen)
        target = torch.randn(1, 192, generator=gen)
        z[0], v[1] = target[0], z[1]
        base = (z-target).square().sum(1)
        cost = .8*base+.2*(v-target).square().sum(1)
        factor = 1.+.3*torch.rand(300, generator=gen)
        prior = dict(original=base, pose_only=factor*base, code_only=cost, ring=factor*cost)
        value = run.decomposition(z, v, target, prior)
        for k, scores in prior.items():
            self.assertTrue(torch.equal(value[run.METHODS.index(k)], scores))
        torch.testing.assert_close(value[1]+value[2]-base, cost)
        torch.testing.assert_close(value[5], value[1]*factor)
        torch.testing.assert_close(value[6], value[2]*factor)
        self.assertTrue(torch.equal(run.decomposition(z, z, target, dict(original=base, ring=base)),
                                    base.expand(len(value), -1)))

    def test_revised_code_direction_and_penalty_can_rank_oppositely(self) -> None:
        z = torch.ones(2, 1)
        corrected = torch.tensor([[-.25], [1.]])
        target = torch.zeros(1, 1)
        scores = run.decomposition(z, corrected, target,
                                  dict(original=torch.ones(2), ring=torch.tensor([.8125, 1.])))
        self.assertLess(scores[1, 0], scores[1, 1])
        self.assertGreater(scores[2, 0], scores[2, 1])

    def test_independent_order_uncertainty_and_empty_candidates(self) -> None:
        current = np.tile(np.arange(300), (8, 1)).astype(float)
        altered = current.copy()
        altered[0, 29:31] = [30., 29.]
        altered[1, :2] = [1., 0.]
        win = np.zeros(300, bool)
        row = ref.sensitivity(dict(scores=current, elite=np.argsort(current)[:, :30]), altered, win)
        self.assertEqual(row["replaced"].tolist(), [1]+[0]*7)
        self.assertEqual(row["changed_top"].sum(), 1)
        self.assertTrue(np.isnan(row["metric"]).all())
        record = dict(auc=row["metric"], changed=np.zeros(8, bool), first=np.zeros(8, int),
                      mse=np.zeros(3), won=np.zeros(8, bool), selected=np.zeros(8, bool),
                      gained=np.zeros(8), elite=np.zeros(8), **row)
        results = ref.report([record], np.zeros(1), True)
        self.assertEqual(results["informative"], 0)
        self.assertIsNone(results["methods"]["ring"]["auc"])
        self.assertEqual(sum(v is None for v in results["comparisons"].values()), 3)


if __name__ == "__main__":
    unittest.main()
