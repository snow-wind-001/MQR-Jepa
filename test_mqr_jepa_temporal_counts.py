"""First-hit, source grouping and unchanged-command invariants for public recounts."""
import unittest

import numpy as np

from analysis import mqr_jepa_temporal_counts as counts


class RecountTests(unittest.TestCase):
    def test_exact_last_step_hit_vs_miss(self):
        data = dict(hits=[1,1,1]+[0]*97,stops=[25,26,50]+[50]*97,count=3)
        self.assertEqual(counts.phases(data).tolist(),[0,1,1]+[2]*97)
        data["stops"][-1] = 49
        with self.assertRaises(ValueError):
            counts.phases(data)

    def test_first_arrivals_preserve_both_margins(self):
        a,b = np.array([0,1,1,2,2,2]),np.array([1,2,0,0,1,2])
        table = counts.crossings(a,b)
        self.assertEqual(table,[[0,1,0],[1,0,1],[1,1,1]])
        self.assertEqual(np.sum(table,axis=0).tolist(),np.bincount(b).tolist())

    def test_duplicate_source_in_bootstrap_keeps_its_weight(self):
        x = np.full((1,3,3),1,int)
        x[:,0] = 0
        draw = counts.resample(x,np.array([7,7,3]),np.random.default_rng(13))
        self.assertEqual(set(np.unique(draw)),{.5,2/3,1.})

    def test_unchanged_physical_action_cannot_flip(self):
        record = dict(issued=1,post_clamp=0,above=0,peak=[0.],first=[0],net=1,rescued=1,lost=0)
        with self.assertRaises(ValueError):
            counts.action(record,np.array([0]),np.array([2]))

    def test_contrast_requires_paired_weights(self):
        scores = np.array([[[1,0,1]],[[0,0,0]]])
        dist = np.array([[2/3,0],[2/3,0]])
        entry = dict(net=2,per_weight=[1,0,1],p=.5,interval=[2/3,2/3],difference=2/3,
                     rescued=2,lost=0,among_direct_success=0,among_direct_fail=2)
        table = dict(ring_minus_direct=entry)
        self.assertEqual(counts.compare(["ring","direct"],scores,dist,table),1)
        entry["per_weight"] = [1,1,0]
        with self.assertRaises(ValueError):
            counts.compare(["ring","direct"],scores,dist,table)


if __name__=="__main__":
    unittest.main()
