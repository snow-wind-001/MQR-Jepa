"""Small exact sign enumerations and opposite orientation of saved controls."""
from itertools import product
import unittest

from analysis import mqr_jepa_predictor_source_signs as test


class TestConditional(unittest.TestCase):
    def test_integer_distribution_including_ties(self):
        for x in ([0], [1,-1], [-3,2,2,2,0,1], [6,-3,2,-1,0,0,0,0]):
            y = test.flips(x)
            expected = sum(abs(sum(a*b for a,b in zip(z,x))) >= abs(sum(x))
                           for z in product((-1,1),repeat=len(x)))/2**len(x)
            self.assertEqual(y["p"],expected)
            self.assertEqual(y["ties"],x.count(0))
        result = test.flips([3]*64)
        self.assertEqual(result["p"],2.**-63)

    def test_reject_rounded_counts(self):
        for values in ([],[1, .5],[True, False]):
            with self.assertRaises(ValueError):
                test.flips(values)

    def test_cancellation_across_weights_and_repeated_sources(self):
        steps = [[0,0,0],[1,1,0],[1,-1,0]]
        rows = [dict(source=oid,weight=w,arms={"multi_ring":{"success":int(x>0)},"frozen":{"success":int(x<0)}})
                for oid,v in zip((1,2,2),steps) for w,x in zip(test.study.TRAIN,v)]
        ref = dict(rescued=1,harmed=3,contrast=dict(origins=2,net=[-2,0,0],source_mean=-1./6))
        panel = test.effects(rows,"frozen",ref)
        self.assertEqual(panel["clusters"],[[1,0,3],[2,2,6]])
        self.assertEqual(panel["p"],1.)
        with self.assertRaises(ValueError):
            test.effects(rows,"frozen",dict(ref,rescued=2))


if __name__ == "__main__":
    unittest.main()
