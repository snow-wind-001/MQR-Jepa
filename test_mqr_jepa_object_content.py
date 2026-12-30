import unittest

import numpy as np

from analysis import mqr_jepa_object_content as content


class TestSameHorizon(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12948)
        self.y = self.rng.standard_normal((10,4))
        self.peers = content.pairing(self.rng.standard_normal((10,3,22)))

    def test_constant_clock_and_identity(self):
        template = np.repeat(self.y.mean(0)[None],len(self.y),axis=0)
        scores = content.content(template,self.y,self.peers)
        self.assertTrue((scores["matched_pair_credit"]==.5).all())
        self.assertTrue(scores["next_pair_tie"].all())
        self.assertEqual(content.spectrum(template)["rank"],0.)
        correct = content.content(self.y,self.y,self.peers)
        self.assertTrue(correct["top1"].all())
        self.assertTrue(correct["matched_pair_strict"].all())

    def test_nearest_excludes_self_and_breaks_equal_distance_by_index(self):
        x = np.array([4.,3.,5.,3.,2.])[:,None,None]
        np.testing.assert_array_equal(content.pairing(x)["matched"],[1,3,0,1,1])
        with self.assertRaises(ValueError):
            content.content(self.y,self.y,dict(bad=np.arange(10)))

    def test_repeated_target_does_not_allow_unique_retrieval(self):
        self.y[5:] = self.y[:5]
        values = content.content(self.y,self.y,self.peers)
        self.assertFalse(values["top1"].any())

    def test_overlapping_windows_do_not_upweight_source(self):
        available = np.ones((2,5),dtype=bool)
        available[0,1:] = False
        values = np.zeros((2,5))
        values[0] = 1.
        self.assertEqual(content.aggregate(dict(x=values),available)["x"],.5)

    def test_later_positions_are_not_used_for_context_matching(self):
        y = self.rng.standard_normal((50,5,4))
        x = dict(valid=np.ones((50,5),bool),truth=y,geometry=self.rng.standard_normal((50,5,22)))
        values = dict(truth=y,ring=y*.5,stationary=np.zeros_like(y))
        a = content.panel(x,values,0)
        x["geometry"][:,1:] = self.rng.standard_normal((50,4,22))*10.
        b = content.panel(x,values,0)
        self.assertEqual(a,b)
        self.assertAlmostEqual(a["all"]["methods"]["ring"]["ratio"],.25)
        self.assertEqual(b["all"]["methods"]["truth"]["top1"],1.)

    def test_all_stationary_windows_have_no_movement_estimate(self):
        y = np.zeros((50,5,4))
        x = dict(valid=np.ones((50,5),bool),truth=y,geometry=self.rng.standard_normal((50,5,22)))
        a = content.panel(x,dict(truth=y,ring=y,stationary=y),4)
        self.assertIsNone(a["moving"]["methods"]["ring"]["top1"])
        self.assertEqual(a["all"]["methods"]["ring"]["top1"],0.)
        self.assertIsNone(a["all"]["methods"]["ring"]["ratio"])


if __name__=="__main__":
    unittest.main()
