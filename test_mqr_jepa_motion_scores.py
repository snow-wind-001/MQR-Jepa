"""Retrieval controls use one source per query and a fixed, unique gallery."""
import unittest

import numpy as np

from analysis import mqr_jepa_motion_scores as s


class MotionScoreTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1551)
        self.z = rng.normal(size=(12,8,6))
        self.u = rng.normal(size=(12,7,2))
        self.motion = rng.normal(size=(12,7,6))
        self.match = s.neighbors(self.u)

    def test_distinct_prefix_neighbors_and_ties(self):
        ids,ties = s.match_commands(self.u)
        self.assertFalse(ties.any())
        self.assertFalse((ids==np.arange(12)[:,None]).any())
        changed = self.u.copy()
        changed[:,5:] = 0.
        np.testing.assert_array_equal(ids[:,:5],s.neighbors(changed)[:,:5])
        tied,count = s.match_commands(np.zeros_like(self.u))
        self.assertTrue(count.all())
        self.assertTrue((tied[0]==1).all() and (tied[1:]==0).all())
        with self.assertRaises(ValueError):
            s.neighbors(self.u[:1])

    def test_duplicate_gallery_and_cosine_ties_are_misses(self):
        x = self.z[:,1:].copy()
        for metric in (s.nearest,s.cosine_hits):
            self.assertTrue(metric(x,x).all())
            keep = x.copy()
            keep[1] = x[0]
            self.assertFalse(metric(keep,keep)[:2].any())
        y = x.copy()
        y[1] = x[0]*3.
        self.assertTrue(s.nearest(y,y).all())
        self.assertFalse(s.cosine_hits(y,y)[:2].any())
        self.assertFalse(s.cosine_hits(np.zeros_like(y),y).any())
        with self.assertRaises(ValueError):
            s.cosine_hits(y,y[:1])

    def test_pair_assignment_matches_two_by_two_cost_and_ties(self):
        x,y = self.z[:,1:],self.motion
        result = s.assignment(x,y,self.match)
        for row,indices in enumerate(self.match):
            for t,other in enumerate(indices):
                a,b = (z[[row,other],t] for z in (x,y))
                cost = [np.square(a-ref).sum() for ref in (b,b[::-1])]
                self.assertEqual(result[row,t],float(cost[0]<cost[1]))
        self.assertTrue((s.assignment(x*0.,y,self.match)==.5).all())
        with self.assertRaises(ValueError):
            s.assignment(x,y,np.zeros_like(self.match))

    def test_command_baseline_and_permutation_preserve_shared_origin(self):
        z = self.z
        y = z[:,1:]
        shifted = s.controls(z,y.mean(0),self.motion,y,y+2.)
        self.assertEqual(set(shifted),set(s.NULLS))
        np.testing.assert_array_equal(shifted["shuffled_ring"][1],y[0])
        np.testing.assert_array_equal(shifted["keep_start"][:,4],z[:,0])
        rows = s.content(shifted["command_only"],z,self.motion,self.match)
        np.testing.assert_array_equal(rows["residual"].sum(0),np.ones(7))
        self.assertFalse(rows["residual_cosine"].any())
        self.assertTrue(rows["pair_tie"].all())
        self.assertTrue((rows["paired"]==.5).all())
        self.assertTrue(s.content(y,z,self.motion,self.match)["residual"].all())

    def test_shared_probe_does_not_refit_or_use_gallery_for_rank(self):
        z = self.z
        y = z[:,1:]
        labels = np.concatenate((z,z[:,:,:2]),axis=-1)
        probe = s.prior.StateProbe.fit(z[:6],labels[:6])
        coef = probe.coefficients.copy()
        rows,report = s.panel(z,self.motion,self.match,y,probe,labels[:,1:],
                              dict(actor=self.u[:,:4],response=self.u[:,:4]+1.))
        self.assertEqual(report["metrics"]["mse"]["mean"],0.)
        self.assertEqual(rows["actor"].shape,(len(z),4))
        self.assertAlmostEqual(report["metrics"]["actor"]["early"],1.)
        np.testing.assert_array_equal(rows["yaw"],probe.error(y,labels[:,1:])["yaw"])
        np.testing.assert_array_equal(coef,probe.coefficients)
        r = s.spectral(np.zeros_like(y),y)
        self.assertEqual(r["5"]["rank"],0.)
        self.assertEqual(r["5"]["ratio"],0.)
        self.assertEqual(report["visual"]["4"]["ratio"],1.)

    def test_paired_bootstrap_does_not_count_repeated_weights_as_new_queries(self):
        a = np.ones((3,len(self.z),7))
        x,y = dict(mse=a,residual=a>0.),dict(mse=2.*a,residual=a<0.)
        data = s.comparison(dict(x=x,y=y),"x","y")
        self.assertEqual(data["mse"]["5"]["n"],12)
        self.assertEqual(data["mse"]["early"]["interval"],[-1.,-1.])
        self.assertEqual(data["residual"]["5"]["p"],.25)
        y["mse"] = a[:,:1]
        with self.assertRaises(ValueError):
            s.comparison(dict(x=x,y=y),"x","y")


if __name__=="__main__":
    unittest.main()
