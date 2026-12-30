"""Finite responses, origin-level statistics, goal errors and native rank decisions."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_secant_responses as study


class ResponseStudy(unittest.TestCase):
    def test_zero_vectors_and_signs(self):
        a = np.array([[0.,1.],[0.,0.],[1.,0.],[0.,1.]])
        b = np.array([[0.,-2.],[1.,0.],[0.,1.],[0.,1.]])
        np.testing.assert_equal(study.cosine(a,b),[-1.,0.,0.,1.])
        with self.assertRaises(ValueError):
            study.cosine(a,b[:-1])

    def test_balanced_rank_outcomes(self):
        scores = np.array([[1.,2.,0.],[1.,0.,2.],[0.,0.,0.],[2.,1.,0.]])
        hits = np.array([[0,0,1],[1,0,0],[1,0,0],[0,1,1]],bool)
        raw = study.choice(scores,hits)
        result = study.effects(raw,hits,np.full((4,3),25))
        self.assertEqual(result["three"],dict(success=3,saved=2,lost=1,chosen=[1,1,2],
                                              jointly_hit=1,earlier=0,simultaneous=1,later=0))
        self.assertEqual(result["pair"]["lost"],2)
        self.assertEqual(result["oracle_add"],2)
        self.assertEqual(result["both_worse"],2)
        self.assertEqual(result["both_better"],1)

    def test_time_only_on_paired_success(self):
        loss = np.tile([1.,0.,1.],(4,1))
        hits = np.array([[0,1,1],[1,1,0],[1,1,1],[1,1,0]],bool)
        stops = np.array([[25,5,15],[25,25,25],[15,14,22],[19,23,25]])
        v = study.effects(study.choice(loss,hits),hits,stops)["three"]
        self.assertEqual((v["jointly_hit"],v["earlier"],v["later"],v["simultaneous"]),(3,1,1,1))

    def test_direct_t15_scalar(self):
        p = np.zeros((1,5,5,192))
        z = np.zeros((1,5,4,192))
        p[0,2,2,0] = 1.
        z[0,1,1,0] = 3.
        raw = study.rebuild_primary(p,z,np.array([[4,16,15,1,25]]))
        self.assertEqual(raw,[[((0,0),-1.),((1,0),None)]])

    def test_goal_thresholds(self):
        goal = np.zeros((2,1,7))
        test = np.array([[12,0,16,0,0,0,0],[0,0,0,0,2*np.pi-np.pi/9,0,0]])[:,None,:]
        np.testing.assert_allclose(study.geometry("pusht",test,goal),np.ones((2,1)))
        for task,v in (("tworoom",16.),("reacher",.05),("cube",.04)):
            x = np.zeros((2,3,3))
            x[:,:,0] = v
            np.testing.assert_allclose(study.geometry(task,x,goal[:,:,:3]),1.)

    def test_selective_exposure(self):
        valid = np.array([[1,1,1],[0,1,1],[1,0,1],[1,1,0],[1,0,0]],bool)
        self.assertEqual(study.audit_coverage(valid),
                         dict(n=5,common=2,complete=1,plus_early=1,minus_early=1,both_early=1))

    def test_prefix_before_zero_sum(self):
        values = np.zeros((1,3,25,2))
        values[0,1,:10,0] = 1.
        values[0,1,10:20,0] = -1.
        values[0,2] = -values[0,1]
        for t,total in ((5,10.),(15,10.),(20,0.),(25,0.)):
            result = study.exposure(values,t,np.ones((1,3),bool))
            self.assertEqual(result["total"][0],total)
            self.assertEqual(result["even"][0],0.)
            self.assertEqual(result["odd"][0],2.)

    def test_weight_and_pair_preserving_interval(self):
        n = 120
        data = dict(weight=np.repeat(study.TRAIN,n//3), origin=np.arange(n)[:,None])
        for k,value in (("move",1.),("shape",-1.)):
            data[k+"_15_valid"] = np.ones((n,3),bool)
            data[k+"_15_cosine"] = np.full(n,value)
        value,samples = study.bootstrap(data,123,123)
        self.assertEqual(value["mean"],0.)
        self.assertFalse(samples.any())
        data["origin"][0,0]=1
        with self.assertRaises(ValueError):
            study.bootstrap(data,123,123)


if __name__=="__main__":
    unittest.main()
