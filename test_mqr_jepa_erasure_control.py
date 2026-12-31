"""Paired CEM controls: blindness, first hits, physical units and exact tests."""
from itertools import product
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_erasure_control as audit
from analysis import mqr_jepa_erasure_effects as stats
from mqr.jepa import erasure_memory as mem

run = audit.run


class TestErasedControls(unittest.TestCase):
    def test_all_noise_blocks_disjoint(self):
        x=[run.noise_seed(w,i,t) for w in range(3) for i in range(200) for t in (0,1)]
        self.assertEqual(len(set(x)),1200)
        self.assertEqual(len(run.NAMES),16)
        self.assertEqual(run.policy("window_common"),("window_roll","frozen"))
        self.assertEqual(run.policy("window_roll"),("window_roll","window"))
        self.assertEqual(run.policy("ring"),("ring","frozen"))
        self.assertEqual(set(run.PRIMARY+run.MECHANISMS),set(run.NAMES)-{"ring","visible"})

    def test_saturation_round_trip(self):
        rng=np.random.default_rng(701)
        commands=rng.normal(0,2,(7,5,10)).astype(np.float32)
        scale=np.array([[.0031,-.052],[.86,.87]])
        requests=run.inverse_transform(commands,scale)
        original=requests.copy()
        expected=audit.verify_standardized(commands,requests,scale)
        np.testing.assert_array_equal(run.measured(requests,scale),expected)
        np.testing.assert_array_equal(requests,original)
        self.assertLessEqual(abs(expected).max(),1.3)
        requests[0,0,0]+=1.e-4
        with self.assertRaises(ValueError):
            audit.verify_standardized(commands,requests,scale)

    def test_only_active_rows_replan_and_only_actual_history(self):
        torch.manual_seed(84)
        x=mem.Prefix(torch.randn(5,12,192),torch.randn(5,11,5,2))
        rows=np.array([0,2])
        y=torch.randn(2,5,192)
        a=np.zeros((2,5,5,2),np.float32)

        def inspect(name, history):
            self.assertEqual(name,"ring")
            self.assertTrue(torch.equal(x.blocks[rows],history.blocks[:,:11]))
            self.assertFalse(history.blocks[:,11:].any())
            self.assertTrue(torch.equal(history.images[:,-5:],y))
            return history.images[:,-1]
        run.advance(inspect,"ring",x,rows,a,y)
        self.assertTrue(torch.equal(run.advance(inspect,"visible",x,rows,a,y),y[:,-1]))
        with self.assertRaises(ValueError):
            run.advance(inspect,"ring",x,rows[::-1].copy(),a,y)

    def test_only_common_applied_prefix(self):
        x=dict(first_request=np.ones((1,25,2),np.float32),second_request=np.ones((1,25,2),np.float32),
               slots=np.array([0]))
        y={k:v.copy() for k,v in x.items()}
        a=dict(slot=0,stop=32,success=1,positions="q")
        b=dict(slot=0,stop=50,success=0,positions="p")
        y["second_request"][0,7,0]=0.
        y["first_request"][0,1,0]=1.5
        self.assertEqual(audit.compare(x,y,a,a)["first"],0)
        with self.assertRaises(ValueError):
            audit.compare(x,y,a,b)
        y["second_request"][0,6,0]=.6
        self.assertEqual(audit.compare(x,y,a,b)["first"],32)

    def test_source_sign_flip_and_adjustment(self):
        d=np.array([[1,1,-1,0,1],[1,0,-1,0,1],[0,1,1,0,1]])
        vals=np.array(list(product((-1,1),repeat=5)))@d.sum(0)
        self.assertEqual(stats.sign_test(d),np.mean(abs(vals)>=abs(d.sum())))
        self.assertEqual(stats.holm(dict(a=.1,b=.04,c=.045)),dict(a=.12,b=.12,c=.12))
        self.assertEqual(stats.sign_test(np.zeros((3,200),int)),1.)
        self.assertEqual(stats.sign_test(np.ones((3,8),int)),2/256)

    def test_online_sign_is_forward(self):
        hit=dict(ring=np.zeros((3,7),int),online=np.ones((3,7),int),reference=np.ones((3,7),int))
        motor={k:np.ones_like(x,bool) for k,x in hit.items()}
        x=stats.score(hit,motor,("reference",),("online",))
        self.assertEqual(x["online"]["net"],21)
        self.assertEqual(x["reference"]["net"],-21)


if __name__=="__main__":
    unittest.main()
