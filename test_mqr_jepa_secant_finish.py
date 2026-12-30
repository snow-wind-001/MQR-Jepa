"""Native suffix contract including exact boundary hits and duplicate commands."""
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_secant_finish as audit
from experiments import mqr_jepa_secant_finish as run


def sample():
    n = 1
    first = {k:np.zeros((n,5,25,d),dtype) for k,d,dtype in
             (("position",2,float),("raw",2,float),("effective",2,float),("clipped",4,bool),("sent",2,"f"))}
    first.update(inner=np.ones((n,5,25),np.int8), stop=np.array([[25,25,25,25,10]],np.int16),
                 success=np.array([[False,True,False,False,True]]),restored=np.zeros((n,1)),
                 frames=np.zeros((n,5,4,224,224,3),np.uint8))
    first["sent"][0,2,1,1] = 1.
    u = np.zeros((n,10,25,2),np.float32)
    u[0,6:,0,0] = (1.,2.,3.,4.)
    return first,u


def execute(first,u):
    def step(env,task,cmd):
        env[0] += 1
        if env[0]==26:
            env[1] = int(cmd[0])
        return (env[0]==(60,26,30,40,50)[env[1]]), dict(sent=cmd,position=np.zeros(2),
                inner=1,raw=np.zeros(2),effective=np.zeros(2),clipped=np.zeros(4,bool))
    def reset(env,*args):
        env[:] = [0,0]
    def rgb(env):
        return np.full((224,224,3),max(0,env[0]-25),np.uint8)
    with patch.object(run.native,"initial",return_value=()), patch.object(run.native,"reset",reset), \
            patch.object(run.sim,"snapshot",return_value=np.zeros(1)), patch.object(run.sim,"color",rgb), \
            patch.object(run,"execute_step",step):
        return run.simulate([0,0],"tworoom",None,0,[(0,0)],first,u)


class FinishTest(unittest.TestCase):
    def test_early_exact_and_final_hits(self):
        first,u = sample()
        out = execute(first,u)
        distinct = audit.layout(first,u,out)
        self.assertEqual(np.flatnonzero(distinct[0]).tolist(),[0,2,6,7,8,9])
        self.assertEqual(out["stop"].tolist(),[[50,25,50,50,10,50,26,30,40,50]])
        self.assertEqual(out["success"].tolist(),[[False,True,False,False,True,False,True,True,True,True]])
        self.assertEqual(out["frames"][0,6:,:,0,0,0].tolist(),[[0,0,0],[5,0,0],[5,15,0],[5,15,25]])
        self.assertEqual(out["inner"][0].sum(1).tolist(),[25,0,25,25,0,25,1,5,15,25])

    def test_replay_requires_identical_prefix_and_candidate_bits(self):
        first,u = sample()
        u[0,5,0,0] = -0.
        out = execute(first,u)
        self.assertEqual(out["replay"][0].tolist(),[0,-1,2,0,-1,5,6,7,8,9])
        audit.layout(first,u,out)
        for k in (2,5):
            out["replay"][0,k] = 0
            with self.assertRaises(ValueError):
                audit.layout(first,u,out)
            out["replay"][0,k] = k

    def test_false_frames_and_after_hit_command_rejected(self):
        first,u = sample()
        out = execute(first,u)
        for field,index,value in (("frames",(0,6,0,0,0,0),17),("sent",(0,7,5,1),1.),
                                  ("active",(0,1),True),("stop",(0,1),10),
                                  ("success",(0,7),False),("inner",(0,0,0),0)):
            old = out[field][index]
            out[field][index] = value
            with self.assertRaises(ValueError):
                audit.layout(first,u,out)
            out[field][index] = old
        u[0,1] = 1.
        with self.assertRaises(ValueError):
            run.allocate(first,u)

    def test_all_early_successes_skip_physics(self):
        first,u = sample()
        first["success"][:] = True
        u.fill(0)
        with patch.object(run,"run_one",side_effect=AssertionError("restarted")):
            out = execute(first,u)
        self.assertFalse(audit.layout(first,u,out).any())
        self.assertTrue(out["success"].all())
        self.assertFalse(out["frames"].any())

    def test_prefix_replay_compares_each_time(self):
        first,u = sample()
        first["position"][0,0,8,0] = 1.e-15
        with self.assertRaisesRegex(ValueError,"prefix dynamics"):
            execute(first,u)


if __name__=="__main__":
    unittest.main()
