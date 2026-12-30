"""Raw sensor controls must share the prefix, respect first hits and use raw proposals."""
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_raw_camera as audit
from experiments import mqr_jepa_raw_camera as run
from test_mqr_jepa_secant_finish import sample


class RawCameraTest(unittest.TestCase):
    def test_no_survivor_single_and_full_batch(self):
        rng = np.random.default_rng(7412)
        for d in (2,5):
            scale = np.stack((rng.normal(size=d),rng.uniform(.1,2.,size=d)))
            for n in (0,1,5):
                live = np.arange(5)<n
                requests = rng.normal(size=(5,10,5,5*d)).astype("f")
                requests[~live,0] = 0.
                current = np.zeros((5,10,25,d),"f")
                if n:
                    current[live,0] = run.src.inverse_transform(requests[live,0],scale)
                outputs = dict(active=live[:,None],commands=current,requests=requests)
                raw = run.proposals(outputs,scale)
                alternate = audit.reconstruct(requests[:,0],live,scale)
                for a,b in zip(raw,alternate,strict=True):
                    np.testing.assert_array_equal(a,b)
                    self.assertFalse(a[~live].any())
                requests[:,5:] = 1.e4
                for a,b in zip(run.proposals(outputs,scale),alternate,strict=True):
                    np.testing.assert_array_equal(a,b)

    def test_early_hits_never_resume(self):
        first,u = sample()
        first["success"][0,0] = True
        raw = np.zeros_like(u[:,:5])
        with patch.object(run.finish.native,"initial",side_effect=AssertionError):
            data = run.replay(None,"tworoom",None,0,[[0,1]],first,raw)
            audit.layout(first,raw,data)
            self.assertTrue((data["stop"]==25).all() and data["success"].all())
            raw[0,4,1,0] = 1.
            with self.assertRaises(ValueError):
                run.replay(None,"tworoom",None,0,[[0,1]],first,raw)

    def test_last_step_hit_is_distinct_from_timeout(self):
        first,u = sample()
        raw = u[:,5:]
        def step(env,task,cmd):
            env[0] += 1
            if env[0]==26:
                env[1] = int(cmd[0])
            return env[0]==(60,26,30,40,50)[env[1]], dict(sent=cmd,position=np.zeros(2),inner=1,
                        raw=np.zeros(2),effective=np.zeros(2),clipped=np.zeros(4,bool))
        def reset(env,*args):
            env[:] = [0,0]
        with patch.object(run.finish.native,"initial",return_value=()), \
                patch.object(run.finish.native,"reset",reset),patch.object(run.finish,"execute_step",step), \
                patch.object(run.sim,"snapshot",return_value=np.zeros(1)), \
                patch.object(run.sim,"color",return_value=first["frames"][0,0,-1]):
            out = run.replay([0,0],"tworoom",None,0,[[0,1]],first,raw)
            audit.layout(first,raw,out)
            self.assertEqual(out["success"].tolist(),[[False,True,True,True,True]])
            self.assertEqual(out["stop"].tolist(),[[50,26,30,40,50]])
            out["sent"][0,1,1,0] = 1.
            with self.assertRaises(ValueError):
                audit.layout(first,raw,out)
            first["sent"][0,0,0] = 1.
            with patch.object(run.sim,"color",return_value=np.ones_like(first["frames"][0,0,-1])):
                with self.assertRaises(ValueError):
                    run.replay([0,0],"tworoom",None,0,[[0,1]],first,raw)


if __name__=="__main__":
    unittest.main()
