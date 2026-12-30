"""Raw-camera outcomes must match the physical action and the corresponding view."""
import itertools
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_raw_feedback as audit
from experiments import mqr_jepa_raw_feedback as trial

run = trial.run


class CameraFeedbackTest(unittest.TestCase):
    def test_two_unit_sign_flips_match_enumeration(self):
        for diff in ([],[0],[-2,-1,-1,0,1,2],[-2,1,1],[-2,1,2,2],[1,-1,1,1,0,0]):
            x = np.array(diff,dtype=int)
            flips = list(itertools.product((-1,1),repeat=len(x)))
            expected = np.mean(np.abs(np.array(flips)@x)>=abs(sum(x)))
            self.assertEqual(audit.exact(x),expected)
        self.assertEqual(audit.exact(np.ones(4,dtype=int)),.125)
        with self.assertRaises(ValueError):
            audit.exact(np.array([3,1]))

    def test_two_view_double_difference(self):
        a,b = audit.RING,audit.OFF
        y = np.zeros((768,2,len(audit.NAMES)),bool)
        y[:,0,b] = y[:,1,a] = True
        rows = dict(success=y,weight=np.repeat(audit.TRAIN,256))
        delta = audit.effects(rows)
        np.testing.assert_array_equal(delta,np.tile([0,-1,1,1,0,2],(len(y),1)))
        table = audit.statistics([rows],draws=20)
        self.assertEqual(table["interaction"]["interval"],[2.,2.])
        self.assertEqual(table["interaction"]["net"],1536)
        self.assertEqual(table["camera"]["holm"],1.)

    def test_equal_index_is_not_equal_issued_action(self):
        a = np.zeros((3,len(audit.NAMES)),int)
        u = np.zeros((3,10,25,2),"f")
        u[1,5,0] = 1.
        u[2,5,8] = .2
        stop = np.full((3,10),50)
        stop[0] = 25
        stop[2,:5] = 26
        t = dict(active=stop>25,success=stop<50,stop=stop,sent=u,effective=u.copy())
        raw = {k:v[:,:5] for k,v in t.items() if k!="active"}
        with self.assertRaises(ValueError):
            # Third row would change success without any change up to the first hit.
            audit.align(raw,t,a,a)
        t["success"][2,5:] = True
        t["stop"][2,5:] = 26
        out = audit.align(raw,t,a,a)
        self.assertEqual(out["cross_sent"][:,0].tolist(),[False,True,False])
        self.assertFalse(out["sent"].any())
        stats = audit.summarize(dict(out,weight=np.asarray(audit.TRAIN),equal=np.zeros(len(a),bool)))
        self.assertEqual([s["cross_effective"][0] for s in stats["by_weight"].values()],[0,1,0])
        self.assertEqual(stats["cross"]["direct"]["sent"],1)
        a[0,2] = 1
        with self.assertRaises(ValueError):
            audit.align(raw,t,a,a)

    def test_frozen_actors_and_independent_numpy_inference(self):
        torch.manual_seed(82935)
        for n,d in ((0,2),(1,5),(4,2)):
            f = 4*d+12
            norm = lambda *shape:torch.randn(*shape,dtype=torch.double)
            x = run.Block(norm(6,5,f),norm(6,5,5,5*d),norm(n,5,f),norm(n,5,5,5*d),
                          norm(n,5,f),norm(n,7),torch.arange(6)<n)
            nets = {k:[run.net.ReturnMemory(k,d).double().eval() for _ in run.SEEDS] for k in run.net.KINDS}
            values = {k:[run.fit.state(net) for net in v] for k,v in nets.items()}
            arrays = tuple(run.array(t) for t in x)
            for fallback in (False,True):
                scores = trial.decisions(x,nets,fallback)
                self.assertLess(audit.verify(arrays,values,scores,fallback),1.e-11)
                if fallback:
                    self.assertFalse(scores["actions"].any())
                scores["actions"][-1,-1] = 3
                with self.assertRaises(ValueError):
                    audit.verify(arrays,values,scores,fallback)


if __name__=="__main__":
    unittest.main()
