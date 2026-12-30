"""Headless tests for the public World adapter, controls and paired unit of inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analysis import mqr_jepa_temporal_world as audit
from experiments import mqr_jepa_temporal_world as run


class TestTemporalWorld(unittest.TestCase):
    def test_typed_correction_trace_rejects_missing_or_corrupt_values(self):
        pack = run.e1.packed_array
        shape = dict(encoder=[[2,3,224,224]]*2, intent_actor=[[2,192]]*5,
                     predictor=[[2,i,192] for i in (1,2,3,3,3)],
                     action_encoder=[[2,i,10] for i in (1,1,1,1,2,1,3,1,3,1,3)])
        proposal = pack(np.zeros((2,5,10), np.float32))
        data = dict(actions=proposal, step=proposal, gradient=proposal,
                    beta=pack(np.zeros(2)), factor=pack(np.ones(2)), work=pack(np.ones(2)),
                    loss=pack(np.ones(2,np.float32)), capped=pack(np.zeros(2,bool)))
        log = dict(nominal=proposal, seen=pack(np.ones((2,7,192),np.float32)), correction=data)
        def read():
            return run.live.validate_inputs(log,shape,2,10)
        np.testing.assert_array_equal(read()["factor"], np.ones(2))
        data["factor"]["zlib_base64"] = data["beta"]["zlib_base64"]
        with self.assertRaises(ValueError):
            read()
        data["factor"] = pack(np.ones(2))
        shape["predictor"][2][1] = 2
        with self.assertRaises(ValueError):
            read()
        shape["predictor"][2][1] = 3
        data.pop("beta")
        with self.assertRaises(ValueError):
            read()

    def test_local_camera_quartiles_and_order(self):
        rng = np.random.default_rng(2961)
        x = rng.integers(0,256,(12,7,14,3),dtype=np.uint8)
        y = x.copy()
        y[0] = x[0,::-1]
        y[1:3,1,2] = 0
        y[4:6] //= 2
        a,r = run.camera.local_frame(x,y)
        b,s = audit.local(x,y)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(r,s)
        reversed_b,reversed_s = audit.local(x[::-1],y[::-1])
        np.testing.assert_array_equal(a,reversed_b[::-1])
        np.testing.assert_array_equal(r,reversed_s[::-1])
        self.assertEqual(r[-1],0.)

    def test_repeated_origin_cluster(self):
        # Two different offsets of the same episode cannot be resampled independently.
        ids = np.array([3,3,5])
        x = np.array([[[1,0],[0,1],[0,0]]],dtype=np.int64)
        result = audit.stats.bootstrap(x,ids,np.random.default_rng(981),300)
        np.testing.assert_array_equal(result[:,0],result[:,1])
        self.assertEqual(set(result[:,0].tolist()), {0.,1./3.,.5})
        self.assertEqual(audit.stats.flips(np.array([1,1,1])),.25)
        self.assertEqual(audit.stats.flips(np.zeros(3,int)),1.)

    def test_repeat_identity_and_zero_activation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {"ring":{"positions":np.ones((2,50,2)), "hits":np.ones(2,bool)}}
            first = {"ring":run.save_group(root/"ring",{},rows,"pusht",1,None)}
            repeat = {"ring":run.save_group(root/"ring",{},rows,"pusht",2,first["ring"]["saved"])}
            _,restored = audit.load_group(root,"ring",first,repeat,"pusht")
            np.testing.assert_array_equal(restored["ring"]["positions"],rows["ring"]["positions"])
            rows["ring"]["positions"][0,3,0] += 1.e-11
            with self.assertRaises(ValueError):
                run.save_group(root/"ring",{},rows,"pusht",2,first["ring"]["saved"])

    def test_camera_reuse_requires_same_actual_images(self):
        views = np.zeros((2,3,4,3),np.uint8)
        original = {"live":{"rgb":views.copy()},"direct":{"hits":np.array([True,True])}}
        sensor = {"slots":[0,1],"reused":True,"keep":[0.,0.],"changed":[False,False]}
        def compare():
            return audit.camera_replay(None,None,None,None,None,original,dict(slots=[0,1]),
                                       {},sensor,views,None,None,None,"direct")
        self.assertIs(compare()[0]["local_direct"],original["direct"])
        original["live"]["rgb"][0] = 1
        with self.assertRaises(ValueError):
            compare()

    def test_complete_arms_and_equal_weighting(self):
        arms = list(run.ARMS)
        self.assertEqual(len(arms),21)
        panel = {}
        for task in ("a","b"):
            for w in (0,42,3072):
                summary = {}
                for method in arms:
                    indicator = method=="ring" and task=="b"
                    x = dict(issued=1,above=1)
                    summary[method] = dict(count=int(indicator),hits=[indicator,False],stops=[50,50],
                                           vs_direct=x,ring_minus=x)
                panel[f"{task}-s{w}-e1"] = dict(starts=[[1,2],[4,7]],summary=summary)
        data = audit.stats.table(panel,["a","b"],[0,42,3072],[1],arms,250)
        self.assertEqual(data["total"],12)
        self.assertEqual(data["counts"]["ring"],3)
        self.assertEqual(data["macro"]["feedback_interaction"]["difference"],.25)
        self.assertEqual(data["macro"]["ring_minus_direct"]["p"],.25)
        self.assertEqual(data["macro"]["ring_minus_direct"]["rescued"],3)
        panel["a-s42-e1"]["starts"][1][0] = 73
        with self.assertRaises(ValueError):
            audit.stats.table(panel,["a","b"],[0,42,3072],[1],arms,250)


if __name__=="__main__":
    unittest.main()
