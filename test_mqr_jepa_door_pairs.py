"""Order probe tests in the local environment. No checkpoints or network access."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_door_pairs as audit

task=audit.task


class TestDoorPairs(unittest.TestCase):
    def test_mirrors_maintain_multisets(self):
        a=task.scenarios(64)
        self.assertEqual(len(a),128)
        for c,d in zip(a[::2],a[1::2]):
            audit.verify_pairs(c)
            audit.verify_pairs(d)
            self.assertAlmostEqual(float(c.start[0]+d.start[0]),224.,places=4)
        c.motors[0,12]=.5
        with self.assertRaises(ValueError):
            audit.verify_pairs(c)

    def test_real_hidden_observation_and_five_step_decision(self):
        cases=task.scenarios(2)
        with task.data.room.native.simulator("tworoom") as env:
            data,logs=task.simulate(env,cases)
            rebuilt,hit,pos=audit.execute(env,cases,logs)
        for k,x in rebuilt.items():
            np.testing.assert_array_equal(x,data[k])
        self.assertTrue((abs(pos[::2,0]-pos[1::2,0])>70).all())
        self.assertEqual(hit.sum(),8)
        pred=np.ones((8,2))
        rec=audit.evaluate(pred,pred,pos,hit)
        self.assertEqual(rec["both"],0)
        self.assertEqual(rec["success"],4)
        self.assertEqual(rec["identify"],.5)
        perfect=audit.evaluate(pos,(~hit).astype(float),pos,hit)
        self.assertEqual(perfect["both"],4)
        self.assertEqual(perfect["identify"],1.)

    def test_no_hidden_truth_channel(self):
        codes={k:np.ones((2,192),np.float32) for k in ("before","anchor","goal")}
        c=task.scenarios(1)[0]
        args=(c.motors,np.stack([c.probes]*2),np.array([[.05,0.],[1.,.9]]),torch.zeros(1,192))
        view=task.camera_view(codes,*args)
        self.assertEqual(view.prefix.images.shape,(2,12,192))
        self.assertTrue(torch.equal(view.prefix.images[0],view.prefix.images[1]))
        self.assertTrue(torch.equal(view.candidates[0],view.candidates[1]))
        self.assertFalse(view.prefix.images[:,2:].any())
        codes["current"]=codes["goal"]
        with self.assertRaises(ValueError):
            task.camera_view(codes,*args)


if __name__=="__main__":
    unittest.main()
