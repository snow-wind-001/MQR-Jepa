"""Small independent checks for frozen video diagnostics, without a video dependency."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_recorded_content as audit
from experiments import mqr_jepa_recorded_content as run


class ContentTests(unittest.TestCase):
    def test_selection_never_uses_query_label_or_future_episodes(self):
        rng = np.random.default_rng(919)
        x = rng.normal(size=(909,11,9))
        x[1:8] = x[0]
        x[558] = x[0]
        indices = run.indices(x)
        np.testing.assert_array_equal(indices,audit.matches(x))
        np.testing.assert_array_equal(indices[0],np.tile(np.arange(5),(3,1)))
        self.assertTrue((indices<558).all())
        x[559:] *= 100.
        np.testing.assert_array_equal(indices[0],run.indices(x)[0])

    def test_order_of_averaging(self):
        ids = np.r_[np.zeros(558,int),np.full(296,80),np.arange(81,136)]
        labels = np.zeros(909)
        labels[558:558+296] = 2.
        labels[-55:] = 1.
        idx = np.tile(np.arange(5),(351,1))
        score,_ = audit.trial(labels,idx,ids,False)
        self.assertAlmostEqual(score["mse"],59./56.)
        self.assertEqual(score["relative"],1.)
        idx[0,0] = 558
        with self.assertRaises(ValueError):
            audit.trial(labels,idx,ids,False)

    def test_real_chronology(self):
        raw = np.zeros((3,50,2))
        raw[0,24] = 2.
        raw[1,25:] = 90.
        table = dict(starts=np.array([[3,0],[3,25],[4,0]]),raw=raw)
        np.testing.assert_array_equal(run.motion(table),[[1.5,1.5],[.5,.5],[0.,0.]])
        table["starts"][1,1] = 40
        with self.assertRaises(ValueError):
            run.motion(table)

    def test_unique_real_frames(self):
        x = np.arange(8,dtype=float).reshape(4,2)
        ids = np.array([[1,2],[2,3]])
        origins = np.array([[1,0],[1,1]])
        z = x[ids]
        data,ep = audit.unique_representation(z,ids,origins)
        np.testing.assert_array_equal(data,x[1:])
        self.assertEqual(len(ep),3)
        z[1,0] *= -1
        with self.assertRaises(ValueError):
            audit.unique_representation(z,ids,origins)

    def test_marker_stages(self):
        x = np.tile(np.array([40,80,120,165,20,190,80,25],float),(4,3,1))
        x[:,2,0] += 30
        x[1,2,0] -= 30
        x[2,0,3] = 2
        u = np.array([[10.,0.],[10.,0.],[10.,0.],[-10.,0.]])
        mask = run.gates(x,u)
        np.testing.assert_array_equal(mask,audit.check_gates(x,u))
        cover = audit.coverage(mask,np.array([1,1,2,2]))
        self.assertEqual(cover["aligned"]["windows"],1)
        self.assertEqual(cover["moved"]["windows"],2)


if __name__=="__main__":
    unittest.main()
