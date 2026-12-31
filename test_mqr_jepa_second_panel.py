"""Fast invariant checks for two E1 suffix policies without GPU, simulator or external data."""
from __future__ import annotations

import unittest

import numpy as np

from analysis import mqr_jepa_second_panel as audit
from experiments import mqr_jepa_second_panel as run


class SuffixTests(unittest.TestCase):
    def test_identity_is_per_slot_and_covers_whole_suffix(self):
        plans = np.zeros((5,25,2),np.float32)
        plans[1,-1,1] = 1.
        plans[2,0,1] = -0.
        plans[3] = plans[1]
        self.assertEqual(run.owners(plans).tolist(),[0,1,2,1,0])
        self.assertEqual(run.owners(plans[3:]).tolist(),[0,1])

    def test_repeated_episodes_are_one_cluster(self):
        sums,width = audit.clusters(np.array([12,7,12,7,12]),np.array([[1,0],[0,1],[1,0],[0,0],[1,0]]))
        self.assertEqual(width.tolist(),[2,3])
        self.assertEqual(sums.tolist(),[[0,1],[3,0]])
        self.assertEqual(audit.exact((sums[:,0]-sums[:,1]).tolist()),1.)
        rates = audit.sample(np.random.default_rng(1071),sums,width,503)
        self.assertEqual(set(map(tuple,rates)),{(1.,0.),(.6,.2),(0.,.5)})

    def test_only_commands_before_earlier_stop_count(self):
        left = np.ones((4,50,2))
        right = left.copy()
        right[:,25] = 2.
        right[2:,:] = 1.
        right[2:,-1] = 0.
        self.assertEqual(audit.common(left,right,np.array([25,26,49,50])).tolist(),[False,True,False,True])

    def test_frozen_camera_and_update_attribution(self):
        hits = np.zeros((4,len(run.NAMES)),bool)
        hits[0,run.NAMES.index("local_direct")] = True
        hits[:3,run.NAMES.index("local_value_frozen")] = True
        hits[:2,run.NAMES.index("local_value_ring")] = True
        self.assertEqual(audit.attribution(hits,"local_value_ring"),
                         dict(camera=1,without_update=2,measured=-1))
        self.assertEqual(audit.attribution(hits,"raw_content_ring"),
                         dict(camera=0,without_update=0,measured=0))

    def test_primary_and_mechanism_families(self):
        tests = audit.pairs()
        primary = [(x,y) for x,y,f in tests.values() if f=="primary"]
        self.assertEqual(primary,[("raw_content_ring","raw_direct"),("local_value_ring","local_direct")])
        self.assertEqual(len(tests),28)
        self.assertEqual(audit.holm(dict(first=.01,second=.011,last=.2)),dict(first=.03,second=.03,last=.2))

    def test_five_requests_are_in_public_units(self):
        rng = np.random.default_rng(1223)
        for d in (2,5):
            scale = rng.uniform(.1,1.7,(2,d))
            nominal = rng.normal(size=(3,5,5*d)).astype("f")
            requests = run.alternatives(nominal)
            choices = rng.integers(0,5,size=(3,len(run.METHODS)))
            physical = run.chosen(dict(requests=requests,choices=choices),scale)
            for j in range(5):
                candidate = run.temporal.replay.inverse(requests[:,j],scale)
                i,k = np.where(choices==j)
                self.assertTrue(np.array_equal(candidate[i],physical[i,k]))
            delta = (requests-nominal[:,None]).reshape(3,5,25,d)
            self.assertLessEqual(np.linalg.norm(delta,axis=-1).max(),.120001)


if __name__=="__main__":
    unittest.main()
