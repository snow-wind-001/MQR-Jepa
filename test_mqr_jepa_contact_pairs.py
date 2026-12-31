"""Contact path pairing, exclusion and first-hit visibility."""
import unittest

import numpy as np
from analysis import mqr_jepa_contact_pairs as review

run = review.run


class ContactPairsTests(unittest.TestCase):
    def test_exclude_all_windows_by_recording(self):
        ix = run.restrict(np.array([18,5,9,7]), np.array([5,7,10]))
        np.testing.assert_array_equal(ix,[0,2])
        with self.assertRaises(ValueError):
            run.restrict(np.array([1,1]),np.array([3]))

    def test_distinct_end_conditions(self):
        rng = np.random.default_rng(613)
        u = rng.normal(size=(6,25,2)).astype("f")
        scale = np.array([.21,.19])
        pattern = np.repeat([1,1,-1,-1,0],5)
        d = (.12 * np.array([.6,.8])*scale)[None,:]*pattern[:,None]
        v = np.stack((u,u+d,u-d),axis=1).astype("f")
        review.time_checks(v,scale)
        self.assertGreater(float(np.max(abs(v[:,1,19]-v[:,2,19]))), .02)
        v[1,2,24,0] += .0001
        with self.assertRaises(ValueError):
            review.time_checks(v,scale)

    def test_missing_camera_never_enters_reader(self):
        frames = np.empty((1,3,4,224,224,3),dtype=np.uint8)
        present = np.zeros((1,3,4),dtype=bool)
        self.assertFalse(run.visible(frames,present,None).any())
        present[0,1,3] = True
        with self.assertRaises(ValueError):
            run.visible(frames,present,None)


if __name__=="__main__":
    unittest.main()
