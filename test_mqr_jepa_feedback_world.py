"""Tests for chronological delivery, stale observations and protected final contacts."""
from __future__ import annotations

import unittest

import numpy as np

from experiments import mqr_jepa_feedback_world as live


class Delivery(unittest.TestCase):
    def setUp(self):
        self.past = np.random.default_rng(984).normal(size=(2,25,2)).astype(np.float32)
        self.adjusted = self.past.copy()
        self.adjusted[:,:20] *= .7
        self.slots = [0,3]

    def test_first_and_last(self):
        q = live.physical_slots(self.slots,self.past,self.adjusted,5)
        self.assertTrue(np.isnan(q["nominal"][[1,2,4]]).all())
        for t in range(50):
            a = np.zeros((5,2),np.float32)
            a[self.slots] = self.past[:,t%25]
            y = live.world.issue(a,self.slots,t,q)
            if t<25 or t>=45:
                np.testing.assert_array_equal(y,a)
            else:
                np.testing.assert_array_equal(y[self.slots],self.adjusted[:,t-25])

    def test_terminated_row_cannot_rejoin(self):
        q = live.physical_slots(self.slots,self.past,self.adjusted,5)
        with self.assertRaises(ValueError):
            live.world.issue(np.zeros((5,2),np.float32),[1],26,q)

    def test_no_duplicate_or_unordered_rows(self):
        for slots in ([0,0],[2,1],[0,5],[-1,1],[]):
            with self.assertRaises(ValueError):
                live.physical_slots(slots,self.past,self.adjusted,5)

    def test_check_issued_reference(self):
        q = live.physical_slots(self.slots,self.past,self.adjusted,5)
        with self.assertRaises(ValueError):
            live.world.issue(np.zeros((5,2),np.float32),self.slots,25,q)

    def test_tail_protected_in_float32(self):
        self.adjusted[:,-1]+=1.e-4
        with self.assertRaises(ValueError):
            live.physical_slots(self.slots,self.past,self.adjusted,5)
        with self.assertRaises(ValueError):
            live.physical_slots(self.slots,self.past,self.past.astype(float),5)


if __name__=="__main__":
    unittest.main()
