"""Self-contained tests of order selection and the independent intervention checker."""
import unittest
from unittest.mock import patch

import numpy as np

from analysis import mqr_jepa_actuator_growth as review
from experiments import mqr_jepa_actuator_growth as run
from mqr.jepa import response_order as ro


class GrowthTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(291024)
        self.u = self.rng.uniform(-1, 1, (4,25,2))
        self.n = np.array([2,14,25,21])
        self.x = dict(first_request=self.u.copy(), stop=self.n.copy(),
                      q=self.rng.normal(size=(4+self.n.sum(),2)),
                      pixels=self.rng.normal(size=(4+self.n.sum(),2)))

    def test_prefix_does_not_reveal_later_stops_or_labels(self):
        a, data, lengths = run.evidence(self.x, 12)
        np.testing.assert_array_equal(lengths, [2,12,12,12])
        # Repack the same prefix under a different suffix structure.
        changed = dict(self.x, stop=np.array([2,18,12,14]))
        for k in data:
            starts = np.split(self.x[k][4:], self.n.cumsum()[:-1])
            ends = [np.vstack((z[:12], self.rng.normal(size=(max(0,b-12),2))))
                    for z,b in zip(starts,changed["stop"],strict=True)]
            changed[k] = np.concatenate([self.x[k][:4]]+ends)
        b, other, n = run.evidence(changed, 12)
        for k in data:
            np.testing.assert_array_equal(data[k], other[k])
            self.assertFalse(np.shares_memory(data[k], self.x[k]))
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(n,lengths)
        self.assertTrue((a[0,2:]==0).all())

    def test_equal_ordinary_recurrence(self):
        for d in range(5):
            for r in ro.POLES:
                np.testing.assert_allclose(ro.features(self.u,r,d), review.jordan(self.u,r,d),
                                           atol=8.e-13, rtol=0.)

    def test_augmented_refit_and_inverse(self):
        y = self.u*.3 + self.rng.normal(size=self.u.shape)*.3
        fitted = ro.fit_profiles(self.u, y, self.n, (0,1,4), ro.POLES, 1, device="cpu")
        for m in fitted:
            r, b = review.refit(self.u,y,self.n,m.depth,ro.POLES)
            self.assertEqual(r,m.pole)
            np.testing.assert_allclose(b,m.beta,atol=3.e-12)
            np.testing.assert_allclose(review.inverse(m.pack(),*self.u[:2]), ro.correct(m,*self.u[:2]),
                                       atol=1.e-6)

    def test_censored_excitation(self):
        short = np.full(4,2)
        self.assertEqual(review.excitation(self.u, short, 12,5)["rows"],0)
        r = review.excitation(self.u, self.n, 12,5)
        self.assertEqual(r["rows"],6)
        self.assertLess(r["rank"],10)
        self.assertIsNone(r["condition"])
        self.assertEqual(review.excitation(self.u, self.n, 25,1)["rows"],self.n.sum())

    def test_strongest_old_slot_blocks_marginal_admission(self):
        b = ro.Bank("static")
        b.stored[1] = ro.Slot(1,0.,np.eye(2)*.95)
        b.pending = (ro.Slot(2,0.,np.eye(2)*.89),)
        b.completed = 2
        b.touched[1] = 1
        x = self.u[:,:12]
        # Validation costs 0.100, 0.095 and 0.089, respectively.
        with patch.object(ro, "score", side_effect=[np.full(3,a) for a in (.100,.095,.089)]):
            r = b.choose(x,x,np.full(4,12))
        self.assertEqual(r.used.version,0)
        self.assertEqual(r.without_recall.version,2)
        self.assertFalse(r.was_dormant)

    def test_forecast_is_complete_on_early_termination(self):
        banks = {k:ro.Bank(k) for k in ro.ARM_NAMES}
        records, slots = run.select(banks,{},run.evidence(self.x,12))
        self.assertTrue(all(v["old"]==0 for v in records.values()))
        y = run.forecast(slots,self.u)
        np.testing.assert_array_equal(y,np.broadcast_to(self.u[:,12:],(len(ro.METHODS),4,13,2)))
        q = run.revise(slots,self.u,np.empty(0,int),np.empty((0,25,2)))
        self.assertEqual(q.shape,(len(ro.METHODS),0,25,2))

    def test_reuse_needs_intervening_dormancy_and_effect(self):
        def event(i, version, kind, changed):
            rec = dict(version=version, dormant=i>1 and version==1, depth=1)
            return dict(batch=i, condition=kind, choices=dict(grow=rec),
                        contrasts={"grow-original":dict(changed=1),
                                   "no_recall-grow":dict(changed=changed,saved=1,lost=0)})
        rows = [event(1,1,"B",1),event(2,2,"C",1),event(3,1,"B",1),
                event(4,2,"B",1),event(5,1,"B",1),event(6,2,"C",1),event(7,1,"B",0)]
        self.assertEqual([r["verified"] for r in review.strict_reuse(rows)], [True,False,False])
        self.assertEqual(review.signflip([1,1,1,1]),.125)

    def test_delayed_changes_never_sent(self):
        x = dict(active=np.array([1]))
        trace = dict(hit=np.zeros((2,4),int), plans=np.zeros((2,1,25,2)), motor=np.zeros((2,4,25,2)))
        trace["hit"][:,1] = 27
        trace["plans"][1,0,2:] = 1.
        trace["plans"][:,0,0] = [[1.,2.],[2.,1.]]
        for a in review.compare_actions(x,trace,0,1):
            self.assertEqual(a.sum(),0)
        trace["plans"][1,0,0] = 0.
        r,c,_ = review.compare_actions(x,trace,0,1)
        self.assertEqual((r.sum(),c.sum()), (1,0))


if __name__ == "__main__":
    unittest.main()
