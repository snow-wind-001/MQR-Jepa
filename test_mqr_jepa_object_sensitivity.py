import unittest

import numpy as np

from analysis import mqr_jepa_object_sensitivity as audit


class TestContactSensitivity(unittest.TestCase):
    def test_intersection_is_by_original_slot_and_supports_empty_sets(self):
        r = dict(a=np.array([1,3,5]),ring=np.array([0,1,5,7]),opposite=np.array([1,3,4,5]))
        common,idx = audit.common(r)
        np.testing.assert_array_equal(common,[1,5])
        for name,slot in idx.items():
            np.testing.assert_array_equal(r[name][slot],common)
        r["a"] = np.array([],dtype=int)
        self.assertEqual(len(audit.common(r)[0]),0)
        r["a"] = np.array([5,1])
        with self.assertRaises(ValueError):
            audit.common(r)

    def test_direction_includes_equal_and_inactive_cases(self):
        estimate = np.array([[0,0],[1,0],[0,2],[0,1]],float)
        measured = np.array([[0,2],[1,0],[0,-1],[0,0]],float)
        cases = audit.compare(estimate,measured)
        self.assertEqual(cases["both"],2)
        self.assertEqual(cases["cosine"],0.)
        self.assertEqual(cases["positive_rate"],.5)
        self.assertEqual(cases["mse"],float(np.square(estimate-measured).mean()))
        self.assertEqual(audit.direction(estimate,measured,measured),dict(
            n=4,plus=0,minus=3,tie=1,delta=3.5))

    def test_rotation_tangent_rejects_radial_amplitude(self):
        phi = np.array([1.2,3.1,-2.7])
        c = np.exp(1j*phi)
        x = np.column_stack([np.zeros((3,2)),c.real-1.,c.imag])
        change = np.column_stack([np.zeros((3,2)),c.real,c.imag])
        np.testing.assert_allclose(audit.tangent(change,x),0.,atol=1.e-11)
        change[:,2:] = np.column_stack([-c.imag,c.real])
        np.testing.assert_allclose(audit.tangent(change,x),1.,atol=1.e-11)

    def test_local_positions_and_orientation_are_subtracted_after_encoding(self):
        x = np.zeros((4,2,9))
        x[...,7:] = 1.
        x[:,1,5] = 1.
        pos,neg = x.copy(),x.copy()
        pos[:,1,1] = 16.
        neg[:,1,1] = -16.
        pos[:,1,4:6] = [-1.,0.]
        neg[:,1,4:6] = [1.,0.]
        v = dict(cls_late=x,goal_cls_late=pos,ring_command=np.zeros((4,25,2)),
                 ring_derivative=np.zeros((4,4,8)))
        measurements = dict(a=x,ring=pos,opposite=neg)
        d = {s+"_"+r:np.zeros((4,4)) for s in audit.run.FORKS for r in audit.run.READERS}
        result,n = audit.compare_images(v,measurements,np.arange(4),d,.25)
        self.assertEqual(n,4)
        np.testing.assert_allclose(result["measured"],np.tile([1.,0.,0.,1.],(4,1)))
        for k in measurements:
            measurements[k] = measurements[k][:0]
        empty,n = audit.compare_images(v,measurements,np.array([],int),d,.25)
        self.assertEqual(n,0)
        self.assertIsNone(audit.summarize([empty])["estimates"]["fixed"]["joint"]["mse"])

    def test_same_action_physical_drift_must_fail_but_image_drift_is_counted(self):
        names = ("a","ring","opposite")
        ids = np.arange(3)
        positions = {k:ids for k in names}
        v = {"plan_"+k:np.ones((3,25,2)) for k in names}
        groups = {k:dict(prefix=np.zeros((27,3,10)),cls_late=np.zeros((3,2,9)),
                         start=np.zeros((3,192)),nominal=np.ones((3,25,2))) for k in names}
        groups["ring"]["nominal"][1,0,1] += 1.e-8
        r = audit.batch_control(v,groups,ids,positions)
        self.assertEqual(r["a_vs_ring"]["nominal"]["changed"],1)
        groups["a"]["prefix"][-1,0,4] = 1.
        with self.assertRaises(ValueError):
            audit.batch_control(v,groups,ids,positions)

    def test_history_never_reads_later_commands(self):
        u = np.arange(40,dtype=np.float32).reshape(20,2)
        u[12:] = 99999.
        f = {"action":u,"ep_offset":np.array([0,10])}
        past = np.zeros((2,5,2),np.float32)
        past[1,-2:] = u[10:12]
        selected = audit.run.preceding(f,[[0,0],[1,2]],audit.run.digest(past))
        np.testing.assert_array_equal(selected,past[:,-1])


if __name__=="__main__":
    unittest.main()
