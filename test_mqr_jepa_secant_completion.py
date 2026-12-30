"""Replanning, end-of-prefix and actuator-coordinate checks."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_secant_completion as audit
from experiments import mqr_jepa_secant_completion as run


class CompletionTest(unittest.TestCase):
    def test_previous_action_storage_matches_release_for_single_survivor(self):
        for n,d in ((1,10),(1,25),(8,10)):
            past = torch.zeros(n,1,d)
            commands = []
            for j in range(5):
                tail = audit.history_tail(past,commands)
                self.assertEqual(tail.storage_offset(),j*d)
                self.assertEqual(tail.stride(),((j+1)*d,d,1))
                expected = commands[-1] if j else past[:,0]
                self.assertTrue(torch.equal(tail[:,0],expected))
                commands.append(torch.full((n,d),float(j+1)))

    def test_no_solve_after_exact_hit_at_25(self):
        success = np.array([[True,False,False,True,False],[False,True,False,False,True]])
        stops = np.where(success,4,25)
        stops[0,0] = 25
        live = run.active(success,stops)
        self.assertTrue(np.array_equal(live[:, :5],~success))
        self.assertFalse(live[0,5:].any())
        self.assertTrue(live[1,5:].all())
        stops[0,1] = 24
        with self.assertRaises(ValueError):
            run.active(success,stops)

    def test_camera_threshold_handles_discrete_quartiles(self):
        rng = np.random.default_rng(994)
        initial = rng.integers(256,size=(7,224,224,3),dtype=np.uint8)
        x = initial.copy()
        x[:,10:120] //= 3
        x[:,65:150] //= 2
        np.testing.assert_array_equal(audit.background(initial,x),run.sensor.local_frame(initial,x)[0])

    def test_candidate_amplitude_sign_and_zero_sum(self):
        for d in (2,5):
            x = np.random.default_rng(d).normal(size=(16,5,d*5)).astype("f")
            v = run.variants(x)
            np.testing.assert_array_equal(v,audit.proposals(x))
            np.testing.assert_array_equal(v[:,0],x)
            du = (v.astype(float)-v[:,:1]).reshape(16,5,25,d)
            self.assertLess(np.linalg.norm(du,axis=-1).max(),.120001)
            self.assertLess(np.abs(du[:,3:].sum(2)).max(),2.e-6)
            self.assertLess(np.abs(du[:,1::2]+du[:,2::2]).max(),1.e-6)

    def test_stationary_requests_do_not_gain_a_timing_correction(self):
        u = np.full((9,5,10),.1,dtype=np.float32)
        v = run.variants(u)
        np.testing.assert_array_equal(v[:,3],u)
        np.testing.assert_array_equal(v[:,4],u)
        np.testing.assert_array_equal(run.variants(u*0),v*0)
        with self.assertRaises(ValueError):
            run.variants(u[:,:,:9])

    def test_stopped_batch_has_no_call_or_fake_command(self):
        first = dict(success=np.ones((3,5),bool),stop=np.full((3,5),25))
        logs,values = run.solve(None,None,None,None,first,np.ones((2,2)))
        self.assertEqual(logs,[dict(slots=[])]*6)
        self.assertFalse(any(v.any() for v in values.values()))
        audit.verify_model(None,None,None,None,first,np.ones((2,2)),values,logs)
        values["commands"][0,5,0] = .5
        with self.assertRaises(ValueError):
            audit.verify_model(None,None,None,None,first,np.ones((2,2)),values,logs)


if __name__=="__main__":
    unittest.main()
