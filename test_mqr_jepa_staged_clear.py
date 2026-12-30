"""No-dataset checks for the CLEAR releases used for the staged PushT comparison."""
import importlib.util
import unittest

import numpy as np

from analysis import mqr_jepa_staged_clear as audit
from experiments import mqr_jepa_staged_clear as study


class ClearStopping(unittest.TestCase):
    def setUp(self):
        self.goal = np.zeros(7)
        self.x = np.zeros((50,7))
        self.x[:,3] = 42.

    def test_t25_does_not_reset_strict_hold(self):
        self.x[23:26,3] = 0.
        self.assertEqual(audit.first_hit(self.x,self.goal,"strict"),26)
        self.assertIsNone(audit.first_hit(self.x[:25],self.goal,"strict"))
        self.assertEqual(audit.first_hit(self.x,self.goal,"moderate"),24)

    def test_object_only_and_strict_inequality(self):
        self.x[:,0] = 21.
        self.x[:,3] = 10.
        self.assertIsNone(audit.first_hit(self.x,self.goal,"strict"))
        self.x[20:23,3] = 9.99
        self.assertEqual(audit.first_hit(self.x,self.goal,"strict"),23)
        self.assertIsNone(audit.first_hit(self.x,self.goal,"moderate"))

    def test_angle_and_gaps(self):
        self.x[:,3] = 0.
        self.x[::2,4] = np.deg2rad(11.)
        self.assertIsNone(audit.first_hit(self.x,self.goal,"strict"))
        self.assertEqual(audit.first_hit(self.x,self.goal,"moderate"),1)
        self.x[2,4] = 2*np.pi-.01
        self.assertEqual(audit.first_hit(self.x,self.goal,"strict"),4)

    def test_unchanged_grid(self):
        self.assertEqual(len(study.old.ARMS),13)
        self.assertEqual(set(study.old.WORLD),{"frozen","frozen_late","adjoint_ring_late",
                                                "adjoint_frozen_late"})
        with self.assertRaises(ValueError):
            audit.first_hit(self.x,self.goal,"best")

    def test_selective_readers_agree_without_dataset_scan(self):
        raw = dict(ep_offset={2: 9, 6: 50}, ep_len={2: 41, 6: 50},
                   pixels=np.arange(100), state=np.arange(100) * 4,
                   action=np.arange(200, dtype=np.float32).reshape(-1, 2))
        starts = [(2, 3), (6, 0), (2, 7)]
        view = study.selected(raw, starts)
        a = study.base.physical.camera.inputs(view, starts)
        b = audit.prior.spatial.replay.reconstruct(view, starts)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a[0], [12, 50, 16])
        np.testing.assert_array_equal(a[3][0, -3:], raw["action"][9:12])
        for field, index in (("pixels", 8), ("state", 13), ("action", slice(None)), ("action", (9, 12)),
                             ("pixels", True), ("pixels", np.bool_(False)), ("action", slice(9., 12.)),
                             ("action", slice(9, 13)), ("action", slice(9, 12, -1))):
            with self.assertRaises(ValueError):
                view[field][index]
        with self.assertRaises(ValueError):
            study.selected(raw, [(6, 25)])

    def test_world_only_receives_endpoints_and_history(self):
        raw = dict(ep_offset={3: 7}, ep_len={3: 40}, action=np.arange(100).reshape(50, 2),
                   pixels=np.arange(50*2*3*3).reshape(50, 2, 3, 3), state=np.arange(50))
        rows = study.WorldRows(raw, [(3, 8)])
        pair, = rows.load_chunk([3], [8], [34])
        np.testing.assert_array_equal(pair["pixels"].permute(0, 2, 3, 1), raw["pixels"][[15, 40]])
        np.testing.assert_array_equal(pair["state"], [15, 40])
        np.testing.assert_array_equal(rows.load_chunk([3], [3], [8])[0]["action"], raw["action"][10:15])
        with self.assertRaises((ValueError, AssertionError)):
            rows.load_chunk([3], [8], [9])

    @unittest.skipUnless(importlib.util.find_spec("stable_worldmodel") and
                         (study.clear.CLEAR/"clear_lewm").is_dir(),"Requires the local CLEAR environment")
    def test_native_clear_stop(self):
        s = np.array([150.,150.,320.,320.,.5,0.,0.],np.float32)
        u = np.zeros((25,2),np.float32)
        for level,stop in (("strict",3),("moderate",1)):
            t,hit,x,img = study.simulate(((s.copy(),s.copy()),6273,u),level=level)
            self.assertTrue(hit)
            self.assertEqual(t,stop)
            self.assertIsNone(img)
            self.assertEqual(x.shape,(27,10))
            p,last,_,rgb = audit.play((s.copy(),s.copy(),6273,u[:t],hit),level=level)
            np.testing.assert_array_equal(p,x)
            np.testing.assert_array_equal(last,x[-1])
            self.assertIsNone(rgb)


if __name__=="__main__":
    unittest.main()
