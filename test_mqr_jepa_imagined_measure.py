"""Exercise paired direction, temporal alignment and termination accounting on CPU."""
import unittest

import numpy as np

from analysis import mqr_jepa_imagined_measure as score


class TestAlignment(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(96317)
        self.z = rng.normal(size=(6,6,8))
        self.s = rng.normal(size=(6,6,7))
        self.s[:,:5,0] += 80.
        self.hits = np.zeros((6,25),bool)
        self.hits[:,-1] = True
        self.hits[0,1] = True

    def test_first_hit_separate_from_endpoint(self):
        x = score.errors(self.z[:,1:], self.z, self.z, self.s, self.s, self.hits)
        self.assertEqual(x["first"][0,0],2)
        np.testing.assert_array_equal(x["first"][1:,0],25)
        self.assertTrue(x["hit"].all())
        self.assertTrue(x["goal"][:,-1].all())
        self.assertFalse(x["goal"][:,:-1].any())
        for k in ("initial_mse","model","path","replay","path_yaw"):
            self.assertEqual(float(x[k].max()),0.)
        self.assertTrue(x["match_demo"].all())

    def test_direction_categories_and_ties(self):
        keys = ("imagined","measured","model","location","yaw","pusher","object","hit","goal")
        x = {k:np.zeros((3,4,1)) for k in keys}
        y = {k:np.zeros((3,4,1)) for k in keys}
        x["imagined"][:,:,0] = (0.,0.,1.,2.)
        x["measured"][:,:,0] = (0.,2.,0.,1.)
        for k in ("imagined","measured"):
            y[k].fill(1.)
        pairs = score.alignment(x,y)
        for i,k in enumerate(("both","imagined_only","measured_only","neither")):
            np.testing.assert_array_equal(np.flatnonzero(pairs[k][1]),[i])
        np.testing.assert_array_equal(pairs["gap"][0],[0.,2.,-1.,-1.])

    def test_shortest_circle_and_joint_distance(self):
        x = np.zeros((2,1,7))
        y = x.copy()
        x[:,:,4] = np.deg2rad(359.)
        y[:,:,4] = np.deg2rad(1.)
        x[:,0,0] = 15.
        x[1,0,2] = 15.
        report = score.distance(x,y)
        np.testing.assert_allclose(report["yaw"],2.,atol=1.e-12)
        self.assertEqual(report["goal"][:,0].tolist(),[True,False])

    def test_archive_includes_intermediate_images_and_outgoing_actions(self):
        rng = np.random.default_rng(9161)
        keys = np.array([1,31])
        archive = {"pixels":rng.integers(256,size=(60,3,3,3),dtype=np.uint8)}
        x = archive["pixels"][keys[:,None]+np.arange(0,26,5)]
        s = self.s[:2]
        u = rng.normal(size=(2,25,2)).astype("f")
        scale = np.array([[1.,3.],[.1,.6]],dtype="f")
        cached = ((u-scale[0])/scale[1]).reshape(2,5,10)
        def validate():
            score.observed.validate_archive(archive,keys,s,u,x,s.copy(),cached,scale.astype(float))
        validate()
        x[0,2,0,0,0] ^= 1
        with self.assertRaisesRegex(ValueError,"sequence"):
            validate()
        x[0,2,0,0,0] ^= 1
        u[1,-1,0] += .1
        with self.assertRaisesRegex(ValueError,"expert action"):
            validate()

    def test_fixed_command_model_error(self):
        measurement = self.z+2.
        x = score.errors(self.z[:,1:],self.z,measurement,self.s,self.s,self.hits)
        np.testing.assert_allclose(x["model"],4.)
        np.testing.assert_allclose(x["initial_mse"],4.)
        np.testing.assert_allclose(x["imagined"][:,-1],0.)
        np.testing.assert_allclose(x["measured"][:,-1],4.)

    def test_inconsistent_termination_rejected(self):
        self.hits[0,4] = True
        with self.assertRaisesRegex(ValueError, "hits"):
            score.errors(self.z[:,1:],self.z,self.z,self.s,self.s,self.hits)

    def test_no_silent_omission(self):
        z = np.tile(self.z[:,:1],(1,6,1))
        x = score.errors(z[:,1:],z,z,self.s,self.s,self.hits)
        self.assertFalse(x["match_demo"].any())
        self.assertFalse(x["real_ceiling"].any())
        with self.assertRaisesRegex(ValueError,"Misaligned"):
            score.errors(z[:,1:],z,z[:4],self.s,self.s,self.hits)


if __name__ == "__main__":
    unittest.main()
