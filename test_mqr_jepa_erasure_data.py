"""No network, no weights and no GPU needed for split and erasure invariants."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_erasure_data as independent

data=independent.data


class ErasureDataTests(unittest.TestCase):
    def test_episodes_remain_exclusive(self):
        sizes=np.arange(1200)%25+81
        plan=data.separate(sizes,set(range(160)),set(range(400)))
        ids=np.concatenate([p[:,0] for p in plan.values()])
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(min(ids),160)
        for k in data.SIZES:
            e,t=plan[k].T
            self.assertGreaterEqual(min(e),400)
            self.assertTrue(((t>=55)&(t+25<sizes[e])).all())

    def test_11_frame_prediction_without_crossing_an_episode(self):
        f={"ep_len":np.array([95,96,100]),"ep_offset":np.array([0,95,191])}
        g=np.array([[2,61],[0,55]])
        i,n=data.mapping(f,g,False)
        np.testing.assert_array_equal(n,[81,81])
        self.assertEqual(i[55],252)
        self.assertEqual(i[81],0)
        spec=dict(origins=g.tolist(),split="dev",indices=data.digest(i))
        arrays=dict(lengths=n,z=np.zeros((len(i),192)),hidden=np.zeros((1,192)),actions=np.zeros((len(i),2)))
        np.testing.assert_array_equal(i,independent.check_episodes(spec,f["ep_len"],f["ep_offset"],arrays))
        spec["origins"][0][1]=54
        with self.assertRaises(ValueError):
            independent.check_episodes(spec,f["ep_len"],f["ep_offset"],arrays)

    def test_render_only(self):
        with data.room.native.simulator("tworoom") as env:
            env.reset(seed=917)
            pos=env.agent_position.clone()
            a=env.render()
            b=data.erased(env)
            self.assertTrue(torch.equal(pos,env.agent_position))
            np.testing.assert_array_equal(a,env.render())
            env._set_state(np.asarray([51.,92.],dtype=np.float32))
            np.testing.assert_array_equal(b,independent.hidden_image(env))
            self.assertFalse(np.array_equal(a,env.render()))
            self.assertFalse(np.array_equal(b,env.render()))


if __name__=="__main__":
    unittest.main()
