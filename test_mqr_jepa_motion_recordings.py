"""Check that observed writes, targets and command conditions remain separated on UR5."""
import unittest

import numpy as np
import torch

from analysis import mqr_jepa_motion_recordings as a
from test_mqr_jepa_predictor_control import DirectToy

run = a.run


class RecordingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(823)
        self.model = DirectToy().eval().requires_grad_(False)
        self.past = run.history.Prefix(torch.randn(4,6,12),torch.randn(4,5,4))
        self.goal = torch.randn(4,12)
        self.u = {k:torch.randn(4,5,4) for k in ("actual","wrong","zero")}
        self.nets = {}
        for key,(kind,_) in {**run.simulated.train.RECIPES,"frozen":("frozen",False)}.items():
            net = run.history.MotionMemory(kind,width=12,action_dim=4,memory=8,rank=4)
            for p in net.parameters():
                torch.nn.init.normal_(p,std=.04)
            self.nets[key] = net.eval().requires_grad_(False)
        self.params = {k:(net.kind,a.fit.state(net)) for k,net in self.nets.items()}

    def test_every_forecast_rebuilt_from_submitted_prefix(self):
        data = run.forecast_batch(self.model,self.nets,self.past,self.u)
        p = self.past
        for name in run.PREDICTIONS:
            key,stimulus = run.STIMULI.get(name,(name,"actual"))
            recipe = run.PREDICT[key]
            result = a.verify_memory(self.model,p.z,p.actions,data["past"],data[name],self.u[stimulus],
                                     self.params[recipe[0]],recipe)
            self.assertLess(result,2.e-5)
        with self.assertRaisesRegex(ValueError,"disagreement"):
            a.verify_memory(self.model,p.z,p.actions,data["past"],data["warm"],self.u["wrong"],
                            self.params["ring"],run.PREDICT["warm"])

    def test_goal_plan_never_sees_commands(self):
        data = run.policy_batch(self.model,self.nets,self.past,self.goal)
        p = self.past
        old = run.history.observed(self.model,p)
        for name,recipe in run.POLICY.items():
            path,command = data["path_"+name],data[name]
            a.verify_actor(self.model,p.current,p.actions[:,-1:],self.goal,path,command)
            result = a.verify_memory(self.model,p.z,p.actions,old,path,command,self.params[recipe[0]],recipe)
            self.assertLess(result,2.e-5)
        changed = data["ring"].clone()
        changed[:,2] *= -1.
        with self.assertRaisesRegex(ValueError,"Actor"):
            a.verify_actor(self.model,p.current,p.actions[:,-1:],self.goal,data["path_ring"],changed)

    def test_ar_context_and_extra_memory_are_separate(self):
        p = self.past
        changed = run.history.Prefix(p.z.clone(),p.actions.clone())
        changed.z[:,:3] *= -1.
        base = run.forecast_batch(self.model,self.nets,p,self.u)
        other = run.forecast_batch(self.model,self.nets,changed,self.u)
        for name in (*run.COLD,"context_ring"):
            self.assertTrue(torch.equal(base[name],other[name]))
        self.assertFalse(torch.equal(base["warm"],other["warm"]))
        later = {k:u.clone() for k,u in self.u.items()}
        later["actual"][:,2:] *= -1.
        altered = run.forecast_batch(self.model,self.nets,p,later)
        for name in run.PREDICT:
            self.assertTrue(torch.equal(base[name][:,:2],altered[name][:,:2]))

    def test_scoring_uses_episode_not_window_or_camera(self):
        delta = np.linspace(-1.,2.,56)
        self.assertAlmostEqual(a.paired(delta)["gain"],.5)
        self.assertAlmostEqual(a.paired(delta[-14:])["p"],2./2**14)
        with self.assertRaises(ValueError):
            a.paired(np.tile(delta,6))
        with self.assertRaises(ValueError):
            a.paired(np.zeros(351))

    def test_negative_commands_are_physical_zero_or_different_episode(self):
        data = dict(starts=np.stack((np.arange(80,104),np.zeros(24,dtype=int)),axis=1),
                    statistics=np.array([[4.,1.],[2.,2.]]),
                    actions=np.arange(24*100,dtype=np.float32).reshape(24,10,10))
        y = run.commands(data)
        self.assertTrue(np.all(y["wrong"][:,0,0]!=y["actual"][:,0,0]))
        np.testing.assert_array_equal(y["zero"][0,4],[-2.,-.5]*5)
        earlier = y["actual"].copy()
        data["actions"][:] = 1.
        np.testing.assert_array_equal(y["actual"],earlier)

    def test_retrospective_test_does_not_need_an_earlier_gallery(self):
        ids = np.repeat(np.arange(120,128),2)
        y = np.arange(32.).reshape(16,2)
        items = a.within_split(y,y,y,ids)
        other = y.copy()
        other[:4] = y[4:8]
        changed = a.within_split(y,other,other,ids)
        self.assertEqual(items["retrieve_within"][2:],changed["retrieve_within"][2:])
        self.assertEqual(items["pair_within"][2:],changed["pair_within"][2:])

    def test_support_is_never_an_extra_evaluation_split(self):
        x = np.array([[0,2],[1,5]])
        self.assertEqual(list(run.groups({"starts":x})),["support"])
        with self.assertRaisesRegex(ValueError,"trajectory"):
            run.groups(dict(starts=np.array([[0,0],[80,0]])))


if __name__=="__main__":
    unittest.main()
