"""Exact candidate budget, history length and unbiased refit without a GPU."""
import unittest

import torch

from mqr.jepa import lewm_cem as cem


class CheckCost:
    def get_cost(self,info,actions):
        assert info["pixels"].shape==(2,300,1,1)
        assert info["emb"].shape==info["goal_emb"].shape==(2,300,1,192)
        assert actions.shape==(2,300,5,10)
        return actions.square().flatten(2).sum(-1)


class TestLeWMCEM(unittest.TestCase):
    def test_exact_candidate_count_and_variance(self):
        torch.manual_seed(719)
        mu = torch.randn(2,5,10)
        std = torch.rand_like(mu)
        eps = torch.randn(2,300,5,10)
        actions = cem.propose(mu,std,eps)
        self.assertTrue(torch.equal(actions[:,0],mu))
        costs = torch.arange(300,dtype=mu.dtype).expand(2,-1).clone()
        costs[1] = -costs[1]
        plan = cem.refit(actions,costs)
        best = torch.stack([actions[0,:30],actions[1,-30:].flip(0)])
        torch.testing.assert_close(plan.mean,best.mean(1))
        torch.testing.assert_close(plan.std,best.std(1,correction=1))
        self.assertEqual(cem.ROUNDS,30)
        with self.assertRaises(ValueError):
            cem.refit(actions[:,:40],costs[:,:40])

    def test_all_five_future_blocks(self):
        eps = torch.ones(2,300,5,10)
        current = torch.ones(2,192)
        goal = torch.zeros_like(current)
        result = cem.step(CheckCost(),current,goal,eps[:,0]*0.,eps[:,0],eps)
        torch.testing.assert_close(result.cost,torch.full((2,),50.*29./30.))
        torch.testing.assert_close(result.mean,torch.full((2,5,10),29./30.))
        with self.assertRaises(ValueError):
            cem.context(current[:,None],goal)


if __name__=="__main__":
    unittest.main()
