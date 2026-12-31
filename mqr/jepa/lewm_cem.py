"""CEM for pre-encoded LeWM observations with the public TwoRoom solve budget.

The official cost method receives the most recent embedding at one token
and five blocks of future actions. No actor, state variables, or goal
coordinates are required. CUDA capture replays one complete search iteration.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn


SAMPLES, ELITES, ROUNDS, BLOCKS, WIDTH = 300, 30, 30, 5, 10


class Plan(NamedTuple):
    """Final normalized action mean and sample standard deviation, plus elite cost."""
    mean: torch.Tensor
    std: torch.Tensor
    cost: torch.Tensor


def propose(mean: torch.Tensor, std: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Broadcast [B,5,10] moments to [B,300,5,10] and retain the mean as sample zero."""
    x = noise * std.unsqueeze(1) + mean.unsqueeze(1)
    x[:, 0] = mean
    return x


def refit(candidate: torch.Tensor, costs: torch.Tensor) -> Plan:
    """Update with the 30 cheapest plans and the unbiased sample standard deviation."""
    if (candidate.shape != (len(costs), SAMPLES, BLOCKS, WIDTH)
            or costs.shape != (len(candidate), SAMPLES)):
        raise ValueError("Expected a full TwoRoom candidate batch")
    best, idx = torch.topk(costs, k=ELITES, dim=1, largest=False)
    slots = torch.arange(len(candidate), device=candidate.device)[:,None].expand(-1, ELITES)
    elite = candidate[slots,idx]
    return Plan(elite.mean(dim=1), elite.std(dim=1), best.mean(dim=1))


def context(current: torch.Tensor, goal: torch.Tensor) -> dict:
    """Supply embeddings only. Dummy image slots carry the single context length."""
    if current.shape != goal.shape or current.ndim != 2 or current.size(1) != 192:
        raise ValueError("Expected current and goal codes [B,192]")
    def slots(x):
        return x[:,None,None,:].expand(-1,SAMPLES,-1,-1)
    dummy = current.new_zeros((len(current), SAMPLES, 1, 1))
    return dict(pixels=dummy, goal=dummy, emb=slots(current), goal_emb=slots(goal))


def step(model: nn.Module, current: torch.Tensor, goal: torch.Tensor,
         mean: torch.Tensor, std: torch.Tensor, noise: torch.Tensor) -> Plan:
    actions = propose(mean, std, noise)
    costs = model.get_cost(context(current, goal), actions)
    return refit(actions, costs)


class Planner:
    """Unbatched CEM using exactly the public CUDA random-number layout.

    A self-contained generator per request prevents completed rows from changing
    other origins' noise on the second solve. The arrays returned are owned copies.
    """

    @torch.inference_mode()
    def __init__(self, model: nn.Module) -> None:
        first = next(model.parameters())
        if (first.dtype != torch.float32 or first.device != torch.device("cuda:0")
                or model.training or any(p.requires_grad for p in model.parameters())):
            raise ValueError("Expected a frozen float32 CUDA model")
        self.model = model
        self.current, self.goal = [first.new_zeros((1,192)) for _ in range(2)]
        self.mean = first.new_zeros((1,BLOCKS,WIDTH))
        self.std = torch.ones_like(self.mean)
        self.cost = first.new_zeros(1)
        self.epsilon = first.new_zeros((1,SAMPLES,BLOCKS,WIDTH))
        self.rng = torch.Generator(device=first.device)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._iteration()
            with torch.cuda.graph(self.graph, stream=stream):
                self._iteration()
        torch.cuda.current_stream().wait_stream(stream)

    def _iteration(self) -> None:
        result = step(self.model, self.current, self.goal, self.mean, self.std, self.epsilon)
        self.mean.copy_(result.mean)
        self.std.copy_(result.std)
        self.cost.copy_(result.cost)

    @torch.inference_mode()
    def solve(self, current: torch.Tensor, goal: torch.Tensor, seed: int) -> Plan:
        if (not isinstance(seed, int) or seed<0 or
                any(x.shape!=(192,) or x.dtype!=self.current.dtype or x.device!=self.current.device
                    for x in (current, goal))):
            raise ValueError("One observation, one goal and one explicit search seed per call")
        self.rng.manual_seed(seed)
        self.current[0].copy_(current)
        self.goal[0].copy_(goal)
        self.mean.zero_()
        self.std.fill_(1.)
        for _ in range(ROUNDS):
            torch.randn(self.epsilon.shape, generator=self.rng, out=self.epsilon)
            self.graph.replay()
        return Plan(self.mean[0].clone(), self.std[0].clone(), self.cost[0].clone())
