"""Disable selected output blocks without disabling causal memory writes."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .imagined_policy import ImaginedPolicy, Memory, Trajectory

WINDOWS = ("DD", "DR", "RD", "RR")
ALL = (*WINDOWS, *(prefix+"_"+op for prefix in ("DR", "RR") for op in ("reset", "current", "swap")))


@dataclass(frozen=True)
class WindowMemory:
    main: Memory
    shadow: Memory | None = None

    @property
    def count(self) -> int:
        return self.main.count

    @property
    def h(self) -> torch.Tensor:
        return self.main.h


class WindowPolicy(nn.Module):
    """Either use Direct (D) or the trained policy increment (R) for blocks 1-4 and 5.

    Even D blocks write a shadow state, so DR may query the memory formed
    under the original prefix. The method 'off' keeps an entire solve neutral.
    """

    def __init__(self, policy: ImaginedPolicy, window: str):
        super().__init__()
        if window not in ALL or policy.training or policy.mode != "ring":
            raise ValueError("Expected an eval-mode policy ring and two registered windows")
        self.policy = policy
        self.window, _, self.ablation = window.partition("_")
        self.width, self.action_dim = policy.width, policy.action_dim
        self.eval()

    @property
    def initial(self) -> torch.Tensor:
        return self.policy.initial

    def start(self, batch: int) -> WindowMemory:
        main = self.policy.start(batch)
        return WindowMemory(main, main if self.ablation == "swap" else None)

    def step(self, z: torch.Tensor, intent: torch.Tensor, suggestion: torch.Tensor,
             previous: torch.Tensor, state: WindowMemory, method: str = "keep") -> tuple[torch.Tensor, WindowMemory]:
        """Write from the current proposal, mask its output, then feed back exactly the issued action."""
        if method not in ("keep", "off") or self.training:
            raise ValueError("Only the specified first-solve window or disabled solve is permitted")
        before, shadow = state.main, None
        extra = self.ablation if method == "keep" else ""
        if extra == "swap":
            if state.shadow is None or state.shadow.count != state.count:
                raise ValueError("Missing or stale shadow trajectory")
            if state.count < 4:
                _, shadow = self.policy.step(z, intent, suggestion, previous, state.shadow, "swap")
            else:
                before = state.shadow
        elif extra and state.count == 4:
            method = extra
        change, new = self.policy.step(z, intent, suggestion, previous, before, method)
        enable = self.window[int(state.count == 4)] == "R" and method != "off"
        return (change if enable else torch.zeros_like(change)), WindowMemory(new, shadow)

    def plan(self, model: nn.Module, start: torch.Tensor, goal: torch.Tensor,
             previous: torch.Tensor, *, method: str = "keep") -> Trajectory:
        return ImaginedPolicy.plan(self, model, start, goal, previous, method=method)
