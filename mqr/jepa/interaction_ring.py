"""Noncommuting rotations conditioned on observed interaction tokens."""
from __future__ import annotations

import torch
from torch import nn

from mqr.jepa.zero_fusion import apply_cyclic_givens


class HistoryRing(nn.Module):
    """A unit state updated by two overlapping banks of proper rotations.

    The state update is orthogonal for a fixed input, not an isometry of the
    input space. A zero feature vector is an exact identity operation.
    """

    def __init__(self, input_dim: int, width: int = 16, seed: int = 0):
        super().__init__()
        if input_dim < 1 or width < 4 or width % 2:
            raise ValueError("Positive input dimension and even width >= 4 required")
        self.input_dim, self.width = input_dim, width
        rng = torch.Generator(device="cpu").manual_seed(seed)
        self.weight = nn.Parameter(torch.randn(width, input_dim, generator=rng) / input_dim**.5)
        self.register_buffer("origin", torch.full((width,), width**-.5))

    def initial(self, batch: int) -> torch.Tensor:
        """Return independent [batch,width] unit states on the module device."""
        if batch < 1:
            raise ValueError("Expected positive batch size")
        return self.origin.expand(batch, -1).clone()

    def step(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Write a [B,input_dim] token after the corresponding observation."""
        if x.ndim != 2 or x.shape[1] != self.input_dim or h.shape != (len(x), self.width):
            raise ValueError("Bad input or state shape")
        even, odd = (.65 * torch.tanh(nn.functional.linear(x, self.weight))).chunk(2, -1)
        return apply_cyclic_givens(h, even, odd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch-first sequence [B,T,input_dim] into [B,width]."""
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError("Bad input sequence shape")
        h = self.initial(len(x))
        for token in x.unbind(dim=1):
            h = self.step(token, h)
        return h


class MemoryBranch(nn.Module):
    """One bounded shared-memory increment for a frozen 16-D P1 controller.

    All branches use exactly the same stream of tokens and start at zero
    output. The temporal cache exposes the most recent three writes.
    """
    def __init__(self, kind: str, seed: int):
        super().__init__()
        self.kind = kind
        width = {"ring": 16, "instant": 16, "gru": 6, "cache": 66}[kind]
        self.width = width
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if kind == "ring":
                self.cell = HistoryRing(22, width, seed)
            elif kind == "gru":
                self.cell = nn.GRUCell(22, width)
            elif kind == "instant":
                self.cell = nn.Linear(22, width, bias=False)
            self.projection = nn.Linear(width, 16, bias=False)
        nn.init.zeros_(self.projection.weight)

    def initial(self, batch: int) -> torch.Tensor:
        if self.kind == "ring":
            return self.cell.initial(batch)
        return self.projection.weight.new_zeros(batch, self.width)

    def write(self, token: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if self.kind == "ring":
            return self.cell.step(token, state)
        if self.kind == "gru":
            return self.cell(token, state)
        if self.kind == "instant":
            return self.cell(token).tanh()
        return torch.cat((token, state[:, :-22]), -1)

    def read(self, state: torch.Tensor) -> torch.Tensor:
        return .35 * torch.tanh(self.projection(state))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """[B,10+T,22] probe + navigation tokens to [B,T,16] increments.

        Navigation origin t=0 is the last real probe state, without an update
        on the fixture reset. Later decisions consume the preceding transition.
        """
        if tokens.ndim != 3 or tokens.shape[1] < 10 or tokens.shape[2] != 22:
            raise ValueError("Expected ten probe writes and optional navigation writes")
        h, out = self.initial(len(tokens)), []
        for i, token in enumerate(tokens.unbind(1)):
            h = self.write(token, h)
            if i >= 9:
                out.append(h)
        return self.read(torch.stack(out, 1))


class GrowingMemory(nn.Module):
    """Append a branch without changing prior weights or their contributions."""
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList()

    def grow(self, kind: str, seed: int) -> MemoryBranch:
        branch = MemoryBranch(kind, seed)
        if self.branches:
            branch.to(self.branches[0].projection.weight)
        self.branches.append(branch)
        return branch

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        for branch in self.branches:
            memory = memory + branch(tokens)
        return memory
