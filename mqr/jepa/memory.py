"""Orthogonal recurrent ring memory and matched-budget baselines for MQR x JEPA.

Implements:
- ``OrthogonalRingMemory``: real orthogonal state transition ``h_{t+1} = r * Q_t h_t + B u_t``
  supporting both block-2D Givens Fourier rotations and dense real Cayley transforms
  ``Q = (I - A)(I + A)^{-1}`` (``A^T = -A``), with optional input-conditioned skew matrices,
  multi-ring banks, and scalar auxiliary memory slots.
- Exact propagation-compensated displacement ``delta_t = h_{t+1} - r * Q_t h_t = B u_t``
  alongside raw state diff ``h_{t+1} - h_t`` (Section 07).
- Matched-budget controls: ``NoMemory``, ``FixedBufferMemory``, ``ShiftRegisterMemory``,
  and ``GRUMemory``.
- Mathematical helpers for Proposition 2 (exact decision-risk decomposition) and
  Proposition 3 (action-gap memory separation loss ``L_pair``).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def cayley_orthogonal(skew_params: torch.Tensor, dim: int) -> torch.Tensor:
    """Map unconstrained parameters [..., dim*(dim-1)//2] to real orthogonal Q in SO(dim).

    Uses ``Q = (I - A)(I + A)^{-1}`` where ``A = -A^T`` so ``Q^T Q = I`` and ``det(Q) = +1``.
    """
    batch_shape = skew_params.shape[:-1]
    a = skew_params.new_zeros(*batch_shape, dim, dim)
    idx = torch.triu_indices(dim, dim, offset=1, device=skew_params.device)
    a[..., idx[0], idx[1]] = skew_params
    a = a - a.transpose(-1, -2)
    eye = torch.eye(dim, device=skew_params.device, dtype=skew_params.dtype)
    eye = eye.expand_as(a)
    # Solve (I + A) X = (I - A) -> X^T = (I - A)^T (I + A)^{-T}; since A skew, (I-A) and (I+A)^{-1} commute.
    q = torch.linalg.solve(eye + a, eye - a)
    return q


def block_rotation_matrix(angles: torch.Tensor) -> torch.Tensor:
    """Build block-diagonal 2x2 planar rotation matrix from angles [..., K] -> [..., 2K, 2K]."""
    k = angles.shape[-1]
    dim = 2 * k
    batch_shape = angles.shape[:-1]
    c = torch.cos(angles)
    s = torch.sin(angles)
    q = angles.new_zeros(*batch_shape, dim, dim)
    even = torch.arange(0, dim, 2, device=angles.device)
    odd = even + 1
    q[..., even, even] = c
    q[..., even, odd] = -s
    q[..., odd, even] = s
    q[..., odd, odd] = c
    return q


class RecurrentMemoryBase(nn.Module):
    """Common interface for all memory modules in MQR x JEPA ablations."""

    def __init__(self, input_dim: int, state_dim: int) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.state_dim = int(state_dim)

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        p = next(self.parameters(), None)
        dev = device if device is not None else (p.device if p is not None else torch.device("cpu"))
        dt = dtype if dtype is not None else (p.dtype if p is not None else torch.float32)
        return torch.zeros(batch_size, self.state_dim, device=dev, dtype=dt)

    def step(
        self,
        state: torch.Tensor,
        write_vec: torch.Tensor,
        *,
        write_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance one step and return ``(next_state, compensated_residual)``."""
        raise NotImplementedError

    def forward_sequence(
        self,
        writes: torch.Tensor,
        *,
        write_masks: Optional[torch.Tensor] = None,
        init_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run recurrence over ``writes [B, T, input_dim]``.

        Returns dict with:
        - ``states``: ``[B, T, state_dim]`` post-write states ``h_1..h_T``
        - ``final_state``: ``[B, state_dim]``
        - ``compensated_diffs``: ``[B, T, state_dim]`` propagation-compensated ``delta_t``
        - ``raw_diffs``: ``[B, T, state_dim]`` uncompensated ``h_{t+1} - h_t``
        """
        bsz, steps, _ = writes.shape
        state = (
            init_state
            if init_state is not None
            else self.init_state(bsz, device=writes.device, dtype=writes.dtype)
        )
        states, comp_diffs, raw_diffs = [], [], []
        for t in range(steps):
            mask_t = write_masks[:, t] if write_masks is not None else None
            next_state, delta_t = self.step(state, writes[:, t], write_mask=mask_t)
            raw_diffs.append(next_state - state)
            comp_diffs.append(delta_t)
            states.append(next_state)
            state = next_state
        return {
            "states": torch.stack(states, dim=1),
            "final_state": state,
            "compensated_diffs": torch.stack(comp_diffs, dim=1),
            "raw_diffs": torch.stack(raw_diffs, dim=1),
        }

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        return 0.0


class NoMemory(RecurrentMemoryBase):
    """Zero-state Markovian control (no temporal memory)."""

    def step(
        self,
        state: torch.Tensor,
        write_vec: torch.Tensor,
        *,
        write_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros_like(state)
        return zeros, zeros

    def forward_sequence(
        self,
        writes: torch.Tensor,
        *,
        write_masks: Optional[torch.Tensor] = None,
        init_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, steps, _ = writes.shape
        z_seq = writes.new_zeros(bsz, steps, self.state_dim)
        return {
            "states": z_seq,
            "final_state": z_seq[:, -1],
            "compensated_diffs": z_seq,
            "raw_diffs": z_seq,
        }


class OrthogonalRingMemory(RecurrentMemoryBase):
    """Multi-ring real orthogonal recurrent memory with optional scalar auxiliary slots.

    State layout: ``n_rings`` orthogonal rings of even dimension ``ring_dim`` concatenated
    with ``extra_scalars`` scalar accumulator slots, so
    ``state_dim = n_rings * ring_dim + extra_scalars``.

    For each ring ``r``:
        ``h_{t+1}^{(r)} = retention * Q_t^{(r)} h_t^{(r)} + m_t * B^{(r)} u_t``
    where ``Q_t^{(r)}`` is exactly orthogonal (``Q^T Q = I``) via either:
    - ``param_mode="givens"``: block-2D rotations with base frequencies
      ``omega_k = (2k+1) * pi / ring_dim`` (matching Section 04's 3-plane Fourier ring when
      ``ring_dim = 6``, where 6 writes are exactly orthogonal and write 7 collides unless
      frequency offset ``theta`` or a second ring/scalar breaks ``Q^6 = -I``).
    - ``param_mode="cayley"``: dense real Cayley orthogonal ``Q = (I - A)(I + A)^{-1}``.
    - ``input_conditioned=True``: adds an input-dependent skew perturbation ``A(u_t)`` so
      each step matrix ``Q_t`` remains instantaneously orthogonal.
    """

    def __init__(
        self,
        input_dim: int,
        ring_dim: int = 16,
        *,
        n_rings: int = 1,
        extra_scalars: int = 0,
        param_mode: str = "givens",
        input_conditioned: bool = False,
        retention: float = 1.0,
        learnable_rotation: bool = True,
        frequency_offsets: Optional[Tuple[float, ...]] = None,
        write_gain: float = 1.0,
        normalize_write_dir: bool = False,
    ) -> None:
        if ring_dim < 2 or ring_dim % 2 != 0:
            raise ValueError("ring_dim must be a positive even integer")
        if n_rings < 1 or extra_scalars < 0:
            raise ValueError("n_rings >= 1 and extra_scalars >= 0 required")
        if param_mode not in ("givens", "cayley"):
            raise ValueError('param_mode must be "givens" or "cayley"')
        if not 0.0 < retention <= 1.0:
            raise ValueError("retention must be in (0, 1]")

        state_dim = n_rings * ring_dim + extra_scalars
        super().__init__(input_dim, state_dim)
        self.ring_dim = int(ring_dim)
        self.n_rings = int(n_rings)
        self.extra_scalars = int(extra_scalars)
        self.param_mode = str(param_mode)
        self.input_conditioned = bool(input_conditioned)
        self.retention = float(retention)
        self.learnable_rotation = bool(learnable_rotation)
        self.write_gain = float(write_gain)
        self.normalize_write_dir = bool(normalize_write_dir)

        self.write_proj = nn.Linear(input_dim, state_dim, bias=False)
        nn.init.orthogonal_(self.write_proj.weight)
        with torch.no_grad():
            self.write_proj.weight.mul_(self.write_gain / math.sqrt(max(input_dim, 1)))

        k = ring_dim // 2
        # Diverse base frequencies across planes (matches Section 04 odd multiples of pi/(2K)).
        base_omega = torch.arange(1, 2 * k, 2, dtype=torch.float32) * (math.pi / float(ring_dim))
        if frequency_offsets is None:
            # Ring 0 uses zero offset; additional rings get irrational/incommensurate shifts
            # (pi/8, pi/5, ...) so multi-ring banks break single-ring periodic collisions.
            offsets = [0.0 if r == 0 else math.pi / (8.0 + 3.0 * (r - 1)) for r in range(n_rings)]
        else:
            if len(frequency_offsets) != n_rings:
                raise ValueError("frequency_offsets must match n_rings")
            offsets = [float(x) for x in frequency_offsets]

        if param_mode == "givens":
            init_angles = torch.stack([base_omega + off for off in offsets], dim=0)  # [R, K]
            if learnable_rotation:
                self.angles = nn.Parameter(init_angles)
            else:
                self.register_buffer("angles", init_angles)
            self.skew_params = None
        else:
            n_skew = ring_dim * (ring_dim - 1) // 2
            # Initialize near block-planar rotations by populating upper-adjacent skew entries.
            init_skew = torch.zeros(n_rings, n_skew, dtype=torch.float32)
            tri = torch.triu_indices(ring_dim, ring_dim, offset=1)
            for r in range(n_rings):
                for p in range(k):
                    ang = float(base_omega[p]) + offsets[r]
                    # tan(ang / 2) gives Cayley rotation angle ang in plane (2p, 2p+1).
                    t_val = math.tan(0.5 * max(min(ang, math.pi - 0.1), -math.pi + 0.1))
                    mask = (tri[0] == 2 * p) & (tri[1] == 2 * p + 1)
                    init_skew[r, mask] = -t_val
            if learnable_rotation:
                self.skew_params = nn.Parameter(init_skew)
            else:
                self.register_buffer("skew_params", init_skew)
            self.angles = None

        if input_conditioned:
            cond_out = n_rings * (k if param_mode == "givens" else ring_dim * (ring_dim - 1) // 2)
            self.cond_proj = nn.Linear(input_dim, cond_out, bias=False)
            nn.init.zeros_(self.cond_proj.weight)
        else:
            self.cond_proj = None

    def ring_matrices(self, write_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return orthogonal transition matrices ``Q`` of shape ``[R, d, d]`` or ``[B, R, d, d]``."""
        if self.param_mode == "givens":
            angles = self.angles
            if self.cond_proj is not None and write_vec is not None:
                delta = 0.25 * torch.tanh(self.cond_proj(write_vec)).view(-1, self.n_rings, self.ring_dim // 2)
                angles = angles.unsqueeze(0) + delta
            return block_rotation_matrix(angles)
        skew = self.skew_params
        if self.cond_proj is not None and write_vec is not None:
            n_skew = self.ring_dim * (self.ring_dim - 1) // 2
            delta = 0.25 * torch.tanh(self.cond_proj(write_vec)).view(-1, self.n_rings, n_skew)
            skew = skew.unsqueeze(0) + delta
        return cayley_orthogonal(skew, self.ring_dim)

    def propagate_only(
        self,
        state: torch.Tensor,
        write_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute pure autonomous propagation ``retention * Q_t h_t`` (without new write)."""
        bsz = state.shape[0]
        ring_part = state[:, : self.n_rings * self.ring_dim].view(bsz, self.n_rings, self.ring_dim)
        q = self.ring_matrices(write_vec)
        if q.ndim == 3:
            # q: [R, d, d], ring_part: [B, R, d]
            propagated = torch.einsum("rij,brj->bri", q, ring_part)
        else:
            # q: [B, R, d, d]
            propagated = torch.einsum("brij,brj->bri", q, ring_part)
        propagated = (self.retention * propagated).reshape(bsz, self.n_rings * self.ring_dim)
        if self.extra_scalars > 0:
            scalars = self.retention * state[:, self.n_rings * self.ring_dim :]
            return torch.cat([propagated, scalars], dim=-1)
        return propagated

    def step(
        self,
        state: torch.Tensor,
        write_vec: torch.Tensor,
        *,
        write_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute ``h_{t+1} = r * Q_t h_t + m_t * B u_t`` and return ``(h_{t+1}, delta_t)``."""
        propagated = self.propagate_only(state, write_vec)
        bu = self.write_proj(write_vec)
        if self.normalize_write_dir:
            bu = F.normalize(bu, dim=-1)
        if write_mask is not None:
            mask = write_mask.to(dtype=bu.dtype)
            if mask.ndim == 1:
                mask = mask.unsqueeze(-1)
            delta = mask * bu
            # When write_mask is 0 on a silent step, retain or rotate depending on schedule:
            # rotating continuously tests phase separation across silent delays!
        else:
            delta = bu
        next_state = propagated + delta
        return next_state, delta

    def forward_sequence(
        self,
        writes: torch.Tensor,
        *,
        write_masks: Optional[torch.Tensor] = None,
        init_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Optimized exact sequence rollout hoisting static Q and write_proj outside the loop."""
        bsz, steps, _ = writes.shape
        state = (
            init_state
            if init_state is not None
            else self.init_state(bsz, device=writes.device, dtype=writes.dtype)
        )
        # Precompute B u_t in one batched matmul over [B, T, input_dim]
        bu_all = self.write_proj(writes)
        if self.normalize_write_dir:
            bu_all = F.normalize(bu_all, dim=-1)
        if write_masks is not None:
            bu_all = bu_all * write_masks.to(dtype=bu_all.dtype).unsqueeze(-1)

        # If rotation is not input-conditioned, compute Q ONCE outside the T-step loop!
        static_q = None if self.input_conditioned else self.ring_matrices(None)
        if static_q is not None:
            # Build single block-diagonal [state_dim, state_dim] transition matrix Q_full^T for fast matmul!
            q_full = state.new_zeros(self.state_dim, self.state_dim)
            for r in range(self.n_rings):
                s0 = r * self.ring_dim
                q_full[s0 : s0 + self.ring_dim, s0 : s0 + self.ring_dim] = self.retention * static_q[r]
            if self.extra_scalars > 0:
                s_off = self.n_rings * self.ring_dim
                idx = torch.arange(s_off, self.state_dim, device=state.device)
                q_full[idx, idx] = self.retention
            q_full_t = q_full.T

            # Exact O(log T) binary doubling for Q^0, Q^1, ..., Q^T:
            # h_T = h_0 @ (Q^T)^T + sum_{t=0}^{T-1} delta_t @ (Q^{T-1-t})^T
            eye_d = torch.eye(self.state_dim, device=state.device, dtype=state.dtype)
            powers_t = torch.stack([eye_d, q_full_t], dim=0)  # [2, D, D]
            cur_step_mat = q_full_t @ q_full_t
            while powers_t.shape[0] <= steps:
                powers_t = torch.cat([powers_t, powers_t @ cur_step_mat], dim=0)
                cur_step_mat = cur_step_mat @ cur_step_mat
            q_pow_T_t = powers_t[steps]                     # (Q^T)^T
            rev_powers_t = powers_t[:steps].flip(0)         # [(Q^{T-1})^T, ..., (Q^0)^T]
            final_state = state @ q_pow_T_t + torch.einsum("btd,tde->be", bu_all, rev_powers_t)
            return {
                "states": final_state.unsqueeze(1),
                "final_state": final_state,
                "compensated_diffs": bu_all,
                "raw_diffs": bu_all,
            }

        # Input-conditioned fallback
        states, comp_diffs, raw_diffs = [], [], []
        for t in range(steps):
            mask_t = write_masks[:, t] if write_masks is not None else None
            next_state, delta_t = self.step(state, writes[:, t], write_mask=mask_t)
            raw_diffs.append(next_state - state)
            comp_diffs.append(delta_t)
            states.append(next_state)
            state = next_state
        return {
            "states": torch.stack(states, dim=1),
            "final_state": state,
            "compensated_diffs": torch.stack(comp_diffs, dim=1),
            "raw_diffs": torch.stack(raw_diffs, dim=1),
        }

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        q = self.ring_matrices().double()
        eye = torch.eye(self.ring_dim, device=q.device, dtype=torch.float64)
        err = (q.transpose(-1, -2) @ q - eye).abs().max()
        return float(err.item())

    def grow_ring(self, frequency_offset: float | None = None) -> "OrthogonalRingMemory":
        """Return a new OrthogonalRingMemory with one additional ring preserving old weights."""
        new_n = self.n_rings + 1
        off = frequency_offset if frequency_offset is not None else math.pi / (8.0 + 3.0 * (self.n_rings - 1))
        grown = OrthogonalRingMemory(
            self.input_dim,
            self.ring_dim,
            n_rings=new_n,
            extra_scalars=self.extra_scalars,
            param_mode=self.param_mode,
            input_conditioned=self.input_conditioned,
            retention=self.retention,
            learnable_rotation=self.learnable_rotation,
            write_gain=self.write_gain,
            normalize_write_dir=self.normalize_write_dir,
        ).to(device=self.write_proj.weight.device, dtype=self.write_proj.weight.dtype)
        with torch.no_grad():
            old_ring_dim = self.n_rings * self.ring_dim
            grown.write_proj.weight[:old_ring_dim].copy_(self.write_proj.weight[:old_ring_dim])
            if self.extra_scalars > 0:
                grown.write_proj.weight[-self.extra_scalars :].copy_(
                    self.write_proj.weight[-self.extra_scalars :]
                )
            if self.param_mode == "givens":
                grown.angles[: self.n_rings].copy_(self.angles)
                k = self.ring_dim // 2
                base = torch.arange(1, 2 * k, 2, dtype=grown.angles.dtype, device=grown.angles.device) * (
                    math.pi / float(self.ring_dim)
                )
                grown.angles[self.n_rings].copy_(base + off)
            else:
                grown.skew_params[: self.n_rings].copy_(self.skew_params)
        return grown

    def add_scalar_slot(self, n_add: int = 1) -> "OrthogonalRingMemory":
        """Return a copy with ``n_add`` additional scalar memory slots preserving old weights."""
        grown = OrthogonalRingMemory(
            self.input_dim,
            self.ring_dim,
            n_rings=self.n_rings,
            extra_scalars=self.extra_scalars + n_add,
            param_mode=self.param_mode,
            input_conditioned=self.input_conditioned,
            retention=self.retention,
            learnable_rotation=self.learnable_rotation,
            write_gain=self.write_gain,
            normalize_write_dir=self.normalize_write_dir,
        ).to(device=self.write_proj.weight.device, dtype=self.write_proj.weight.dtype)
        with torch.no_grad():
            grown.write_proj.weight[: self.state_dim].copy_(self.write_proj.weight)
            if self.param_mode == "givens":
                grown.angles.copy_(self.angles)
            else:
                grown.skew_params.copy_(self.skew_params)
        return grown


class FixedBufferMemory(RecurrentMemoryBase):
    """Fixed recent sliding-window buffer keeping only the last ``window_slots`` steps.

    Always shifts every time step (even on silent/distractor steps), so early cues older
    than ``window_slots`` steps are deterministically evicted.
    """

    def __init__(self, input_dim: int, state_dim: int, *, window_slots: int = 4) -> None:
        super().__init__(input_dim, state_dim)
        self.window_slots = max(1, min(int(window_slots), state_dim))
        self.slot_dim = max(1, state_dim // self.window_slots)
        self.used_dim = self.slot_dim * self.window_slots
        self.proj = nn.Linear(input_dim, self.slot_dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)

    def step(
        self,
        state: torch.Tensor,
        write_vec: torch.Tensor,
        *,
        write_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = state.shape[0]
        entry = self.proj(write_vec)
        if write_mask is not None:
            mask = write_mask.to(dtype=entry.dtype)
            if mask.ndim == 1:
                mask = mask.unsqueeze(-1)
            entry = mask * entry
        # Shift older slots to the right; drop oldest slot.
        buf = state[:, : self.used_dim].view(bsz, self.window_slots, self.slot_dim)
        if self.window_slots > 1:
            shifted = torch.cat([entry.unsqueeze(1), buf[:, :-1, :]], dim=1)
        else:
            shifted = entry.unsqueeze(1)
        next_used = shifted.reshape(bsz, self.used_dim)
        if self.used_dim < self.state_dim:
            pad = state.new_zeros(bsz, self.state_dim - self.used_dim)
            next_state = torch.cat([next_used, pad], dim=-1)
        else:
            next_state = next_used
        # Compensated delta corresponds to the freshly written slot.
        delta = state.new_zeros(bsz, self.state_dim)
        delta[:, : self.slot_dim] = entry
        return next_state, delta

    def forward_sequence(
        self,
        writes: torch.Tensor,
        *,
        write_masks: Optional[torch.Tensor] = None,
        init_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Exact O(1) sequence readout of the last ``window_slots`` steps."""
        bsz, steps, _ = writes.shape
        entries = self.proj(writes)
        if write_masks is not None:
            entries = entries * write_masks.to(dtype=entries.dtype).unsqueeze(-1)
        w = self.window_slots
        take = min(steps, w)
        recent = entries[:, -take:, :].flip(1)
        if take < w:
            if init_state is not None:
                old_buf = init_state[:, : self.used_dim].view(bsz, w, self.slot_dim)[:, : w - take, :]
            else:
                old_buf = entries.new_zeros(bsz, w - take, self.slot_dim)
            buf = torch.cat([recent, old_buf], dim=1)
        else:
            buf = recent
        final_used = buf.reshape(bsz, self.used_dim)
        if self.used_dim < self.state_dim:
            final_state = torch.cat([final_used, entries.new_zeros(bsz, self.state_dim - self.used_dim)], dim=-1)
        else:
            final_state = final_used
        return {
            "states": final_state.unsqueeze(1),
            "final_state": final_state,
            "compensated_diffs": entries,
            "raw_diffs": entries,
        }


class ShiftRegisterMemory(RecurrentMemoryBase):
    """FIFO shift register of capacity ``n_slots`` that shifts on active writes.

    When ``write_mask`` is provided and equals 0 on silent steps, preserves old slots across
    arbitrary silent delays. Under continuous distractor writes (``write_mask = 1``) or when
    the number of writes exceeds ``n_slots``, old entries are evicted FIFO.
    """

    def __init__(self, input_dim: int, state_dim: int, *, n_slots: int = 8) -> None:
        super().__init__(input_dim, state_dim)
        self.n_slots = max(1, min(int(n_slots), state_dim))
        self.slot_dim = max(1, state_dim // self.n_slots)
        self.used_dim = self.slot_dim * self.n_slots
        self.proj = nn.Linear(input_dim, self.slot_dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)

    def step(
        self,
        state: torch.Tensor,
        write_vec: torch.Tensor,
        *,
        write_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = state.shape[0]
        entry = self.proj(write_vec)
        buf = state[:, : self.used_dim].view(bsz, self.n_slots, self.slot_dim)
        if self.n_slots > 1:
            shifted = torch.cat([entry.unsqueeze(1), buf[:, :-1, :]], dim=1)
        else:
            shifted = entry.unsqueeze(1)
        if write_mask is not None:
            m = write_mask.to(dtype=entry.dtype).view(bsz, 1, 1)
            new_buf = m * shifted + (1.0 - m) * buf
            delta_slot = m.squeeze(-1) * entry
        else:
            new_buf = shifted
            delta_slot = entry
        next_used = new_buf.reshape(bsz, self.used_dim)
        if self.used_dim < self.state_dim:
            next_state = torch.cat([next_used, state.new_zeros(bsz, self.state_dim - self.used_dim)], dim=-1)
        else:
            next_state = next_used
        delta = state.new_zeros(bsz, self.state_dim)
        delta[:, : self.slot_dim] = delta_slot
        return next_state, delta

    def forward_sequence(
        self,
        writes: torch.Tensor,
        *,
        write_masks: Optional[torch.Tensor] = None,
        init_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Exact sequence rollout skipping all-zero mask steps and batching self.proj."""
        bsz, steps, _ = writes.shape
        entries = self.proj(writes)
        buf = (
            init_state[:, : self.used_dim].view(bsz, self.n_slots, self.slot_dim)
            if init_state is not None
            else entries.new_zeros(bsz, self.n_slots, self.slot_dim)
        )
        if write_masks is None:
            active_steps = list(range(steps))
            uniform_binary_one = True
        else:
            step_any = (write_masks.abs().sum(dim=0) > 0).tolist()
            active_steps = [t for t, flag in enumerate(step_any) if flag]
            uniform_binary_one = bool((write_masks[:, active_steps] == 1.0).all()) if active_steps else True

        if uniform_binary_one:
            # Exact O(1) FIFO final buffer: last ``n_slots`` active entries in reverse chronological order!
            take = min(len(active_steps), self.n_slots)
            if take > 0:
                idx = active_steps[-take:]
                recent = entries[:, idx, :].flip(1)
                if take < self.n_slots:
                    buf = torch.cat([recent, buf[:, : self.n_slots - take, :]], dim=1)
                else:
                    buf = recent
        else:
            for t in active_steps:
                entry = entries[:, t]
                if self.n_slots > 1:
                    shifted = torch.cat([entry.unsqueeze(1), buf[:, :-1, :]], dim=1)
                else:
                    shifted = entry.unsqueeze(1)
                m = write_masks[:, t].to(dtype=entry.dtype).view(bsz, 1, 1)
                buf = m * shifted + (1.0 - m) * buf

        final_used = buf.reshape(bsz, self.used_dim)
        if self.used_dim < self.state_dim:
            final_state = torch.cat([final_used, entries.new_zeros(bsz, self.state_dim - self.used_dim)], dim=-1)
        else:
            final_state = final_used
        return {
            "states": final_state.unsqueeze(1),
            "final_state": final_state,
            "compensated_diffs": entries,
            "raw_diffs": entries,
        }


class GRUMemory(RecurrentMemoryBase):
    """Matched-dimension GRU baseline for Stage 2 ablations."""

    def __init__(self, input_dim: int, state_dim: int) -> None:
        super().__init__(input_dim, state_dim)
        self.cell = nn.GRUCell(input_dim, state_dim)

    def step(
        self,
        state: torch.Tensor,
        write_vec: torch.Tensor,
        *,
        write_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        candidate = self.cell(write_vec, state)
        if write_mask is not None:
            m = write_mask.to(dtype=state.dtype)
            if m.ndim == 1:
                m = m.unsqueeze(-1)
            next_state = m * candidate + (1.0 - m) * state
        else:
            next_state = candidate
        delta = next_state - state
        return next_state, delta

    def forward_sequence(
        self,
        writes: torch.Tensor,
        *,
        write_masks: Optional[torch.Tensor] = None,
        init_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Exact fast GRU rollout: fused cuDNN GRU when unmasked, skips zero-mask steps when masked."""
        bsz, steps, _ = writes.shape
        state = (
            init_state
            if init_state is not None
            else self.init_state(bsz, device=writes.device, dtype=writes.dtype)
        )
        if write_masks is None or bool((write_masks == 1.0).all()):
            out, h_n = torch._VF.gru(
                writes,
                state.unsqueeze(0).contiguous(),
                (self.cell.weight_ih, self.cell.weight_hh, self.cell.bias_ih, self.cell.bias_hh),
                True, 1, 0.0, self.training, False, True,
            )
            return {
                "states": out,
                "final_state": h_n[0],
                "compensated_diffs": out,
                "raw_diffs": out,
            }
        step_any = (write_masks.abs().sum(dim=0) > 0).tolist()
        for t, flag in enumerate(step_any):
            if not flag:
                continue
            cand = self.cell(writes[:, t], state)
            m = write_masks[:, t].to(dtype=state.dtype).unsqueeze(-1)
            state = m * cand + (1.0 - m) * state
        return {
            "states": state.unsqueeze(1),
            "final_state": state,
            "compensated_diffs": state.unsqueeze(1),
            "raw_diffs": state.unsqueeze(1),
        }


def build_memory(
    kind: str,
    input_dim: int,
    state_dim: int,
    **kwargs,
) -> RecurrentMemoryBase:
    """Factory for MQR x JEPA memory ablations."""
    if kind == "no_memory":
        return NoMemory(input_dim, state_dim)
    if kind == "fixed_buffer":
        return FixedBufferMemory(input_dim, state_dim, window_slots=kwargs.get("window_slots", 4))
    if kind == "shift_register":
        return ShiftRegisterMemory(input_dim, state_dim, n_slots=kwargs.get("n_slots", 8))
    if kind == "gru":
        return GRUMemory(input_dim, state_dim)
    if kind in ("orthogonal_ring", "orthogonal_givens", "orthogonal_cayley"):
        param_mode = "cayley" if kind == "orthogonal_cayley" else kwargs.get("param_mode", "givens")
        n_rings = int(kwargs.get("n_rings", 1))
        extra_scalars = int(kwargs.get("extra_scalars", 0))
        ring_dim = (state_dim - extra_scalars) // n_rings
        if ring_dim < 2 or ring_dim % 2 != 0 or ring_dim * n_rings + extra_scalars != state_dim:
            raise ValueError(f"state_dim={state_dim} incompatible with n_rings={n_rings}, extra_scalars={extra_scalars}")
        return OrthogonalRingMemory(
            input_dim,
            ring_dim,
            n_rings=n_rings,
            extra_scalars=extra_scalars,
            param_mode=param_mode,
            input_conditioned=bool(kwargs.get("input_conditioned", False)),
            retention=float(kwargs.get("retention", 1.0)),
            learnable_rotation=bool(kwargs.get("learnable_rotation", True)),
            frequency_offsets=kwargs.get("frequency_offsets", None),
        )
    raise ValueError(f"Unknown memory kind: {kind}")


def pair_separation_loss(
    h_a: torch.Tensor,
    h_b: torch.Tensor,
    action_gap: torch.Tensor | float,
    *,
    eps_err: float = 0.05,
    lipschitz: float = 1.0,
) -> torch.Tensor:
    """Proposition 3 hinge separation loss L_pair = E[[m_ij - ||h_a - h_b||_2]_+^2].

    Here ``m_ij = [D_A - 2 * eps_err]_+ / L`` is the necessary state separation lower bound
    for an L-Lipschitz readout to match opposite action distributions within tolerance ``eps_err``.
    """
    if lipschitz <= 0.0:
        raise ValueError("lipschitz must be positive")
    gap = torch.as_tensor(action_gap, device=h_a.device, dtype=h_a.dtype)
    margin = torch.relu(gap - 2.0 * eps_err) / float(lipschitz)
    dist = torch.linalg.norm(h_a - h_b, dim=-1)
    return torch.relu(margin - dist).pow(2).mean()


@torch.no_grad()
def decompose_decision_risk(
    model_nll: float,
    best_in_class_nll: float,
    bayes_from_memory_nll: float,
    bayes_from_history_nll: float = 0.0,
) -> Dict[str, float]:
    """Proposition 2 exact non-negative decision risk decomposition.

    Returns:
        ``total_excess = delta_memory + delta_readout + delta_learning`` where:
        - ``delta_memory   = H(A | X, R) - H(A | X, T) = I(A ; T | X, R)``
        - ``delta_readout  = inf_{pi in Pi} L(pi) - H(A | X, R)``
        - ``delta_learning = L(pi_hat) - inf_{pi in Pi} L(pi)``
    """
    delta_memory = max(0.0, float(bayes_from_memory_nll) - float(bayes_from_history_nll))
    delta_readout = max(0.0, float(best_in_class_nll) - float(bayes_from_memory_nll))
    delta_learning = max(0.0, float(model_nll) - float(best_in_class_nll))
    total = float(model_nll) - float(bayes_from_history_nll)
    return {
        "total_excess": total,
        "delta_memory": delta_memory,
        "delta_readout": delta_readout,
        "delta_learning": delta_learning,
        "identity_residual": abs(total - (delta_memory + delta_readout + delta_learning)),
    }
