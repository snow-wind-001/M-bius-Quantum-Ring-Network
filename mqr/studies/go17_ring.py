"""Two-ring stream student with function-preserving growth and a shared nonlinear decision rule."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mqr.studies.go17_history import FEATURES, POINT_BAND, observations
from mqr.unitary import CyclicGivensUnistochasticParam


DIM, READ, HIDDEN, GRU_DIM = 16, 8, 24, 12
ARMS = ("single", "independent", "coupled", "growth", "pool", "scheduled", "gru")
ROUTES = ("permutation", "similar")


class RingSlot(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        self.rotation = CyclicGivensUnistochasticParam(DIM, layers=2, base_seed=seed, base_scale=0.12)
        self.write = nn.Linear(FEATURES, DIM, bias=False)
        self.read = nn.Linear(DIM, READ, bias=False)


class Student(nn.Module):
    """Scores a legal upper/lower continuation from [batch,time] public move histories."""

    decision_macs = 4 * READ * HIDDEN + HIDDEN

    def __init__(self, seed: int, arm: str):
        super().__init__()
        if arm not in ARMS + ROUTES:
            raise ValueError(arm)
        self.arm, self.seed, self.active = arm, seed, 1
        self.slots = nn.ModuleList()
        self.edge = None
        self.meter = None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.decision = nn.Sequential(nn.Linear(4 * READ, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))
            if arm == "gru":
                self.gru = nn.GRUCell(FEATURES, GRU_DIM)
                self.gru_read = nn.Linear(GRU_DIM, READ, bias=False)
            else:
                self.slots.append(RingSlot(seed + 7))
        if arm in ("coupled", "independent", "pool", "scheduled") + ROUTES:
            self.allocate(preserve=arm in ("pool", "scheduled"))
            if arm in ("coupled", "independent", "scheduled") + ROUTES:
                self.active = 2

    def allocate(self, *, preserve: bool) -> None:
        """Allocate the second branch once; zero its output and mixing at online birth."""
        if len(self.slots) != 1 or self.arm == "gru":
            raise ValueError("Expected one allocated ring")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + 931)
            slot = RingSlot(self.seed + 37)
            edge = nn.Linear(FEATURES, DIM)
            if preserve:
                nn.init.zeros_(slot.read.weight)
                nn.init.zeros_(edge.weight)
                nn.init.zeros_(edge.bias)
            self.slots.append(slot)
            self.edge = edge

    def live_parameters(self) -> list[nn.Parameter]:
        if self.arm == "gru":
            return list(self.parameters())
        base = list(self.decision.parameters()) + list(self.slots[0].parameters())
        if self.active == 2:
            base.extend(self.slots[1].parameters())
            base.extend(self.edge.parameters())
        return base

    def structural_bytes(self) -> dict:
        byte_count = lambda ts: sum(t.numel() * t.element_size() for t in ts)
        width = GRU_DIM if self.arm == "gru" else DIM * self.active
        return dict(
            allocated_params=sum(p.numel() for p in self.parameters()),
            live_params=sum(p.numel() for p in self.live_parameters()),
            parameters=byte_count(self.parameters()),
            fixed_buffers=byte_count(self.buffers()),
            state=4 * 4 * width,
            full_position_state=4 * 100 * width,
        )

    def mix(
        self, a: torch.Tensor, b: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use the same number of plane rotations on cross-ring or within-ring coordinates."""
        if self.arm == "permutation":
            return cosine * a + sine * b, sine * a + cosine * b
        if self.arm == "similar":
            return cosine * a - 2 * sine * b, 0.5 * sine * a + cosine * b
        if self.arm != "independent":
            return cosine * a - sine * b, sine * a + cosine * b
        c0, c1 = cosine.chunk(2, dim=-1)
        s0, s1 = sine.chunk(2, dim=-1)
        a0, a1 = a.chunk(2, dim=-1)
        b0, b1 = b.chunk(2, dim=-1)
        return (
            torch.cat((c0 * a0 - s0 * a1, s0 * a0 + c0 * a1), dim=-1),
            torch.cat((c1 * b0 - s1 * b1, s1 * b0 + c1 * b1), dim=-1),
        )

    def history_inputs(self, moves: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return public features, regional sites, validity, points and the point-to-site map."""
        features, sites, valid = observations(moves)
        return features, sites, valid, moves, POINT_BAND[:100]

    def forward(
        self,
        moves: torch.Tensor,
        *,
        cut: bool = False,
        full_positions: bool = False,
        initial: tuple[torch.Tensor, ...] | None = None,
        return_state: bool = False,
    ):
        """Exact four-band sums suffice for signed linear carry and this region-sum readout."""
        x, groups, valid, points, point_sites = self.history_inputs(moves)
        batch, steps = points.shape
        sites = 100 if full_positions else 4
        index = points.long().clamp_max(99) if full_positions else groups
        address = F.one_hot(index, sites).to(x) * valid.unsqueeze(-1)
        if self.arm == "gru":
            if full_positions:
                raise ValueError("The nonlinear GRU is defined on four sites")
            h = x.new_zeros(batch * sites, GRU_DIM)
            drives = x[:, :, None] * (address[:, :, :, None] + 0.125)
            for t in range(steps):
                h = self.gru(drives[:, t].reshape(-1, FEATURES), h)
            content = self.gru_read(h.reshape(batch, sites, GRU_DIM))
            macs = steps * sites * 3 * GRU_DIM * (FEATURES + GRU_DIM) + sites * GRU_DIM * READ
        else:
            slots = list(self.slots)[: self.active]
            identity = torch.eye(DIM, device=x.device, dtype=x.dtype)
            maps = [slot.rotation.apply_orthogonal(identity) for slot in slots]
            drives = [slot.write(x).tanh() for slot in slots]
            states = list(initial) if initial is not None else [x.new_zeros(batch, sites, DIM) for _ in slots]
            coupled = self.active == 2 and not cut
            if coupled:
                drive = self.edge(x)
                if self.arm == "permutation":
                    probability = drive.sigmoid()
                    swap = (probability >= 0.5).to(x) + (probability - probability.detach())
                    c, s = (1 - swap).unsqueeze(2), swap.unsqueeze(2)
                else:
                    angles = 1.4 * drive.tanh()
                    c, s = angles.cos().unsqueeze(2), angles.sin().unsqueeze(2)
            for t in range(steps):
                carried = [state @ mat for state, mat in zip(states, maps)]
                if coupled:
                    carried = self.mix(*carried, c[:, t], s[:, t])
                states = [
                    rho * value + address[:, t, :, None] * drive[:, t, None, :]
                    for rho, value, drive in zip((0.96, 0.84), carried, drives)
                ]
            if full_positions:
                pool = F.one_hot(point_sites, 4).to(x).transpose(-1, -2)
                states = [pool @ value for value in states]
            content = sum(slot.read(value) for slot, value in zip(slots, states))
            macs = steps * self.active * (sites * DIM * DIM + FEATURES * DIM)
            macs += int(coupled) * steps * FEATURES * DIM + self.active * 4 * DIM * READ
        if self.meter is not None:
            self.meter["calls"] += 1
            self.meter["site_steps"] += batch * steps * sites * self.active
            self.meter["affine_macs"] += batch * (macs + self.decision_macs)
        logits = self.decision(content.flatten(1)).squeeze(-1)
        if return_state:
            return logits, (tuple(states) if self.arm != "gru" else (h.reshape(batch, sites, GRU_DIM),))
        return logits
