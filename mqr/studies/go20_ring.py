"""Role-shared local recurrent clocks and real conditional dispatch to orthogonally coupled rings."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mqr.studies.go17_history import FEATURES, POINT_BAND, observations
from mqr.studies.go17_online import tensor_bytes
from mqr.studies.go17_ring import DIM, GRU_DIM, READ, RingSlot
from mqr.studies.go19_learning import ConditionalDecision, paired_loss
from mqr.studies.go19_roles import WIDTH


class ContextDecision(ConditionalDecision):
    def __init__(self):
        super().__init__()
        self.interpret[0] = nn.Linear(READ + 2, 23)

    def forward(self, content: torch.Tensor, cues: torch.Tensor) -> torch.Tensor:
        weight = self.selector(content[:, 2]).sigmoid()
        values = self.event(content[:, :2]).squeeze(-1)
        value = torch.lerp(values[:, :1], values[:, 1:], weight)
        gain, bias = self.interpret(torch.cat((content[:, 3], cues), 1)).split(1, 1)
        return (gain * value + bias).squeeze(-1)


class RoutedRingStudent(nn.Module):
    """Map [B,14] public Go moves to B logits, with at most two executing rings per history."""

    decision_macs = 24 * 9 + 2 * 32 * 9 + 23 * 12
    gru_width = GRU_DIM

    def __init__(
        self, seed: int, *, code: str = "local", edge_mode: str = "orthogonal", angle_scope: str = "none"
    ):
        super().__init__()
        if code not in ("local", "tagged", "gru") or edge_mode not in (
            "orthogonal",
            "independent",
            "permutation",
        ):
            raise ValueError("Unknown recurrent representation or coupling")
        self.seed, self.code, self.edge_mode = seed, code, edge_mode
        if angle_scope not in ("none", "ring", "context", "residual"):
            raise ValueError("Unknown scope for a feedback-fitted read rotation")
        self.angle_scope = angle_scope
        self.arm = "gru" if code == "gru" else "single"
        self.meter = None
        self.slots, self.edges = nn.ModuleList(), nn.ModuleList()
        self.register_buffer("dispatch", torch.zeros(2, dtype=torch.long))
        self.register_buffer(
            "base_angles", torch.zeros(2 if angle_scope in ("context", "residual") else 1, 2)
        )
        self.issued = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 2001)
            self.decision = ContextDecision()
            if code == "gru":
                self.gru = nn.GRUCell(FEATURES, self.gru_width)
                self.gru_read = nn.Linear(self.gru_width, READ, bias=False)
            else:
                self.slots.append(RingSlot(seed + 7))

    @property
    def active(self) -> int:
        return 1 + int(bool(self.dispatch.any()))

    @active.setter
    def active(self, value: int) -> None:
        # The inherited transaction restores its execution width; routes belong to the controller.
        if value != self.active:
            raise ValueError("Change the context dispatch explicitly")

    def allocate_slot(self) -> int:
        """Allocate one private recurrent writer, reader and edge with zero initial output."""
        if self.code == "gru":
            raise ValueError("The GRU control has fixed capacity")
        index = len(self.slots)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + 931 * index)
            slot = RingSlot(self.seed + 37 * index)
            edge = nn.Linear(FEATURES, DIM)
            slot.register_buffer("read_angles", self.base_angles[0].detach().clone())
            nn.init.zeros_(slot.read.weight)
            nn.init.zeros_(edge.weight)
            nn.init.zeros_(edge.bias)
        self.slots.append(slot.to(self.dispatch.device))
        self.edges.append(edge.to(self.dispatch.device))
        return index

    def optimizer_groups(self) -> list[dict]:
        if self.arm == "gru":
            return [dict(params=list(self.parameters()))]
        groups = [dict(params=[*self.decision.parameters(), *self.slots[0].parameters()])]
        for slot, edge in zip(self.slots[1:], self.edges):
            groups.append(dict(params=[*slot.parameters(), *edge.parameters()]))
        return groups

    def live_parameters(self) -> list[nn.Parameter]:
        return [p for group in self.optimizer_groups() for p in group["params"]]

    def structural_bytes(self) -> dict:
        groups = self.optimizer_groups()
        live = {0, *self.dispatch.tolist()}
        width = self.gru_width if self.arm == "gru" else DIM * self.active
        return dict(
            allocated_params=sum(p.numel() for p in self.parameters()),
            live_params=sum(p.numel() for i in live for p in groups[i]["params"]),
            parameters=tensor_bytes(self.parameters()),
            fixed_buffers=tensor_bytes(self.buffers()),
            state=4 * 4 * width,
            full_position_state=4 * 100 * width,
        )

    def inputs(self, moves: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if moves.ndim != 2 or moves.size(1) != WIDTH:
            raise ValueError("Expected [batch,14] public histories")
        body = moves[:, 4:].long()
        raw, physical, valid = observations(body)
        mapping = POINT_BAND.to(body.device)[moves[:, :4].long()]
        sites = mapping.argsort(1).gather(1, physical)
        if self.code == "tagged":
            tagged = raw[:, :, :4].gather(2, mapping[:, None].expand(-1, body.size(1), -1))
            x = torch.cat((tagged, raw[:, :, 4:]), -1)
        else:
            first, placed, y = raw[:, :, 8], raw[:, :, 11], raw[:, :, 9]
            later = placed - first
            sign = torch.where(body >= 50, 1.0, -1.0) * placed
            y2 = y.square()
            x = torch.stack(
                (
                    first * sign,
                    later * sign,
                    first,
                    placed,
                    y,
                    y2,
                    first * y,
                    later * y,
                    first * y2,
                    later * y2,
                    sign * y2,
                    first * sign * y2,
                ),
                -1,
            )
        early = (moves[:, 2] >= 50).long()
        late = (body[:, -1] >= 50) & (body[:, -1] < 100)
        cues = 2 * torch.stack((early, late.long()), 1).to(x) - 1
        return x, sites, valid, early, cues

    def mix(
        self, u: torch.Tensor, v: torch.Tensor, drive: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.edge_mode == "permutation":
            prob = drive.sigmoid()
            s = (drive > 0).to(u) + (prob - prob.detach())
            return (1 - s) * u + s * v, s * u + (1 - s) * v
        angles = 1.4 * drive.tanh()
        c, s = angles.cos(), angles.sin()
        if self.edge_mode == "independent":

            def within(h, cosine, sine):
                a, b = h.chunk(2, -1)
                return torch.cat((cosine * a - sine * b, sine * a + cosine * b), -1)

            c0, c1 = c.chunk(2, -1)
            s0, s1 = s.chunk(2, -1)
            return within(u, c0, s0), within(v, c1, s1)
        return c * u - s * v, s * u + c * v

    def run_path(self, x, sites, valid, extra: int, cut: bool) -> torch.Tensor:
        batch, steps = sites.shape
        rows = torch.arange(batch, device=x.device)
        if self.code == "gru":
            state = x.new_zeros(batch, 4, self.gru_width)
            for t in range(steps):
                index = sites[:, t]
                old = state[rows, index]
                new = torch.where(valid[:, t, None], self.gru(x[:, t], old), old)
                state = state.index_put((rows, index), new)
            content = self.gru_read(state)
            macs = steps * 3 * self.gru_width * (FEATURES + self.gru_width) + 4 * self.gru_width * READ
        else:
            slots = [self.slots[0]] + ([self.slots[extra]] if extra else [])
            eye = torch.eye(DIM, device=x.device, dtype=x.dtype)
            rotations = [slot.rotation.apply_orthogonal(eye) for slot in slots]
            writes = [slot.write(x).tanh() for slot in slots]
            states = [x.new_zeros(batch, 4, DIM) for slot in slots]
            edge = self.edges[extra - 1](x) if extra and not cut else None
            for t in range(steps):
                index = sites[:, t]
                old = [h[rows, index] for h in states]
                carried = [h @ mat for h, mat in zip(old, rotations)]
                if edge is not None:
                    carried = self.mix(*carried, edge[:, t])
                states = [
                    h.index_put((rows, index), torch.where(valid[:, t, None], rho * u + w[:, t], last))
                    for h, u, w, last, rho in zip(states, carried, writes, old, (0.96, 0.84))
                ]
            content = sum(slot.read(h) for slot, h in zip(slots, states))
            macs = len(slots) * (steps * (DIM * DIM + DIM * FEATURES) + 4 * DIM * READ)
            macs += int(edge is not None) * steps * DIM * FEATURES
        if self.meter is not None:
            self.meter["histories"] += batch
            self.meter["extra_histories"] += batch * bool(extra)
            self.meter["site_steps"] += batch * steps * (1 + bool(extra))
            self.meter["affine_macs"] += batch * macs
        return content

    def encode(self, moves: torch.Tensor, *, cut: bool = False, base_only: bool = False) -> tuple:
        x, sites, valid, early, cues = self.inputs(moves)
        routes = self.dispatch[early] if not base_only else torch.zeros_like(early)
        unique = routes.unique().tolist()
        if len(unique) == 1:
            return self.run_path(x, sites, valid, unique[0], cut), cues, routes
        result = x.new_empty(len(x), 4, READ)
        for extra in unique:
            ids = (routes == extra).nonzero().flatten()
            content = self.run_path(x[ids], sites[ids], valid[ids], extra, cut)
            result = result.index_copy(0, ids, content)
        return result, cues, routes

    def angle_table(self) -> torch.Tensor:
        if self.angle_scope == "context":
            return self.base_angles
        return torch.cat([self.base_angles, *(s.read_angles[None] for s in self.slots[1:])])

    def angle_group(self, cues: torch.Tensor, routes: torch.Tensor) -> torch.Tensor:
        early = (cues[:, 0] > 0).long()
        if self.angle_scope == "context":
            return early
        if self.angle_scope == "residual":
            return torch.where(routes > 0, routes + 1, early)
        return routes

    def rotate_content(self, content, cues, routes, *, angles: torch.Tensor | None = None) -> torch.Tensor:
        if self.angle_scope != "none":
            table = self.angle_table() if angles is None else angles
            group, late = self.angle_group(cues, routes), (cues[:, 1] > 0).long()
            phi = table[group, late]
            if self.angle_scope == "residual":
                phi = phi + torch.where(routes > 0, table[(cues[:, 0] > 0).long(), late], 0.0)
            phi = phi[:, None, None]
            a, b = content[:, :2].chunk(2, -1)
            c, s = phi.cos(), phi.sin()
            events = torch.cat((a * c - b * s, a * s + b * c), -1)
            content = torch.cat((events, content[:, 2:]), 1)
        return content

    def score_encoded(self, content, cues, routes, *, angles: torch.Tensor | None = None) -> torch.Tensor:
        content = self.rotate_content(content, cues, routes, angles=angles)
        if self.meter is not None:
            self.meter["affine_macs"] += len(content) * self.decision_macs
            self.meter["head_histories"] += len(content)
        return self.decision(content, cues)

    def set_angle(self, group: int, late: int, value: float) -> None:
        if group < len(self.base_angles):
            self.base_angles[group, late] = value
        else:
            self.slots[group - len(self.base_angles) + 1].read_angles[late] = value

    def forward(self, moves: torch.Tensor, *, cut: bool = False, base_only: bool = False) -> torch.Tensor:
        return self.score_encoded(*self.encode(moves, cut=cut, base_only=base_only))


def intervention_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Use action labels and paid family membership only, with no latent rule annotations."""
    grid = logits.reshape(2, 2, 4)
    return paired_loss(logits, labels) + 0.2 * (
        F.smooth_l1_loss(grid[0], grid[1]) + F.smooth_l1_loss(grid[:, 0], -grid[:, 1])
    )


class SelectiveGRU(RoutedRingStudent):
    """Two local six-unit GRUs with learned top-1 updates and gated reads of the resting module."""

    width = GRU_DIM // 2

    def __init__(self, seed: int):
        super().__init__(seed, code="gru")
        del self.gru, self.gru_read
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 401)
            self.cells = nn.ModuleList(nn.GRUCell(FEATURES, self.width) for _ in range(2))
            self.router = nn.Linear(FEATURES + 1 + 2 * self.width, 2)
            self.message_gate = nn.Linear(2 * self.width, 1)
            self.message = nn.Linear(self.width, self.width, bias=False)
            self.read = nn.Linear(2 * self.width, READ, bias=False)

    def encode(self, moves: torch.Tensor, *, cut: bool = False, base_only: bool = False) -> tuple:
        x, sites, valid, early, cues = self.inputs(moves)
        batch, steps = sites.shape
        ids = torch.arange(batch, device=x.device)
        state = [x.new_zeros(batch, 4, self.width) for _ in self.cells]
        counts = [0, 0]
        for t in range(steps):
            site = sites[:, t]
            old = [h[ids, site] for h in state]
            inp = torch.cat((x[:, t], cues[:, :1], *old), 1)
            probabilities = self.router(inp).softmax(1)
            chosen = torch.zeros_like(early) if base_only else probabilities.argmax(1)
            for i, cell in enumerate(self.cells):
                selected = ((chosen == i) & valid[:, t]).nonzero().flatten()
                if not len(selected):
                    continue
                own, other = old[i][selected], old[1 - i][selected]
                carry = own
                if not cut:
                    gate = self.message_gate(torch.cat((own, other), 1)).sigmoid()
                    carry = own + gate * self.message(other)
                update = cell(x[selected, t], carry)
                soft = probabilities[selected, i : i + 1]
                straight_through = 1 + (soft - soft.detach())
                new = own + straight_through * (update - own)
                state[i] = state[i].index_put((selected, site[selected]), new)
                counts[i] += len(selected)
        if self.meter is not None:
            self.meter["histories"] += batch
            self.meter["site_steps"] += sum(counts)
            self.meter["expert0_tokens"] += counts[0]
            self.meter["expert1_tokens"] += counts[1]
            gate_cost = 2 * (FEATURES + 1 + 2 * self.width)
            cell_cost = 3 * self.width * (FEATURES + self.width)
            msg_cost = 0 if cut else 2 * self.width + self.width**2
            self.meter["affine_macs"] += batch * (steps * gate_cost + 4 * 2 * self.width * READ) + sum(
                counts
            ) * (cell_cost + msg_cost)
        return self.read(torch.cat(state, -1)), cues, torch.zeros_like(early)
