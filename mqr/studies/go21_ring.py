"""Go21. Fit a context-specific query from paid event evidence and a two-state clock."""

from __future__ import annotations

import copy
import math
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from mqr.studies.go17_history import Batch
from mqr.studies.go17_online import optimizer
from mqr.studies.go18_growth import FixedFloorsLearner, check_floors, predict
from mqr.studies.go20_ring import ContextDecision, RoutedRingStudent
from mqr.studies.go20_rotation import RotationLearner
from mqr.studies.go21_control import context_keys

ARMS = ("angle", "query", "ring", "dynamic", "diagonal", "gru", "register")


class DiagonalCarry(nn.Module):
    """One trainable contraction per local channel, matching the 16 Givens angles."""

    def __init__(self, rotation: nn.Module):
        super().__init__()
        self.logits = nn.Parameter(3.0 + rotation.base_angles.flatten().float())

    def apply_orthogonal(self, state: torch.Tensor) -> torch.Tensor:
        # The shared local recurrence calls this interface for its transition matrix.
        return state * self.logits.sigmoid()


class QueryDecision(nn.Module):
    """A learned local query and two cross-address coordinates select between events."""

    def __init__(self, head: ContextDecision):
        super().__init__()
        self.head = head
        self.register_buffer("directions", torch.tensor([[1.0, 0.0, 0.0]]).repeat(4, 1))

    def evidence(self, content: torch.Tensor, cues: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local = self.head.selector(content[:, 2])
        features = torch.cat((local, cues[:, 2:]), 1)
        values = self.head.event(content[:, :2]).squeeze(-1)
        gain, bias = self.head.interpret(torch.cat((content[:, 3], cues[:, :2]), 1)).split(1, 1)
        return features, gain * values + bias

    def forward(self, content: torch.Tensor, cues: torch.Tensor) -> torch.Tensor:
        features, endpoints = self.evidence(content, cues)
        keys = 2 * (cues[:, 0] > 0).long() + (cues[:, 1] > 0).long()
        logits = (features * self.directions[keys]).sum(1)
        return torch.lerp(endpoints[:, 0], endpoints[:, 1], logits.sigmoid())


class QueryStudent(RoutedRingStudent):
    """Process [B,14] complete public windows. Routing uses no moves beyond the decision."""

    gru_width = 5
    decision_macs = RoutedRingStudent.decision_macs + 3

    def __init__(self, seed: int, arm: str = "dynamic"):
        if arm not in ARMS:
            raise ValueError(f"Unknown Go21 arm {arm}")
        super().__init__(seed, code="gru" if arm == "gru" else "local", angle_scope="residual")
        self.variant = arm
        self.dispatch = torch.zeros(4, dtype=torch.long)
        self.decision = QueryDecision(self.decision)
        if arm == "diagonal":
            self.slots[0].rotation = DiagonalCarry(self.slots[0].rotation)
        self.clock = "orthogonal"
        if arm in ("angle", "query"):
            self.clock = "off"
        elif arm in ("diagonal", "register"):
            self.clock = arm
        # At most four first visits. The table unrolls g' = Q g + e * event
        # exactly, with k later clock ticks contributing Q^k e to the final state.
        angle = math.pi / 5
        kernel = [[math.cos(k * angle), math.sin(k * angle)] for k in range(4)]
        if self.clock == "diagonal":
            kernel = [[0.8**k, 0.5**k] for k in range(4)]
        self.register_buffer("clock_kernel", torch.tensor(kernel))

    def chronology(self, x: torch.Tensor, sites: torch.Tensor) -> torch.Tensor:
        """Two real coordinates from the ordered first visits, independent of action labels."""
        if self.clock == "off":
            return x.new_zeros(len(x), 2)
        first = x[:, :, 2].long()
        signed = ((sites == 1).long() - (sites == 0).long()) * first
        if self.clock == "register":
            keep = signed.abs().cumsum(1) == 1
            initial = (signed * keep).sum(1).to(x)
            return torch.stack((initial, torch.zeros_like(initial)), 1)
        later = first.sum(1, keepdim=True) - first.cumsum(1)
        # A non-visit may precede all four visits, but its drive is zero.
        weights = self.clock_kernel[later.clamp_max(3)]
        if self.meter is not None:
            self.meter["affine_macs"] += 2 * sites.numel()
        return (signed.unsqueeze(2) * weights).sum(1)

    def inputs(self, moves: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x, sites, valid, _, cues = super().inputs(moves)
        clock = self.chronology(x, sites)
        return x, sites, valid, context_keys(moves), torch.cat((cues, clock), 1)

    def structural_bytes(self) -> dict:
        resources = super().structural_bytes()
        if self.clock != "off":
            resources["state"] += 8
        return resources


class QueryLearner(RotationLearner):
    """Try one ridge-fitted selector before the ordinary protected Adam and angle step."""

    adapting = True

    @torch.no_grad()
    def fit_query(self, batch: Batch, pre: torch.Tensor, meter: Counter) -> tuple[int, torch.Tensor] | None:
        keys = context_keys(batch.moves)
        target = batch.labels.float()
        losses = F.binary_cross_entropy_with_logits(pre, target, reduction="none")
        key = max(keys.unique().tolist(), key=lambda k: float(losses[keys == k].sum()))
        mask = keys == key
        hits = (pre > 0) == target.bool()
        if int(mask.sum()) < 4 or float(hits[mask].float().mean()) >= 0.8:
            return None
        model = self.model
        model.meter = meter
        try:
            content, cues, routes = model.encode(batch.moves[mask])
            content = model.rotate_content(content, cues, routes)
            features, endpoints = model.decision.evidence(content, cues)
            meter["affine_macs"] += len(features) * RoutedRingStudent.decision_macs
        finally:
            model.meter = None
        # A label can identify which event to read only if the events vote differently.
        identifiable = (endpoints[:, 0] > 0) != (endpoints[:, 1] > 0)
        if int(identifiable.sum()) < 4:
            return None
        design = features[identifiable].double()
        choose_second = (endpoints[identifiable, 1] > 0) == target[mask][identifiable].bool()
        desired = 6.0 * (2 * choose_second.double() - 1)
        gram = design.T @ design
        gram.diagonal().add_(0.1)
        direction = torch.linalg.solve(gram, design.T @ desired).to(features)
        meter["query_solves"] += 1
        meter["affine_macs"] += len(design) * 12
        return key, direction

    def update(self, batch: Batch, committed: torch.Tensor | None = None, **kwargs) -> dict:
        if not self.adapting:
            return FixedFloorsLearner.update(self, batch, committed, **kwargs)
        if len(batch) != 16:
            raise ValueError("Expected sixteen committed histories")
        meter = Counter()
        pre = predict(self.model, batch.moves, meter) if committed is None else committed.detach()
        trial = None if self.model.variant == "angle" else self.fit_query(batch, pre, meter)
        working = self
        displacement = 0.0
        if trial is not None:
            key, direction = trial
            candidate = copy.copy(self)
            candidate.model = copy.deepcopy(self.model)
            difference = direction - candidate.model.decision.directions[key]
            candidate.model.decision.directions[key].copy_(direction)
            logits = predict(candidate.model, batch.moves, meter)
            labels = batch.labels.float()
            gain = F.binary_cross_entropy_with_logits(pre, labels) - F.binary_cross_entropy_with_logits(logits, labels)
            new_hits = ((logits > 0) == labels.bool()).sum()
            previous_hits = ((pre > 0) == labels.bool()).sum()
            if float(gain) >= 0.01 and new_hits > previous_hits:
                if not kwargs.get("protect", True) or not check_floors(candidate, meter)["violations"]:
                    # Stage the query until the gradient transaction has returned successfully.
                    candidate.opt = optimizer(candidate.model)
                    candidate.opt.load_state_dict(copy.deepcopy(self.opt.state_dict()))
                    candidate.rng = copy.deepcopy(self.rng)
                    candidate.replay = copy.deepcopy(self.replay)
                    displacement = float(difference.norm())
                    working = candidate
            del candidate
        result = RotationLearner.update(working, batch, pre, **kwargs)
        changed = working is not self
        if changed:
            old = self.resource()
            result["shadow_tensor_bytes"] += sum(old[k] for k in ("parameters", "fixed_buffers", "adam", "replay"))
            self.model, self.opt = working.model, working.opt
            self.rng, self.replay = working.rng, working.replay
            self.version, self.windows, self.low_windows = working.version, working.windows, working.low_windows
        if changed and not result["accepted"]:
            self.version += 1
            result.update(accepted=True, version=self.version)
        result.update(
            change="query" if changed else "none",
            trials=int(trial is not None),
            query_step=displacement,
            meter=dict(Counter(result["meter"]) + meter),
        )
        return result
