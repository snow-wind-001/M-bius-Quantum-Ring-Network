"""Causal sixteen-feedback transactions with current-parameter behavioral margins."""

from __future__ import annotations

import copy
import random
import time
from collections import Counter
from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from mqr.go_cone import project_halfspaces
from mqr.studies.go17_history import Batch, STEPS
from mqr.studies.go17_ring import Student


def vector(params: list[nn.Parameter]) -> torch.Tensor:
    return torch.nn.utils.parameters_to_vector(params).detach().clone()


@torch.no_grad()
def set_vector(params: list[nn.Parameter], values: torch.Tensor) -> None:
    for param, part in zip(params, values.split([p.numel() for p in params])):
        param.copy_(part.reshape_as(param))


def tensor_bytes(tensors) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float(((logits > 0) == labels.bool()).float().mean())


def optimizer(model: Student) -> torch.optim.Adam:
    if hasattr(model, "optimizer_groups"):
        return torch.optim.Adam(model.optimizer_groups(), lr=0.025)
    params = model.live_parameters()
    extra = (
        0
        if model.arm == "gru" or model.active == 1
        else (len(list(model.slots[1].parameters())) + len(list(model.edge.parameters())))
    )
    groups = [dict(params=params[:-extra]), dict(params=params[-extra:])] if extra else params
    return torch.optim.Adam(groups, lr=0.025)


class Memory:
    def __init__(self, capacity: int, steps: int = STEPS):
        self.data = Batch(
            torch.zeros(capacity, steps, dtype=torch.uint8), torch.zeros(capacity, dtype=torch.uint8)
        )
        self.count = 0

    def __len__(self) -> int:
        return min(self.count, len(self.data))

    def insert(self, batch: Batch, row: int, rng: random.Random | None = None) -> None:
        slot = self.count
        self.count += 1
        if slot >= len(self.data):
            if rng is None:
                raise ValueError("Protected memory is full")
            slot = rng.randrange(self.count)
            if slot >= len(self.data):
                return
        self.data.moves[slot].copy_(batch.moves[row])
        self.data.labels[slot].copy_(batch.labels[row])

    def bytes(self) -> int:
        return tensor_bytes((self.data.moves, self.data.labels))


class Learner:
    def __init__(self, seed: int, arm: str, *, model: Student | None = None, history_steps: int = STEPS):
        self.model = Student(seed, arm) if model is None else model
        self.opt = optimizer(self.model)
        self.replay, self.anchors = Memory(32, history_steps), Memory(16, history_steps)
        self.floors = torch.zeros(16)
        self.rng = random.Random(seed + 555)
        self.windows = self.version = self.low_windows = 0
        self.birth = None

    def resource(self) -> dict:
        tensors = [
            v for fields in self.opt.state.values() for v in fields.values() if isinstance(v, torch.Tensor)
        ]
        return dict(
            **self.model.structural_bytes(),
            adam=tensor_bytes(tensors),
            replay=self.replay.bytes(),
            anchors=self.anchors.bytes() + tensor_bytes([self.floors]),
        )

    @torch.no_grad()
    def grow(self, moves: torch.Tensor) -> dict:
        """Publish a new branch only after checking its old scores and optimizer state."""
        old = self.model
        birth_meter = Counter()
        old.meter = birth_meter
        before, old_params = old(moves), old.live_parameters()
        old.meter = None
        initial_bytes = self.resource()
        candidate = copy.deepcopy(old)
        moment_copy = optimizer(candidate)
        moment_copy.load_state_dict(copy.deepcopy(self.opt.state_dict()))
        if len(candidate.slots) == 1:
            candidate.allocate(preserve=True)
        candidate.active = 2
        extra = candidate.live_parameters()[len(old_params) :]
        moment_copy.add_param_group(dict(params=extra))
        candidate.meter = birth_meter
        error = float((candidate(moves) - before).abs().max())
        candidate.meter = None
        old_moments = self.opt.state_dict()["state"]
        next_moments = moment_copy.state_dict()["state"]
        moments_ok = all(
            torch.equal(v, next_moments[k][name])
            for k, state in old_moments.items()
            for name, v in state.items()
            if isinstance(v, torch.Tensor)
        )
        if error > 1e-6 or not moments_ok:
            raise RuntimeError("Growth failed its function or optimizer-state check")
        self.model, self.opt = candidate, moment_copy
        self.version += 1
        self.birth = dict(
            after_feedback=16 * self.windows,
            score_error=error,
            moments_ok=moments_ok,
            compared=len(moves),
            new_parameters=sum(p.numel() for p in extra),
            meter=dict(birth_meter),
            before=initial_bytes,
            after=self.resource(),
        )
        return self.birth

    def update(
        self,
        batch: Batch,
        committed: torch.Tensor | None = None,
        *,
        cost_active: int | None = None,
        protect: bool = True,
        rehearse: bool = True,
        consolidate: bool = True,
        strict_floor_comparison: bool = False,
        feedback_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = F.binary_cross_entropy_with_logits,
    ) -> dict:
        if len(batch) != 16:
            raise ValueError("Exactly sixteen new committed predictions per window")
        start = time.perf_counter()
        old, meter = self.model, Counter()
        old.meter = meter
        with torch.no_grad():
            pre = old(batch.moves) if committed is None else committed
        old.meter = None
        before_version, train_rings = self.version, old.active if cost_active is None else cost_active
        candidate = copy.deepcopy(old)
        candidate.meter = meter
        opt = optimizer(candidate)
        opt.load_state_dict(copy.deepcopy(self.opt.state_dict()))
        opt.zero_grad(set_to_none=True)
        params = candidate.live_parameters()
        before = vector(params)
        candidate.active = train_rings
        prior_sites = meter["site_steps"]
        loss = feedback_loss(candidate(batch.moves), batch.labels.float())
        new_gradient_sites = meter["site_steps"] - prior_sites
        prior_sites = meter["site_steps"]
        reads = min(4, len(self.replay)) if rehearse else 0
        if reads:
            memory = self.replay.data.select(self.rng.sample(range(len(self.replay)), reads))
            loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
                candidate(memory.moves), memory.labels.float()
            )
        replay_gradient_sites = meter["site_steps"] - prior_sites
        loss.backward()
        candidate.active = old.active
        opt.step()
        proposed = vector(params) - before
        raw_norm = float(proposed.norm())
        if not torch.isfinite(proposed).all():
            raise RuntimeError("Nonfinite proposed update")
        proposed.mul_(min(1.0, 0.8 / max(raw_norm, 1e-20)))
        set_vector(params, before)
        count = len(self.anchors) if protect else 0
        idx = slice(0, count)
        anchors = self.anchors.data.select(idx)
        signs = 2 * anchors.labels.float() - 1
        floors = self.floors[idx]
        # A float32 subtraction can round the acceptance boundary outwards by one ULP.
        finite_bound = (floors.double() if strict_floor_comparison else floors) - 1e-5
        with torch.no_grad():
            margins = signs * candidate(anchors.moves) if count else floors.clone()
        if bool((margins < finite_bound).any()):
            raise RuntimeError("Committed state violates a saved floor")
        normals = {}
        accepted = False
        finite_checks = 0
        delta = torch.zeros_like(before)
        active_constraints = 0
        for backtracks in range(9):
            scaled = proposed * 0.5**backtracks
            if normals:
                keys = list(normals)
                delta, info = project_halfspaces(
                    scaled, torch.stack(list(normals.values())), -0.5 * (margins - floors)[keys].clamp_min(0)
                )
                active_constraints = max(active_constraints, info["active"])
                if not info["converged"]:
                    continue
            else:
                delta = scaled
            set_vector(params, before + delta)
            with torch.no_grad():
                after = signs * candidate(anchors.moves) if count else floors
            finite_checks += int(count > 0)
            failing = (after < finite_bound).nonzero().flatten().tolist()
            if not failing:
                accepted = bool(delta.norm() > 0)
                break
            set_vector(params, before)
            for k in failing:
                if k not in normals:
                    margin = signs[k] * candidate(anchors.moves[k : k + 1]).sum()
                    gradients = torch.autograd.grad(margin, params, allow_unused=True)
                    normals[k] = torch.cat(
                        [
                            (torch.zeros_like(p) if g is None else g).flatten()
                            for g, p in zip(gradients, params)
                        ]
                    ).detach()
        candidate.meter = None
        step = float((vector(params) - before).norm()) if accepted else 0.0
        opt.zero_grad(set_to_none=True)
        if accepted:
            self.model, self.opt = candidate, opt
            self.version += 1
        self.model.meter = meter
        with torch.no_grad():
            post = self.model(batch.moves) * (2 * batch.labels.float() - 1)
        new_anchors = min(2, 16 - count) if protect and consolidate else 0
        for k in (post >= 0.5).nonzero().flatten().tolist()[:new_anchors]:
            self.floors[len(self.anchors)] = 0.35 * post[k]
            self.anchors.insert(batch, k)
        for k in range(len(batch)):
            self.replay.insert(batch, k, self.rng)
        self.model.meter = None
        self.windows += 1
        pre_accuracy = accuracy(pre, batch.labels)
        self.low_windows = self.low_windows + 1 if pre_accuracy < 0.8 else 0
        birth = None
        if self.model.arm in ("growth", "pool") and self.model.active == 1 and self.low_windows >= 2:
            probe = torch.cat((batch.moves, self.anchors.data.moves[: len(self.anchors)]))
            birth = self.grow(probe)
        resources = self.resource()
        shadow_bytes = old.structural_bytes()["parameters"] + old.structural_bytes()["fixed_buffers"]
        shadow_bytes += tensor_bytes(
            v for state in opt.state.values() for v in state.values() if isinstance(v, torch.Tensor)
        )
        return dict(
            pre_accuracy=pre_accuracy,
            pre_version=before_version,
            version=self.version,
            feedback=16,
            replay_reads=reads,
            train_rings=train_rings,
            active=self.model.active,
            attempted=1,
            accepted=accepted,
            step_norm=step,
            raw_norm=raw_norm,
            normals=len(normals),
            normal_bytes=tensor_bytes(normals.values()),
            active_constraints=active_constraints,
            backtracks=backtracks,
            finite_checks=finite_checks,
            anchors_checked=count,
            min_old_slack=(
                float(((after if accepted else margins).double() - floors.double()).min()) if count else None
            ),
            birth=birth,
            resources=resources,
            shadow_tensor_bytes=shadow_bytes,
            new_gradient_site_steps=new_gradient_sites,
            replay_gradient_site_steps=replay_gradient_sites,
            meter=dict(meter),
            seconds=time.perf_counter() - start,
        )
