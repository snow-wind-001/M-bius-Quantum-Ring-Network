"""Orthogonal role-addressed ring, paired teaching objective and prospective capacity criteria."""

from __future__ import annotations

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from mqr.studies.go17_history import POINT_BAND, observations
from mqr.studies.go17_ring import Student
from mqr.studies.go18_growth import admission_rule, predict, scores
from mqr.studies.go19_roles import WIDTH, legend, reveal


class ConditionalDecision(nn.Module):
    """Learn a soft event selector and an interpretation conditioned on the separate cue."""

    def __init__(self):
        super().__init__()
        self.selector = nn.Sequential(nn.Linear(8, 24), nn.Tanh(), nn.Linear(24, 1))
        self.event = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 1))
        self.interpret = nn.Sequential(nn.Linear(8, 23), nn.Tanh(), nn.Linear(23, 2))

    def forward(self, content: torch.Tensor) -> torch.Tensor:
        roles = content.reshape(-1, 4, 8)
        weight = torch.sigmoid(self.selector(roles[:, 2]))
        values = self.event(roles[:, :2]).squeeze(-1)
        chosen = torch.lerp(values[:, :1], values[:, 1:], weight)
        gain, bias = self.interpret(roles[:, 3]).split(1, dim=-1)
        return gain * chosen + bias


class RoleStudent(Student):
    """Bind four legend addresses to physical regions; inference never receives sibling histories or targets."""

    def __init__(self, seed: int, arm: str, *, aligned: bool, conditional: bool = False):
        super().__init__(seed, arm)
        self.aligned = aligned
        if conditional:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 1901)
                self.decision = ConditionalDecision()
            self.decision_macs = 24 * 9 + 2 * 32 * 9 + 23 * 10

    def history_inputs(self, moves: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if moves.ndim != 2 or moves.shape[1] != WIDTH:
            raise ValueError("Expected [batch,14] public Go moves")
        body = moves[:, 4:]
        mapping = POINT_BAND[moves[:, :4].long()]
        features, physical, valid = observations(body)
        # Both treatments see the same first-visit marks tagged by the four public legend entries.
        roles_first = features[:, :, :4].gather(2, mapping[:, None, :].expand(-1, body.shape[1], -1))
        features = torch.cat((roles_first, features[:, :, 4:]), dim=-1)
        if not self.aligned:
            return features, physical, valid, body, POINT_BAND[:100]
        inverse = mapping.argsort(dim=1)
        return features, inverse.gather(1, physical), valid, body, inverse[:, POINT_BAND[:100]]


def paired_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """BCE plus teacher-indicated equality across u and signed separation across a, over complete quartets."""
    grid, target = logits.reshape(-1, 2, 2), labels.reshape(-1, 2, 2)
    unchanged = F.smooth_l1_loss(grid[:, :, 0], grid[:, :, 1])
    difference = (2 * target[:, 1, :] - 1) * (grid[:, 1, :] - grid[:, 0, :])
    return F.binary_cross_entropy_with_logits(logits, labels) + 0.25 * (
        unchanged + F.softplus(1 - difference).mean()
    )


def measures(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    acts = logits.reshape(-1, 2, 2) > 0
    right = acts == labels.reshape(-1, 2, 2).bool()
    n = acts.size(0)
    same = int(right.all(dim=2).sum())
    flip = int(right.all(dim=1).sum())
    return dict(
        **scores(logits.flatten(), labels.flatten()),
        quartets=n,
        invariant_hits=same,
        flip_hits=flip,
        invariant=same / (2 * n),
        flip=flip / (2 * n),
        irrelevant_changes=float((acts[:, :, 0] != acts[:, :, 1]).double().mean()),
        reversed=float((~right).all(dim=1).double().mean()),
        all_four=float(right.flatten(1).all(1).double().mean()),
    )


def panel(models: dict, quartets: torch.Tensor, meter: Counter | None = None) -> dict:
    """Commit all model scores before revealing a panel's labels. Rates are also computed per bijection."""
    moves = quartets.reshape(-1, WIDTH)
    outputs = {k: predict(model, moves, meter).reshape(-1, 4) for k, model in models.items()}
    labels = reveal(moves).labels.reshape(-1, 4)
    cases = [legend(row) for row in quartets[:, 0].tolist()]
    by_role = {
        "".join(map(str, role)): [i for i, r in enumerate(cases) if r == role] for role in sorted(set(cases))
    }
    return {
        k: dict(
            **measures(logits, labels),
            maps={key: measures(logits[idx], labels[idx]) for key, idx in by_role.items()},
        )
        for k, logits in outputs.items()
    }


def qualification(new: dict, old: dict, floors: dict) -> dict:
    current, past = new["single"], old["single"]["accuracy"]
    old_floor = max(0.8, old["prior"]["accuracy"] - 0.05)
    checks = dict(
        interventions=min(current["invariant"], current["flip"]) >= 0.8,
        each_mapping=all(min(v["invariant"], v["flip"]) >= 0.75 for v in current["maps"].values()),
        retained=past + 1e-12 >= old_floor,
        anchors=floors["count"] == 16 and floors["violations"] == 0,
    )
    return dict(passed=all(checks.values()), checks=checks, old_floor=old_floor)


def growth_decision(panels: dict, floors: dict) -> dict:
    """Require realized feasible gains on both types of intervention before making an added ring live."""
    base = admission_rule(panels, panels["old"]["prior"]["accuracy"], floors)
    checks = dict(base["checks"])
    for kind in ("invariant", "flip"):
        differences = [
            panels[k]["grow"][kind + "_hits"] - panels[k]["stay"][kind + "_hits"]
            for k in ("first", "confirm")
        ]
        checks[kind + "_both"] = all(d >= 0 for d in differences) and sum(differences) > 0
        checks[kind + "_accuracy"] = all(panels[k]["grow"][kind] >= 0.8 for k in ("first", "confirm"))
    return dict(
        **{k: v for k, v in base.items() if k not in ("publish", "checks")},
        checks=checks,
        publish=all(checks.values()),
    )
