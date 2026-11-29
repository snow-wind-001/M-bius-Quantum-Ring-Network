"""Compare realized, protected online updates before publishing a second orthogonal ring."""

from __future__ import annotations

import copy
import hashlib
from collections import Counter

import torch
from torch.nn import functional as F

from mqr.studies.go17_history import Batch
from mqr.studies.go17_online import Learner
from mqr.studies.go17_ring import Student
from mqr.studies.go18_teaching import public_facts, reveal


class FixedFloorsLearner(Learner):
    """Keep the exact old examples and numerical floors across all adaptation branches."""

    def update(self, batch: Batch, committed: torch.Tensor | None = None, **kwargs) -> dict:
        return super().update(batch, committed, consolidate=False, strict_floor_comparison=True, **kwargs)


@torch.no_grad()
def predict(model: Student, moves: torch.Tensor, meter: Counter | None = None) -> torch.Tensor:
    previous = model.meter
    model.meter = meter
    try:
        result = model(moves).detach()
    finally:
        model.meter = previous
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Nonfinite student decision")
    return result


def scores(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    return dict(
        loss=float(F.binary_cross_entropy_with_logits(logits.double(), labels.double())),
        accuracy=float(((logits > 0) == labels.bool()).double().mean()),
        hits=int(((logits > 0) == labels.bool()).sum()),
        n=len(labels),
    )


def bank_id(learner: Learner) -> str:
    n = len(learner.anchors)
    digest = hashlib.sha256()
    for value in (learner.anchors.data.moves[:n], learner.anchors.data.labels[:n], learner.floors[:n]):
        digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_floors(learner: Learner, meter: Counter | None = None) -> dict:
    n = len(learner.anchors)
    if not n:
        return dict(count=0, violations=0, min_slack=None)
    old = learner.anchors.data.select(slice(0, n))
    margins = (2 * old.labels.float() - 1) * predict(learner.model, old.moves, meter)
    slack = margins.double() - learner.floors[:n].double()
    return dict(count=n, violations=int((slack < -1e-5).sum()), min_slack=float(slack.min()))


def learn_prior(seed: int, kind: str, batches: torch.Tensor) -> tuple[FixedFloorsLearner, dict]:
    """Train on paid diagonal histories and select four already learned items per q/answer stratum."""
    learner = FixedFloorsLearner(seed, kind)
    rows = []
    for moves in batches:
        logits = predict(learner.model, moves)
        rows.append(learner.update(reveal(moves), logits, protect=False))
    old = reveal(batches.flatten(0, 1))
    selectors = torch.tensor([public_facts(m)[2] for m in old.moves.tolist()])
    protected = fix_prior_floors(learner, old, selectors)
    return learner, dict(
        feedback=len(old), windows=len(rows), accepted=sum(w["accepted"] for w in rows), **protected
    )


def fix_prior_floors(learner: Learner, old: Batch, selectors: torch.Tensor) -> dict:
    """Freeze four positive old margins nearest the median of each selector/label stratum."""
    logits = predict(learner.model, old.moves)
    margins = (2 * old.labels.float() - 1) * logits
    sizes, indices = [], []
    for q in (0, 1):
        for target in (0, 1):
            ids = ((selectors == q) & (old.labels == target) & (margins > 0)).nonzero().flatten()
            order = ids[torch.argsort(margins[ids], stable=True)].tolist()
            # Keep distinct boards in a stratum; choose correctly solved examples near its median.
            mid = (len(order) - 1) / 2
            chosen = [order[j] for j in sorted(range(len(order)), key=lambda k: abs(k - mid))[:4]]
            sizes.append(len(chosen))
            for idx in chosen:
                learner.floors[len(learner.anchors)] = 0.35 * margins[idx]
                learner.anchors.insert(old, idx)
                indices.append(idx)
    return dict(
        training_accuracy=scores(logits, old.labels)["accuracy"],
        strata=sizes,
        indices=indices,
        bank=bank_id(learner),
        resource=learner.resource(),
    )


def snapshot(model: Student) -> dict:
    return dict(seed=model.seed, kind=model.arm, active=model.active, state=copy.deepcopy(model.state_dict()))


def restore_model(record: dict) -> Student:
    model = Student(record["seed"], record["kind"])
    if record["active"] == 2 and model.active == 1:
        model.allocate(preserve=True)
        model.active = 2
    model.load_state_dict(record["state"])
    return model.eval()


def admission_rule(metrics: dict, old_reference: float, floors: dict) -> dict:
    """Decide from two fresh new panels, one old panel, and the two realized hard-floor checks."""
    gains = [metrics[name]["stay"]["loss"] - metrics[name]["grow"]["loss"] for name in ("first", "confirm")]
    own_gain = (
        sum(metrics[name]["start"]["loss"] - metrics[name]["grow"]["loss"] for name in ("first", "confirm"))
        / 2
    )
    extra_correct = sum(
        metrics[name]["grow"]["hits"] - metrics[name]["stay"]["hits"] for name in ("first", "confirm")
    )
    old_floor = max(0.8, old_reference - 0.05)
    checks = dict(
        both_new_panels=all(d > 0 for d in gains),
        minimum_gain=sum(gains) / 2 >= 0.01,
        improves_over_start=own_gain > 0,
        more_correct=extra_correct >= 1,
        identical_hard_floors=all(
            floors[k]["count"] == 16 and floors[k]["violations"] == 0 for k in ("stay", "grow")
        ),
        old_holdout=all(metrics["old"][name]["accuracy"] + 1e-12 >= old_floor for name in ("stay", "grow")),
    )
    return dict(
        publish=all(checks.values()),
        checks=checks,
        difference=gains,
        mean_difference=sum(gains) / 2,
        absolute_gain=own_gain,
        extra_correct=extra_correct,
        old_floor=old_floor,
    )


def monitor(
    models: dict[str, Student],
    panels: dict[str, torch.Tensor],
    meter: Counter,
    *,
    old_prior: Student | None = None,
) -> tuple[dict, dict]:
    """Score each model before revealing any panel labels. Panels are never inputs to the optimizer here."""
    logits, metrics = {}, {}
    for part, moves in panels.items():
        predictions = {name: predict(model, moves, meter) for name, model in models.items()}
        if part == "old" and old_prior is not None:
            predictions["prior"] = predict(old_prior, moves, meter)
        labels = reveal(moves).labels
        logits[part] = {k: v.tolist() for k, v in predictions.items()}
        metrics[part] = {k: scores(v, labels) for k, v in predictions.items()}
    return logits, metrics


class GrowthTrial:
    """A private alternative trained beside the incumbent until a fresh panel admits it."""

    def __init__(self, incumbent: FixedFloorsLearner):
        if incumbent.model.active != 1 or incumbent.model.arm == "gru":
            raise ValueError("A growth trial needs one live ring")
        self.start = copy.deepcopy(incumbent.model)
        self.incumbent = incumbent
        self.alternative = copy.deepcopy(incumbent)
        self.bank = bank_id(incumbent)
        known = incumbent.replay.data.moves[: len(incumbent.replay)]
        old = incumbent.anchors.data.moves[: len(incumbent.anchors)]
        if not len(known) and not len(old):
            raise ValueError("Growth comparison requires previously observed histories")
        self.birth = self.alternative.grow(torch.cat((known, old)))
        self.versions = (incumbent.version, self.alternative.version)

    def check_matched(self) -> None:
        """Verify that both branches continued the same frozen bank and replay stream."""
        stay, grow = self.incumbent, self.alternative
        if self.bank != bank_id(stay) or self.bank != bank_id(grow):
            raise RuntimeError("Mismatched protected behaviors or floors")
        if (
            stay.windows != grow.windows
            or stay.rng.getstate() != grow.rng.getstate()
            or stay.replay.count != grow.replay.count
            or not torch.equal(stay.replay.data.moves, grow.replay.data.moves)
            or not torch.equal(stay.replay.data.labels, grow.replay.data.labels)
        ):
            raise RuntimeError("Alternatives received different update or replay budgets")

    def finish(self, prior: Student, panels: dict, meter: Counter) -> tuple[FixedFloorsLearner, dict]:
        self.check_matched()
        stay, grow = self.incumbent, self.alternative
        models = dict(start=self.start, stay=stay.model, grow=grow.model)
        logits, metrics = monitor(models, panels, meter, old_prior=prior)
        reference = metrics["old"]["prior"]["accuracy"]
        floors = {k: check_floors(v, meter) for k, v in (("stay", stay), ("grow", grow))}
        decision = admission_rule(metrics, reference, floors)
        record = dict(
            birth=self.birth,
            bank=self.bank,
            floors=floors,
            metrics=metrics,
            logits=logits,
            old_reference=reference,
            decision=decision,
            starting_versions=self.versions,
            ending_versions=[stay.version, grow.version],
        )
        if decision["publish"]:
            grow.version = max(stay.version + 1, grow.version)
            return grow, record
        return stay, record
