"""Paid, causal comparison of reuse, wake and actual growth at identical finite old floors."""

from __future__ import annotations

import copy
import time
from collections import Counter
from collections.abc import Callable, Iterable

import torch
from torch.nn import functional as F

from mqr.studies.go17_history import Batch
from mqr.studies.go18_growth import bank_id, check_floors, predict
from mqr.studies.go19_learning import measures
from mqr.studies.go20_ring import intervention_loss
from mqr.studies.go20_stream import WIDTH, reveal

CAPACITY = 2  # extra rings in addition to the base, with one extra executing per public context


def issue(learner, key: int, *, both: bool = False) -> int:
    """Mount a zero-output ring, or clone the shared route exactly if two contexts split."""
    model = learner.model
    new, previous = model.issued + 1, int(model.dispatch[key])
    if new > CAPACITY:
        raise ValueError("Experiment capacity exhausted")
    if len(model.slots) <= new:
        model.allocate_slot()
        learner.opt.add_param_group(model.optimizer_groups()[new])
    if previous:
        model.slots[new].load_state_dict(model.slots[previous].state_dict())
        model.edges[new - 1].load_state_dict(model.edges[previous - 1].state_dict())
        groups = model.optimizer_groups()
        for old, dest in zip(groups[previous]["params"], groups[new]["params"]):
            if old in learner.opt.state:
                learner.opt.state[dest] = copy.deepcopy(learner.opt.state[old])
    elif model.angle_scope == "residual":
        model.slots[new].read_angles.zero_()
    else:
        model.slots[new].read_angles.copy_(model.base_angles[0])
    model.issued = new
    if both:
        model.dispatch.fill_(new)
    else:
        model.dispatch[key] = new
    return new


def reserve(learner) -> None:
    """Reserve the maximum allowable weights without activating or initializing Adam moments."""
    while len(learner.model.slots) <= CAPACITY:
        i = learner.model.allocate_slot()
        learner.opt.add_param_group(learner.model.optimizer_groups()[i])


def proposals(model, key: int) -> list[tuple[str, int]]:
    """Identify idle and shared experts across all current routing contexts."""
    current = int(model.dispatch[key])
    others = {int(route) for i, route in enumerate(model.dispatch) if i != key}
    result = [("sleep", 0)] if current else []
    for idx in range(1, model.issued + 1):
        if idx != current:
            result.append(("share" if idx in others else "wake", idx))
    if model.issued < CAPACITY and (current == 0 or current in others):
        result.append(("grow", model.issued + 1))
    return result


def resident(learner) -> int:
    r = learner.resource()
    return sum(r[k] for k in ("parameters", "fixed_buffers", "state", "adam", "replay", "anchors"))


def qualified(metrics: list[dict], floors: dict) -> bool:
    return (
        floors["count"] == 16
        and floors["violations"] == 0
        and all(min(m["invariant"], m["flip"]) >= 0.8 for m in metrics)
    )


def probe(model, rows: torch.Tensor, meter: Counter | None = None) -> dict:
    moves = rows.reshape(-1, WIDTH)
    logits = predict(model, moves, meter)
    return measures(logits, reveal(moves).labels)


def admissible(action: str, base: dict, alt: dict, old_ref: dict, floors: list[dict]) -> dict:
    new = ("first", "confirm")
    gains = [base[k]["loss"] - alt[k]["loss"] for k in new]
    checks = {
        "hard_floors": all(v["count"] == 16 and not v["violations"] for v in floors),
        "old_holdout": all(
            scores[k]["accuracy"] + 1e-12 >= max(0.80, old_ref[k]["accuracy"] - 0.05)
            for k in ("old_a", "old_b")
            for scores in (base, alt)
        ),
    }
    for metric in ("hits", "invariant_hits", "flip_hits"):
        diff = [alt[k][metric] - base[k][metric] for k in new]
        checks[metric] = min(diff) >= 0 and (action == "sleep" or sum(diff) > 0)
    checks["new_loss"] = (
        min(gains) >= -0.01 if action == "sleep" else min(gains) > 0 and sum(gains) / 2 >= 0.01
    )
    return dict(passed=all(checks.values()), checks=checks, loss_gains=gains)


def transaction(learner, batch, logits: torch.Tensor) -> dict:
    u = learner.update(batch, logits, feedback_loss=intervention_loss)
    record = dict(
        **{
            k: u[k]
            for k in (
                "accepted",
                "step_norm",
                "normal_bytes",
                "active_constraints",
                "min_old_slack",
                "meter",
                "replay_reads",
                "shadow_tensor_bytes",
                "pre_accuracy",
                "raw_norm",
            )
        },
        rotation_radians=u.get("rotation_radians", 0.0),
        rotation_checks=u.get("rotation_checks", 0),
    )
    for field in ("change", "trials", "query_step"):
        if field in u:
            record[field] = u[field]
    return record


def paid_batch(moves: torch.Tensor, committed: torch.Tensor, feedback: Callable | None) -> Batch:
    if feedback is None:
        return reveal(moves)
    labels = torch.as_tensor(feedback(moves.clone(), committed.clone()), device=moves.device)
    if labels.shape != committed.shape or not bool(((labels == 0) | (labels == 1)).all()):
        raise ValueError("External feedback must provide one binary action label per committed prediction")
    return Batch(moves, labels.detach().to(torch.uint8))


def online_phase(
    learner,
    prior,
    rows: Iterable[torch.Tensor],
    panels: dict | Callable[[], dict],
    *,
    adaptive: bool,
    eligible: bool,
    cost_aware: bool = False,
    confirm_reuse: bool = False,
    audit_models: dict | None = None,
    feedback: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    route_keys: Callable[[torch.Tensor], torch.Tensor] | None = None,
    track_branch_costs: bool = False,
):
    """Consume four 16-history windows in order. A teacher receives moves and committed incumbent logits."""
    meter, updates, skipped = Counter(), [], []
    started = time.perf_counter()
    models = {"reuse": learner}
    meters = {"reuse": meter}
    branches, trace, stages = {}, [], []
    peak = resident(learner)
    key = -1
    trial_window, deferred = 1, False
    bank = bank_id(learner)
    for w, family in enumerate(rows):
        if w >= 4 or family.numel() != 16 * WIDTH:
            raise ValueError("A phase consists of four ordered, 16-history intervention windows")
        moves = family.reshape(-1, WIDTH)
        pre = {op: predict(v.model, moves, meters[op]) for op, v in models.items()}
        batch = paid_batch(moves, pre["reuse"], feedback)
        trace.append(
            dict(
                choices=(pre["reuse"] > 0).int().tolist(),
                labels=batch.labels.tolist(),
                version=learner.version,
                dispatch=learner.model.dispatch.tolist(),
            )
        )
        occupancy = sum(resident(v) for v in models.values())
        for op, cand in models.items():
            u = transaction(cand, batch, pre[op])
            (updates if op == "reuse" else branches[op]["updates"]).append(u)
            peak = max(peak, occupancy + u["shadow_tensor_bytes"] + u["normal_bytes"])
        if w == 0 or (w == 1 and deferred):
            observed = (moves[:, 2] >= 50).long() if route_keys is None else route_keys(moves)
            errors = F.binary_cross_entropy_with_logits(
                pre["reuse"], batch.labels.float(), reduction="none"
            )
            key = max(observed.unique().tolist(), key=lambda k: float(errors[observed == k].mean()))
            if adaptive and eligible:
                old_logits = predict(learner.model, moves, meter)
                group = observed == key
                hits = ((pre["reuse"][group] > 0) == batch.labels[group].bool()).float()
                after_hits = ((old_logits[group] > 0) == batch.labels[group].bool()).float()
                wait = (
                    confirm_reuse
                    and w == 0
                    and int(learner.model.dispatch[key]) == 0
                    and float(hits.mean()) < 0.8
                    and float(after_hits.mean()) >= 0.8
                )
                if wait:
                    deferred = True
                    skipped.append(dict(candidate="structural_trial", reason="confirm_reuse_next_window"))
                trial_window = w + 1
                for action, index in [] if wait else proposals(learner.model, key):
                    if cost_aware and action != "sleep" and float(hits.mean()) >= 0.8:
                        skipped.append(
                            dict(candidate=f"{action}-{index}", reason="paid_group_already_above_80")
                        )
                        continue
                    cand = copy.deepcopy(learner)
                    label = f"{action}-{index}"
                    trial_meter = Counter() if track_branch_costs else meter
                    if action == "grow":
                        issue(cand, key)
                        after = predict(cand.model, moves, trial_meter)
                        if not torch.allclose(old_logits, after, atol=1e-6, rtol=0):
                            raise RuntimeError("Allocation changed the source function")
                    else:
                        cand.model.dispatch[key] = index
                    if bank_id(cand) != bank:
                        raise RuntimeError("Candidate changed the protected bank")
                    floor = check_floors(cand, trial_meter)
                    peak = max(peak, sum(resident(v) for v in models.values()) + resident(cand))
                    if floor["violations"]:
                        skipped.append(dict(candidate=label, floors=floor))
                        if track_branch_costs:
                            meter.update(trial_meter)
                            skipped[-1]["serving_meter"] = dict(trial_meter)
                        continue
                    models[label] = cand
                    meters[label] = trial_meter
                    branches[label] = dict(action=action, index=index, updates=[])
        if w < 3:
            stages.append(copy.deepcopy(learner.model))
    if len(trace) != 4:
        raise ValueError("Four teaching windows are needed before a structural publication")
    panels = panels() if callable(panels) else panels
    panel_rows = {k: v[[0, 3] if k in ("first", "old_a") else [1, 2]] for k, v in panels.items()}
    scores = {op: {} for op in models}
    old_ref = {}
    for name, data in panel_rows.items():
        moves = data.reshape(-1, WIDTH)
        outputs = {op: predict(v.model, moves, meters[op]) for op, v in models.items()}
        old_logits = predict(prior.model, moves, meter) if name.startswith("old") else None
        labels = paid_batch(moves, outputs["reuse"], feedback).labels
        for op, logits in outputs.items():
            scores[op][name] = measures(logits, labels)
        if old_logits is not None:
            old_ref[name] = measures(old_logits, labels)
    floors = {op: check_floors(v, meters[op]) for op, v in models.items()}
    selected = "reuse"
    viable = []
    for op, info in branches.items():
        candidate = models[op]
        if track_branch_costs:
            meter.update(meters[op])
            info.update(serving_meter=dict(meters[op]), resident_bytes=resident(candidate))
        if bank_id(candidate) != bank or candidate.rng.getstate() != learner.rng.getstate():
            raise RuntimeError("Shadow and incumbent received different protection or replay draws")
        if not torch.equal(learner.replay.data.moves, candidate.replay.data.moves):
            raise RuntimeError("Unmatched replay content")
        info["verdict"] = admissible(
            info["action"], scores["reuse"], scores[op], old_ref, [floors["reuse"], floors[op]]
        )
        if info["verdict"]["passed"]:
            viable.append(op)
    if viable:
        losses = {op: sum(scores[op][k]["loss"] for k in ("first", "confirm")) / 2 for op in viable}
        size = lambda op: (int(models[op].model.dispatch[key] != 0), models[op].model.issued)
        if cost_aware:
            near = [op for op in viable if losses[op] <= min(losses.values()) + 0.01]
            selected = min(near, key=lambda op: (*size(op), losses[op], op))
        else:
            selected = min(viable, key=lambda op: (losses[op], *size(op), op))
        models[selected].version = max(v.version for v in models.values()) + 1
    chosen = models[selected]
    if floors[selected]["violations"]:
        raise RuntimeError("A published student violated its old margins")
    if audit_models is not None:
        audit_models.update({op: copy.deepcopy(v.model) for op, v in models.items()})
    stages.append(copy.deepcopy(chosen.model))
    return (
        chosen,
        stages,
        dict(
            eligible=eligible,
            key=key,
            selected=selected,
            branches=branches,
            skipped=skipped,
            scores=scores,
            trial_window=trial_window,
            deferred_reuse=deferred,
            old_reference=old_ref,
            floors=floors,
            bank=bank,
            updates=updates,
            trace=trace,
            serving_meter=dict(meter),
            peak_bytes=peak,
            seconds=time.perf_counter() - started,
            dispatch=chosen.model.dispatch.tolist(),
            issued=chosen.model.issued,
            resources=chosen.resource(),
            old_pass=qualified([scores[selected][k] for k in ("old_a", "old_b")], floors[selected]),
        ),
    )
