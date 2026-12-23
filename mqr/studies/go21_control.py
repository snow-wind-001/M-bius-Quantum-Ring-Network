"""Context-specific ring trials after all fourteen public moves have been observed."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch

from mqr.studies.go19_roles import WIDTH
from mqr.studies.go20_control import online_phase as compare_phase
from mqr.studies.go21_stream import reveal


def context_keys(moves: torch.Tensor) -> torch.Tensor:
    """Return [B] route keys for complete [B,14] histories, before receiving feedback."""
    if moves.ndim != 2 or moves.shape[1] != WIDTH:
        raise ValueError("Routing requires the complete public history")
    early = moves[:, 2] >= 50
    late = (moves[:, -1] >= 50) & (moves[:, -1] < 100)
    return 2 * early.long() + late.long()


def _lifecycle(
    before: list[int], issued: int, previous_key: int | None, receipt: dict
) -> dict:
    """A route change only retires an expert when its last user disconnects."""
    key = receipt["key"]
    after = receipt["dispatch"]
    live_before = set(before) - {0}
    live_after = set(after) - {0}
    changed = before[key] != after[key]
    return dict(
        allocated=receipt["issued"] - issued,
        slept=len(live_before - live_after),
        woke=sum(i <= issued for i in live_after - live_before),
        shared=int(changed and after[key] in live_before),
        detached=int(changed and before[key] in live_after),
        context_returns=int(previous_key is not None and previous_key != key and before[key] != 0),
    )


def _record_costs(receipt: dict) -> None:
    """Per-alternative counts are subsets of the existing all-branch phase budget."""
    for branch in (receipt, *receipt["branches"].values()):
        for step in branch["updates"]:
            step.setdefault("change", "none")
            step.setdefault("trials", 0)
            step.setdefault("query_step", 0.0)
    for branch in receipt["branches"].values():
        updates = branch["updates"]
        checks = branch["verdict"]["checks"]
        branch["rejected_by"] = [name for name, passed in checks.items() if not passed]
        branch["cost"] = dict(
            affine_macs=branch["serving_meter"]["affine_macs"]
            + sum(u["meter"]["affine_macs"] for u in updates),
            shadow_windows=len(updates),
            reused_teaching=16 * len(updates),
            readout_trials=sum(u["trials"] for u in updates),
            accepted=sum(u["accepted"] for u in updates),
            resident_bytes=branch["resident_bytes"],
        )


def online_phase(
    learner,
    prior,
    rows: Iterable[torch.Tensor],
    panels: dict | Callable[[], dict],
    *,
    adaptive: bool,
    eligible: bool,
) -> tuple:
    """Commit predictions, then buy 4×16 labels and 32 shared admission labels."""
    before = learner.model.dispatch.tolist()
    if len(before) != 4:
        raise ValueError("The student must route by both public context bits")
    issued = learner.model.issued
    previous_key = getattr(learner, "last_context_key", None)
    chosen, stages, receipt = compare_phase(
        learner,
        prior,
        rows,
        panels,
        adaptive=adaptive,
        eligible=eligible,
        cost_aware=True,
        confirm_reuse=True,
        feedback=lambda moves, committed: reveal(moves).labels,
        route_keys=context_keys,
        track_branch_costs=True,
    )
    receipt["lifecycle"] = _lifecycle(before, issued, previous_key, receipt)
    chosen.last_context_key = receipt["key"]
    _record_costs(receipt)
    return chosen, stages, receipt
