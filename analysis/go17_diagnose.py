"""Post-main diagnostics for event coverage and the source of negative transfer."""

from __future__ import annotations

import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import go17_growth as study
from mqr.studies.go17_history import Batch, HELD_GROUPS, HistorySet, SEEDS, TASKS, groups_for
from mqr.studies.go17_online import Learner
from mqr.studies.go17_ring import Student


def coverage(seed: int) -> dict:
    factory = HistorySet(seed + 291151)
    seen = [g for t in TASKS for g in groups_for(t) if g not in HELD_GROUPS]
    missing = sorted(HELD_GROUPS)
    test = {
        "seen": factory.sample(128, seen, "diagnostic_test_seen"),
        "novel": factory.sample(128, missing, "diagnostic_test_novel"),
    }
    batches = {"seen_only": [], "mixed": []}
    for _ in range(4):
        common = factory.sample(4, seen, "diagnostic_feedback")
        batches["seen_only"].append(Batch.join([common, factory.sample(4, seen, "diagnostic_feedback")]))
        batches["mixed"].append(Batch.join([common, factory.sample(4, missing, "diagnostic_feedback")]))
    results = {}
    for arm in ("independent", "coupled"):
        results[arm] = {}
        for name, windows in batches.items():
            model = Student(seed, arm)
            model.load_state_dict(study.restore(study.CACHE / f"mechanism-{arm}-{seed}.pt"))
            opt = torch.optim.Adam(model.parameters(), lr=0.012)
            curve = [study.evaluate(model, test)]
            for batch in windows:
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(model(batch.moves), batch.labels.float()).backward()
                opt.step()
                curve.append(study.evaluate(model, test))
            results[arm][name] = curve
    return dict(arms=results, layouts={k: sorted(v) for k, v in factory.signatures.items()})


def retention(seed: int) -> dict:
    data = study.restore(study.CACHE / f"data-{seed}.pt")
    original = Learner(seed, "growth")
    result = {}
    for name, windows in zip(data["order"], data["stream"]):
        if name in "CD" and name not in result:
            result[name] = {}
            for variant, guard, replay in (
                ("guard", True, True),
                ("replay", False, True),
                ("free", False, False),
            ):
                target = copy.deepcopy(original)
                curve = [study.evaluate(target.model, data["test"])]
                logs = []
                for b in windows:
                    logs.append(target.update(b, protect=guard, rehearse=replay))
                    curve.append(study.evaluate(target.model, data["test"]))
                anchors = original.anchors.data.select(slice(0, len(original.anchors)))
                with torch.no_grad():
                    margin = (2 * anchors.labels.float() - 1) * target.model(anchors.moves)
                    violations = int((margin < original.floors[: len(anchors)] - 1e-5).sum())
                result[name][variant] = dict(
                    curve=curve,
                    accepted=sum(w["accepted"] for w in logs),
                    step=sum(w["step_norm"] for w in logs),
                    old_anchors=len(anchors),
                    violations=violations,
                )
        for batch in windows:
            original.update(batch)
    return result


def run(seed: int) -> None:
    torch.set_num_threads(1)
    study.save(
        study.OUT / f"go17_diagnosis_{seed}.json",
        dict(seed=seed, coverage=coverage(seed), retention=retention(seed)),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, SEEDS))
