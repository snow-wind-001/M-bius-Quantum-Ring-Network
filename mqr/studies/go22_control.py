"""Causal functional routing. Only paid monitoring panels may choose the branch."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mqr.studies.go22_ring import ADAPTIVE, Guard, Student, View, update
from mqr.studies.go22_stream import Targets

# Interventions are in physical, not query-canonicalized, addresses.
TARGETS: tuple[Targets, ...] = (
    ((0, 1), (1, 4)), ((0, 4), (1, 1)), ((0, 4), (1, 2)), ((0, 0), (1, 5)),
)


def referee(row: list[int], key: int) -> int:
    """Independent teacher, returning an action in {0,1}."""
    if key not in range(4) or len(row) != 56:
        raise ValueError("Expected 56 actions and one key in 0..3")
    region = [[], []]
    for t in range(0, 48, 4):
        p = row[t]
        region[int(p % 10 >= 5)].append(int(p >= 50))
    left, right = region
    if key == 0:
        return left[1]
    if key == 1:
        return right[1]
    if key == 2:
        return int(left[4] == right[2])
    return int(left[0] == right[5])


@dataclass(frozen=True)
class Lesson:
    """Labels are held by the driver and released only after predictions."""

    view: View
    labels: torch.Tensor

    def select(self, i) -> Lesson:
        return Lesson(self.view.select(i), self.labels[i])

    @staticmethod
    def join(parts: list[Lesson]) -> Lesson:
        return Lesson(View.combine([p.view for p in parts]), torch.cat([p.labels for p in parts]))


def scores(logits: torch.Tensor, y: torch.Tensor) -> dict:
    good = ((logits > 0) == (y > 0)).reshape(-1, 4)
    return dict(accuracy=float(good.double().mean()),
                both_0=float((good[:, :2] & good[:, 2:]).double().mean()),
                both_1=float(good.reshape(-1, 2).all(1).double().mean()),
                quartet=float(good.all(1).double().mean()),
                hits=int(good.sum()), loss=float(torch.nn.functional.softplus(-y * logits).mean()))


def grade(model: Student, exam: Lesson, *, cut: bool = False) -> dict:
    return scores(model.evaluate(exam.view, cut=cut)[0], exam.labels)


def passed(g: dict) -> bool:
    return min(g["both_0"], g["both_1"]) >= 0.80


def choices(model: Student, key: int) -> dict[str, Student]:
    """The incumbent is unchanged until feedback and admission have completed."""
    result = {"reuse": model.copy()}
    if model.polarity is not None:
        reverse = model.copy()
        reverse.polarity[key] *= -1
        result["flip"] = reverse
    if model.arm not in ADAPTIVE:
        return result
    for i in range(model.issued):
        if i == model.routes[key]:
            continue
        alt = model.copy()
        alt.routes[key] = i
        op = "off" if not i else "wake" if i != model.active else "share"
        result[f"{op}-{i}"] = alt
    if model.issued < 3:
        alt = model.copy()
        alt.grow(key)
        result[f"grow-{alt.issued - 1}"] = alt
    return result


def admit(reports: dict) -> str:
    """Require two independent improvements, or a cheaper noninferior shutdown."""
    ref = reports["reuse"]["scores"]
    valid = []
    for name, item in reports.items():
        if name == "reuse" or not item.get("feasible", False):
            continue
        cur = item["scores"]
        off = name.startswith("off")
        item["checks"] = {
            "recall": item.get("recall", True),
            "old": all(cur[i]["accuracy"] >= max(.80, ref[i]["accuracy"] - .05) for i in (2, 3)),
            "new": all(cur[i]["hits"] >= ref[i]["hits"] + int(not off)
                       and cur[i]["loss"] <= ref[i]["loss"] + (.01 if off else -.01)
                       and min(cur[i]["both_0"], cur[i]["both_1"]) >= .8
                       for i in (0, 1)),
        }
        if all(item["checks"].values()):
            valid.append(name)
    if not valid:
        return "reuse"
    loss = {n: sum(x["loss"] for x in reports[n]["scores"][:2]) for n in valid}
    near = [n for n in valid if loss[n] <= min(loss.values()) + .02]
    return min(near, key=lambda n: (n.startswith("grow"), not n.startswith("off"), loss[n], n))


def transaction(model: Student, lesson: Lesson, guard: Guard, replay: Lesson,
                monitors: list[Lesson] | None = None,
                saved: dict[int, Lesson] | None = None) -> tuple[Student, dict]:
    """One shared 16-label window. On public cue changes, compare viable shadows."""
    key = int(lesson.view.keys[0])
    if monitors is not None and (len(monitors) != 4 or not (lesson.view.keys == key).all()):
        raise ValueError("Admission expects a uniform key and four panels")
    variants = choices(model, key) if monitors is not None else {"reuse": model.copy()}
    results = {}
    terms = 0
    base_peak = model.resident_bytes() + sum(m.resident_bytes() for m in variants.values())
    peak = base_peak
    committed = {}
    for name, branch in variants.items():
        if name != "reuse":
            old, _, count = branch.evaluate(guard.view)
            terms += count
            if float((old * guard.y - guard.floor).min()) < -1e-8:
                results[name] = dict(feasible=False)
                continue
        before, _, count = branch.evaluate(lesson.view)
        terms += count
        committed[name] = (before > 0).int().tolist()
    # One reveal to all branches after every viable pre-update prediction.
    y = lesson.labels
    for name in committed:
        branch = variants[name]
        step = update(branch, lesson.view, y, guard, (replay.view, replay.labels))
        terms += step["terms"]
        peak = max(peak, base_peak + branch.resident_bytes() + step["normal_bytes"])
        results[name] = dict(step=step, feasible=not step["violations"])
    selected = "reuse"
    if monitors is not None:
        if any(len(p.view) != 16 for p in monitors):
            raise ValueError("Four 16-row paid panels required")
        votes = {}
        for name in committed:
            votes[name] = []
            for p in monitors:
                logits, _, count = variants[name].evaluate(p.view)
                terms += count
                votes[name].append(logits)
        for name in committed:
            results[name]["scores"] = [scores(v, p.labels) for v, p in zip(votes[name], monitors)]
        if saved and model.arm in ("pool", "dynamic", "linked"):
            for name in committed:
                item = results[name]
                for past, sample in saved.items():
                    if past == key:
                        continue
                    old, _, base_terms = model.evaluate(sample.view)
                    new, _, new_terms = variants[name].evaluate(sample.view)
                    terms += base_terms + new_terms
                    correct = old * sample.labels > 0
                    if (new[correct] * sample.labels[correct] < 0.35 * old[correct] * sample.labels[correct]).any():
                        item["recall"] = False
        selected = admit(results)
    chosen = variants[selected]
    prev, current = model.active, chosen.routes[key]
    chosen.active = current
    if selected != "reuse":
        chosen.version = model.version + 1
    receipt = dict(
        key=key, operation=selected, steps=results, pre=committed, labels=(y > 0).int().tolist(),
        routes=chosen.routes.copy(), version=chosen.version, terms=terms, peak=peak,
        sleep=int(prev > 0 and prev != current), wake=int(0 < current < model.issued and prev != current),
        new=int(model.issued < chosen.issued), prior_active=prev,
    )
    if chosen.polarity is not None:
        receipt["polarity"] = chosen.polarity.copy()
    return chosen, receipt
