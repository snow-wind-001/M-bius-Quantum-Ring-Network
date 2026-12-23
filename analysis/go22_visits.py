"""Post-hoc Go22 readout probes. Each task starts fresh, outside the continual learner."""

from __future__ import annotations

import json
import statistics
import sys
from itertools import product
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.go22_functions import DELAYS, SEEDS
from mqr.studies.go22_ring import Student, observe, update
from mqr.studies.go22_stream import make_batch, verify

ARMS = ("fixed", "decay", "compensated", "register")
TASKS = [(a, n) for a, n in product(range(2), range(6))]
TASKS += [(0, i, 1, j) for i, j in product(range(6), repeat=2)]


def labels(moves: torch.Tensor, task: tuple) -> torch.Tensor:
    """Referee sign at the requested visit, or +1 iff the two signs agree."""
    answers = []
    for row in moves.tolist():
        signs = [[], []]
        for p in row[:48:4]:
            signs[int(p % 10 >= 5)].append(1 if p >= 50 else -1)
        answer = signs[task[0]][task[1]]
        if len(task) == 4:
            answer *= signs[task[2]][task[3]]
        answers.append(answer)
    return torch.tensor(answers, dtype=torch.float64)


def probe(seed: int) -> tuple[list[dict], list[str]]:
    """Fit 48 separate tasks on common paid panels and score 128 shared sealed boards."""
    base = seed * 1000 + 500
    rng = torch.Generator().manual_seed(base)
    candidates = make_batch(base, 512, sealed=True)
    hashes = verify(candidates, sealed=True)["layouts"]
    exams = candidates[torch.arange(0, 512, 4) + torch.randint(4, (128,), generator=rng)]
    views = [observe(exams, torch.zeros(128, dtype=torch.long), d) for d in DELAYS]
    samples = []
    for k, task in enumerate(TASKS, 1):
        a, n = task[:2]
        single = len(task) == 2
        other = (1 - a, (SEEDS.index(seed) + n + a) % 6) if single else task[2:]
        targets = ((a, n), other)
        moves = make_batch(base + k, 16, targets=targets)
        hashes.extend(verify(moves, targets, sealed=False)["layouts"])
        delay = torch.randint(16, (4,), generator=rng).repeat_interleave(4)
        view = observe(moves, torch.zeros(16, dtype=torch.long), delay)
        students = {arm: Student(arm) for arm in ARMS}
        # All versions are zero. Commit every prediction before revealing this task's signs.
        pred = {arm: model.evaluate(view)[0] for arm, model in students.items()}
        y = labels(moves, task)
        assert y.sum() == 0
        gold = labels(exams, task)
        for arm, student in students.items():
            receipt = update(student, view, y, guard=None)
            assert receipt["correct"] == int(((pred[arm] > 0) == (y > 0)).sum())
            logits = torch.stack([student.evaluate(v)[0] for v in views])
            signed = logits * gold
            # Distinguish strict decisions from round-off at tied zero responses.
            tied = signed.abs() <= 1e-12
            samples.append(dict(
                seed=seed, arm=arm, kind="single" if single else "pair", task=task,
                pre=receipt["correct"] / 16, accepted=receipt["accepted"], step=receipt["step"],
                accuracy=((logits > 0) == (gold > 0)).double().mean(1).tolist(),
                signed_logit=signed.mean(1).tolist(),
                near_zero=tied.double().mean(1).tolist(),
                tie_half_accuracy=((signed > 1e-12).double() + 0.5 * tied.double()).mean(1).tolist(),
            ))
    return samples, hashes


def summarize(samples: list[dict]) -> dict:
    """Means weight tasks and seeds equally. All tasks have the same evaluation count."""
    result = dict(
        fits=len(samples), accepted=sum(int(r["accepted"]) for r in samples),
        pre=statistics.mean(r["pre"] for r in samples),
        step=statistics.mean(r["step"] for r in samples),
    )
    for field in ("accuracy", "signed_logit", "near_zero", "tie_half_accuracy"):
        result[field] = [statistics.mean(r[field][i] for r in samples) for i in range(len(DELAYS))]
    return result


def report() -> dict:
    rows, layouts = [], []
    for seed in SEEDS:
        probes, hashes = probe(seed)
        rows.extend(probes)
        layouts.extend(hashes)
    assert len(set(layouts)) == len(layouts) == len(SEEDS) * (128 + 48 * 4)
    primary = set()
    for path in (ROOT / "analysis/results/go22").glob("inputs-*.json"):
        primary.update(json.loads(path.read_text())["layouts"])
    assert primary.isdisjoint(layouts)
    summary = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        summary[arm] = {}
        for kind in ("single", "pair"):
            subset = [r for r in group if r["kind"] == kind]
            summary[arm][kind] = dict(
                **summarize(subset),
                by_seed={str(s): summarize([r for r in subset if r["seed"] == s]) for s in SEEDS},
                by_visit={
                    str(n + 1): summarize([r for r in subset if r["task"][1] == n]) for n in range(6)
                },
                by_task={
                    ",".join(f"{a}:{n+1}" for a, n in zip(t[::2], t[1::2])): summarize(
                        [r for r in subset if r["task"] == t]
                    ) for t in TASKS if len(t) == (2 if kind == "single" else 4)
                },
            )
    return dict(
        study="Post-hoc readout only. Each task and seed starts from zero, outside continual training.",
        protocol="16 paid labels after pre predictions, one update, no guard or replay, public key 0.",
        teaching="Four intervention quartets. Irrelevant opposite visit cycles across single tasks and seeds.",
        evaluation="128 independent sealed layouts per seed, one random row per quartet, shared across tasks.",
        ties="Strict >0 decision. Supplemental sensitivity scores give 0.5 credit when |logit| <= 1e-12.",
        indexing="Array order follows delays. Task = address:visit (one-based visit). Pair by_visit uses left N.",
        seeds=SEEDS, delays=DELAYS, teaching_delay_per_quartet=[0, 15],
        independent_fits=len(rows), distinct_layouts=len(layouts), primary_layouts_checked=len(primary),
        by_arm=summary,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = report()
    path = ROOT / "analysis/results/go22_visits.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for arm, metrics in result["by_arm"].items():
        for kind, numbers in metrics.items():
            print(arm, kind, numbers["accepted"], numbers["accuracy"], numbers["signed_logit"])
