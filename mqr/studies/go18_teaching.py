"""Select informative Go histories from public moves, without access to candidate outcomes."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

import torch

from mqr.studies.go17_history import Batch, HELD_GROUPS, HistorySet, band, history_label


SEEDS = (7207, 7211, 7219, 7229, 7237, 7243, 7253, 7261)
CELLS = tuple(itertools.product(range(2), repeat=2))
ORDERS = ((0, 0), (1, 0), (0, 1))
GROUPS = tuple(itertools.product(range(2), repeat=3))
SEEN = tuple(g for g in GROUPS if g not in HELD_GROUPS)
OLD = tuple(g for g in SEEN if g[0] == g[1])
FACTS = tuple(itertools.product(range(2), repeat=6))


def public_facts(moves: list[int]) -> tuple[int, ...] | None:
    """Return first-location bits L,R,q,z and relative event/cue order; no action label."""
    first, times = {}, {}
    for t, point in enumerate(moves):
        if point < 100:
            region = band(point)
            if region not in first:
                first[region], times[region] = int(point >= 50), t
    if len(first) != 4:
        return None
    return (*(first[r] for r in range(4)), int(times[1] < times[0]), int(times[3] < times[2]))


def group_of(facts: tuple[int, ...]) -> tuple[int, int, int]:
    l, r, q, z, _, _ = facts
    return q, z, (l, r)[1 - q]


def teachable(moves: list[int]) -> bool:
    facts = public_facts(moves)
    return facts is not None and group_of(facts) in SEEN and facts[-2:] in ORDERS


def reveal(moves: torch.Tensor) -> Batch:
    """Return the true rule outcomes for the queried complete histories [N,10]."""
    labels = [history_label(row) for row in moves.tolist()]
    if None in labels:
        raise ValueError("A queried history is missing one of its four regions")
    return Batch(moves, torch.tensor(labels, dtype=torch.uint8))


def fact_ids(moves: torch.Tensor) -> torch.Tensor:
    rows = [public_facts(m) for m in moves.reshape(-1, 10).tolist()]
    if None in rows:
        raise ValueError("Committee needs histories with four observed regions")
    ids = [sum(bit << (5 - i) for i, bit in enumerate(row)) for row in rows]
    return torch.tensor(ids).reshape(moves.shape[:-1])


def compatible_rules(old: Batch) -> tuple[torch.Tensor, int]:
    """Fit an unweighted set of rival programs to previously paid feedback only."""
    distinct = set()
    for chronological, selector, inversion in itertools.product(range(2), range(6), range(6)):
        predictions = []
        for left, right, q, z, event_order, cue_order in FACTS:
            first, second = (z, q) if cue_order else (q, z)
            cues = (q, z, first, second, 0, 1)
            region = cues[selector] ^ (event_order if chronological else 0)
            predictions.append((left, right)[region] ^ cues[inversion])
        distinct.add(tuple(predictions))
    table = torch.tensor(sorted(distinct), dtype=torch.uint8).T
    keep = (table[fact_ids(old.moves)] == old.labels[:, None]).all(0)
    return table[:, keep], len(distinct)


@dataclass
class Lesson:
    indices: list[int]
    separated: float
    disagreement: float


def choose_lessons(moves: torch.Tensor, table: torch.Tensor, seed: int) -> dict[str, Lesson]:
    """Choose eight complete pairs from [candidates,2,10] before any new labels are revealed."""
    rng = random.Random(seed)
    facts = [public_facts(p[0]) for p in moves.tolist()]
    cells = [x[2:4] for x in facts]
    indices = list(range(len(moves)))
    rng.shuffle(indices)
    by_cell = {cell: [i for i in indices if cells[i] == cell] for cell in CELLS}
    common = [by_cell[cell][0] for cell in CELLS]
    votes = table[fact_ids(moves)]
    left, right = torch.triu_indices(table.size(1), table.size(1), offset=1)
    distinguish = (votes[:, :, left] != votes[:, :, right]).any(1)
    if not distinguish.size(1):
        raise ValueError("The old experience left no competing hypotheses")

    def lesson(ids: list[int]) -> Lesson:
        partition = distinguish[ids]
        return Lesson(ids, float(partition.any(0).float().mean()), float(partition.float().mean()))

    selected = common.copy()
    covered = distinguish[common].any(0)
    remaining = set(CELLS)
    while remaining:
        options = [i for i in indices if i not in selected and cells[i] in remaining]
        best = max(options, key=lambda i: (int((distinguish[i] & ~covered).sum()), int(distinguish[i].sum())))
        selected.append(best)
        remaining.remove(cells[best])
        covered = covered | distinguish[best]
    random_ids = common + [by_cell[cell][1] for cell in CELLS]
    diagonal = by_cell[(0, 0)][:4] + by_cell[(1, 1)][:4]
    # Same position permutation in every lesson; both members of every selected pair are kept.
    permutation = list(range(8))
    rng.shuffle(permutation)
    return {
        name: lesson([ids[i] for i in permutation])
        for name, ids in (("guided", selected), ("random", random_ids), ("diagonal", diagonal))
    }


def make_data(seed: int) -> tuple[dict, dict, dict]:
    factory = HistorySet(seed + 81031)
    rng = random.Random(seed + 443)

    def pair(group, order, split):
        return factory.sample(1, [group], split, chronology=order).moves

    def by_cell(per_cell: int, split: str) -> torch.Tensor:
        pairs = []
        for cell in CELLS:
            population = [(g, order) for g in SEEN if g[:2] == cell for order in ORDERS]
            n, remainder = divmod(per_cell, len(population))
            combos = population * n + rng.sample(population, remainder)
            pairs.extend(pair(g, order, split) for g, order in combos)
        rng.shuffle(pairs)
        return torch.stack(pairs)

    prior = torch.stack([factory.sample(8, list(OLD), "prior").moves for _ in range(64)])
    pools = torch.stack([by_cell(6, "candidates") for _ in range(32)])
    panels = []
    for _ in range(4):
        panels.append(
            dict(
                first=by_cell(4, "admission").flatten(0, 1),
                confirm=by_cell(4, "confirmation").flatten(0, 1),
                old=factory.sample(16, list(OLD), "old_gate").moves,
            )
        )
    starts = [pair(SEEN[i % len(SEEN)], ORDERS[i % len(ORDERS)], "arena")[i % 2].tolist() for i in range(8)]
    formal = {}
    for name, groups, orders, repetitions in (
        ("semantic", sorted(HELD_GROUPS), ORDERS, 16),
        ("temporal", SEEN, ((1, 1),), 16),
        ("joint", sorted(HELD_GROUPS), ((1, 1),), 32),
        ("seen", SEEN, ORDERS, 8),
        ("old", OLD, ((0, 0),), 16),
    ):
        formal[name] = torch.cat(
            [pair(g, order, "formal_" + name) for g in groups for order in orders for _ in range(repetitions)]
        )
    return (
        dict(prior=prior, pools=pools, panels=panels, starts=starts),
        formal,
        {split: sorted(values) for split, values in factory.signatures.items()},
    )
