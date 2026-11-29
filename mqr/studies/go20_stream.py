"""Unannounced online tasks on legal 10×10 histories, with paid interventions and sealed roles."""

from __future__ import annotations

import hashlib
import itertools
import random

import torch

from mqr.go import GoBoard
from mqr.studies.go17_history import Batch, band
from mqr.studies.go19_roles import Boards, CELLS, WIDTH, legend, role_facts

SEEDS = (9103, 9109, 9127, 9133, 9151, 9161, 9173, 9181)
FOLLOWUP_SEEDS = (9221, 9227, 9239, 9241, 9257, 9277, 9281, 9293)
DEV = 9059
TASKS = dict(zip("ABCD", CELLS))


def task_order(seed: int) -> str:
    if seed == DEV:
        return "ABACBDCA"
    cohort = FOLLOWUP_SEEDS if seed in FOLLOWUP_SEEDS else SEEDS
    return "ABDCACDB" if seed not in cohort or cohort.index(seed) % 2 == 0 else "BACDBCDA"


def role_orbits() -> list[tuple]:
    """Keep event relabeling and global physical shifts inside each split."""
    remaining = set(itertools.permutations(range(4)))
    groups = []
    while remaining:
        a, b, q, z = min(remaining)
        orbit = {tuple((v + k) % 4 for v in row) for row in ((a, b, q, z), (b, a, q, z)) for k in range(4)}
        groups.append(tuple(sorted(orbit)))
        remaining -= orbit
    return groups


TRAIN, MONITOR, SEALED = role_orbits()


def context(row: list[int]) -> tuple[int, int]:
    return int(row[2] >= 50), int(50 <= row[-1] < 100)


def answer(row: list[int]) -> int | None:
    facts = role_facts(row)
    if facts is None:
        return None
    r, t = context(row)
    return facts[facts[2]] ^ facts[3] ^ (r & t)


def reveal(rows: torch.Tensor) -> Batch:
    moves = rows.reshape(-1, WIDTH)
    labels = [answer(row) for row in moves.tolist()]
    if None in labels:
        raise ValueError("A teaching history must include all four public roles")
    return Batch(moves, torch.tensor(labels, dtype=torch.uint8))


def intervene(rows: torch.Tensor, *, exchange: bool, reverse: bool) -> torch.Tensor:
    """Change public roles and redirect the query, or flip the interpretation on the same events."""
    new = rows.clone()
    mapping = legend(rows[0].tolist())
    for role, change in ((2, exchange), (3, reverse)):
        if change:
            visits = [k for k in range(4, 12) if band(int(rows[0, k])) == mapping[role]]
            i, j = visits
            new[:, [i, j]] = rows[:, [j, i]]
    if exchange:
        new[:, [0, 1]] = rows[:, [1, 0]]
    return new


def layout(row: list[int]) -> str | None:
    board = GoBoard(10, komi=5.5)
    for p in row:
        if not board.is_legal(p):
            return None
        board.play(p)
    if board.board.count(0) != 100 - len(row):
        return None
    return hashlib.sha256(bytes(s + 1 for s in board.board)).hexdigest()


class Families:
    def __init__(self, seed: int):
        self.boards = Boards(seed)
        self.rng = random.Random(seed + 2019)
        self.used: set[str] = set()
        self.signatures: dict[str, list[str]] = {}

    def make(self, maps: tuple, task: str, split: str, *, diagonal: bool = False) -> torch.Tensor:
        """Return [4,4,14] in (exchange,reverse) order, each group a strict Go19 quartet."""
        while True:
            q, z = self.rng.choice(CELLS)
            base = self.boards.quartet(
                self.rng.choice(maps), q, q if diagonal else z, self.rng.choice(CELLS), split
            )
            if context(base[0].tolist()) != TASKS[task]:
                continue
            group = torch.stack([intervene(base, exchange=bool(s), reverse=bool(f)) for s, f in CELLS])
            hashes = [[layout(row) for row in quartet] for quartet in group.tolist()]
            if any(None in values or len(set(values)) != 1 for values in hashes):
                continue
            unique = {values[0] for values in hashes}
            if len(unique) != 2 or unique & self.used:
                continue
            self.used.update(unique)
            self.signatures.setdefault(split, []).extend(sorted(unique))
            return group


def make_data(seed: int) -> tuple[dict, dict, list, dict]:
    factory = Families(seed)
    rng = factory.rng
    prior = []
    for w in range(32):
        task = "AB"[w % 2]
        if w < 16:
            # Both transformed cues together preserve q=z; all old actions still come from the referee.
            one = factory.make(TRAIN, task, "prior", diagonal=True)
            two = factory.make(TRAIN, task, "prior", diagonal=True)
            prior.append(torch.stack((one[0], one[3], two[0], two[3])))
        else:
            prior.append(factory.make(TRAIN, task, "prior"))
    order = task_order(seed)
    stream, panels = [], []
    for phase, name in enumerate(order):
        stream.append(torch.stack([factory.make(TRAIN, name, "stream") for _ in range(4)]))
        panels.append(
            {
                split: factory.make(MONITOR, task, "monitor")
                for split, task in (("first", name), ("confirm", name), ("old_a", "A"), ("old_b", "B"))
            }
        )
    qualify = [torch.stack([factory.make(MONITOR, task, "qualify") for task in "AB"]) for _ in range(2)]
    formal = {
        name: torch.stack([factory.make((mapping,), name, "formal") for mapping in SEALED])
        for name in TASKS
    }
    starts = []
    for i in range(8):
        maps = TRAIN if i % 4 < 2 else SEALED
        group = factory.make(maps, "ABCD"[(i // 2 + seed) % 4], "arena")
        starts.append(group[rng.randrange(4), rng.randrange(4)].tolist())
    return (
        dict(prior=torch.stack(prior), stream=torch.stack(stream), panels=panels, qualify=qualify),
        formal,
        starts,
        factory.signatures,
    )
