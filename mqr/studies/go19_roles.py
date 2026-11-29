"""Public role legends and legal 2×2 interventions on ten-move Go histories."""

from __future__ import annotations

import hashlib
import itertools
import random

import torch

from mqr.go import GoBoard
from mqr.studies.go17_history import POINTS, Batch, band

SEEDS = (8209, 8219, 8221, 8231, 8233, 8237, 8243, 8263)
READOUT_SEEDS = (8311, 8317, 8329, 8353, 8363, 8369, 8377, 8387)
CELLS = tuple(itertools.product(range(2), repeat=2))
IDENTITY = (0, 1, 2, 3)
ORBITS = [
    tuple(tuple((v + k) % 4 for v in (0, *rest)) for k in range(4))
    for rest in itertools.permutations((1, 2, 3))
]
TRAIN = sum(ORBITS[:3], ())
QUALIFY, ADMIT, SEALED = ORBITS[3:]
WIDTH = 14


def legend(row: list[int]) -> tuple[int, ...]:
    return tuple(band(p) for p in row[:4])


def live_view(game_moves: list[int]) -> list[int]:
    """Keep the public opening legend and the ten latest moves, in chronological order."""
    return game_moves[:4] + game_moves[-10:]


def role_facts(row: list[int]) -> tuple[int, int, int, int] | None:
    if len(row) != WIDTH:
        raise ValueError("Expected four legend moves and ten history moves")
    mapping = legend(row)
    if len(set(mapping)) != 4 or any(p >= 100 for p in row[:4]):
        raise ValueError("The four public legend moves must name four different regions")
    first = {}
    for p in row[4:]:
        if p < 100:
            first.setdefault(band(p), int(p >= 50))
    if len(first) < 4:
        return None
    return tuple(first[k] for k in mapping)


def answer(row: list[int]) -> int | None:
    bits = role_facts(row)
    return None if bits is None else bits[bits[2]] ^ bits[3]


def teachable(row: list[int]) -> bool:
    return legend(row) in TRAIN


def reveal(moves: torch.Tensor) -> Batch:
    rows = moves.reshape(-1, WIDTH)
    targets = [answer(row) for row in rows.tolist()]
    if None in targets:
        raise ValueError("All four roles need to occur in a teaching history")
    return Batch(rows, torch.tensor(targets, dtype=torch.uint8))


class Boards:
    def __init__(self, seed: int):
        self.rng = random.Random(seed + 190_019)
        self.used: set[str] = set()
        self.layouts: dict[str, list[str]] = {}

    def quartet(
        self, mapping: tuple[int, ...], q: int, z: int, order: tuple[int, int], split: str
    ) -> torch.Tensor:
        """Return [a*2+u,14] with only the two same-colour placements of each toggled event swapped."""
        e, c = order
        roles = (e, 1 - e, e, 1 - e, 2 + c, 3 - c, 2 + c, 3 - c)
        second_visit = (0, 0, 1, 1, 0, 0, 1, 1)
        while True:
            points = [[self.rng.choice(half) for half in POINTS[physical]] for physical in mapping]
            available = set(range(100)) - {p for pair in points for p in pair}
            header = [
                self.rng.choice(sorted(p for p in available if band(p) == physical)) for physical in mapping
            ]
            tail = self.rng.sample(sorted(available - set(header)), 2)
            rows = []
            layout = None
            for a, u in CELLS:
                bits = [u, u, q, z]
                bits[q] = a
                row = header + [points[r][bits[r] ^ flip] for r, flip in zip(roles, second_visit)] + tail
                board = GoBoard(10, komi=5.5)
                for p in row:
                    if not board.is_legal(p):
                        break
                    board.play(p)
                if len(board.move_history) != WIDTH or board.board.count(0) != 100 - WIDTH:
                    break
                position = tuple(board.board)
                if layout is not None and layout != position:
                    raise AssertionError("An intervention changed the final stones")
                layout = position
                if answer(row) != (a ^ z):
                    raise AssertionError("Constructed action differs from the public-history rule")
                rows.append(row)
            if len(rows) != 4:
                continue
            signature = hashlib.sha256(bytes(x + 1 for x in layout)).hexdigest()
            if signature not in self.used:
                self.used.add(signature)
                self.layouts.setdefault(split, []).append(signature)
                return torch.tensor(rows, dtype=torch.uint8)

    def panel(self, maps, *, repetitions: int, split: str, old: bool = False) -> torch.Tensor:
        qs = ((0, 0), (1, 1)) if old else CELLS
        rows = [
            self.quartet(m, q, z, (0, 0) if old else CELLS[(i + j + k) % 4], split)
            for i, m in enumerate(maps)
            for j, (q, z) in enumerate(qs)
            for k in range(repetitions)
        ]
        self.rng.shuffle(rows)
        return torch.stack(rows)


def make_data(seed: int) -> tuple[dict, dict, list, dict]:
    factory = Boards(seed)
    old = factory.panel((IDENTITY,), repetitions=128, split="prior", old=True)
    # Shuffle individual histories to avoid making the old prior depend on a paired training objective.
    old_rows = old.flatten(0, 1)[torch.randperm(1024, generator=torch.Generator().manual_seed(seed + 19))]
    schedules = []
    for _ in CELLS:
        maps = list(TRAIN) * 4
        for start in range(0, 48, 12):
            block = maps[start : start + 12]
            factory.rng.shuffle(block)
            maps[start : start + 12] = block
        schedules.append(maps)
    training = torch.stack(
        [
            torch.stack(
                [
                    factory.quartet(schedules[i][t], q, z, factory.rng.choice(CELLS), "teaching")
                    for i, (q, z) in enumerate(CELLS)
                ]
            )
            for t in range(40)
        ]
    )

    def old_panel(name):
        return factory.panel((IDENTITY,), repetitions=4, split=name, old=True)

    qualifications = [
        (
            factory.panel(QUALIFY, repetitions=1, split=f"qualification_{i}"),
            old_panel(f"qualification_old_{i}"),
        )
        for i in range(2)
    ]
    admission = {
        name: factory.panel(ADMIT, repetitions=1, split=f"admission_{name}") for name in ("first", "confirm")
    }
    admission["old"] = old_panel("admission_old")
    stream = dict(
        prior=old_rows.reshape(64, 16, WIDTH),
        teaching=training,
        qualifications=qualifications,
        admission=admission,
    )
    formal = dict(
        sealed=factory.panel(SEALED, repetitions=12, split="formal_sealed"),
        seen=factory.panel(TRAIN, repetitions=4, split="formal_seen"),
        old=factory.panel((IDENTITY,), repetitions=32, split="formal_old", old=True),
    )
    # Two consecutive source starts, then two sealed starts; each side sees both opponents and colours.
    starts = []
    for i in range(8):
        j = (i // 4) * 2 + i % 2
        m = SEALED[j] if (i // 2) % 2 else TRAIN[(seed + j) % len(TRAIN)]
        q, z = CELLS[(j + seed) % 4]
        starts.append(factory.quartet(m, q, z, CELLS[(i + seed) % 4], "arena")[i % 4].tolist())
    return stream, formal, starts, factory.layouts


def teaching_windows(quartets: torch.Tensor, grouped: bool) -> torch.Tensor:
    """Return identical 64 paid histories per four-window block, paired or distributed over windows."""
    if grouped:
        return quartets.reshape(-1, 16, WIDTH)
    rows = []
    for block in quartets.split(4):
        for t in range(4):
            rows.append(
                torch.stack([block[k, cell, (t + k + cell) % 4] for cell in range(4) for k in range(4)])
            )
    return torch.stack(rows)
