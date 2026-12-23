"""Go22. Paired long histories with public event slots and held-out timing schedules."""

from __future__ import annotations

import hashlib
import random

import torch

from mqr.go import GoBoard

WIDTH = 56
VISITS = 6
EVENTS = tuple(range(0, 48, 4))
Targets = tuple[tuple[int, int], tuple[int, int]]
DEFAULT_TARGETS: Targets = ((0, 1), (1, 4))
CELLS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
POOLS = {
    (address, sign): tuple(
        p for p in range(100) if p % 10 // 5 == address and 2 * (p // 50) - 1 == sign
    )
    for address in range(2)
    for sign in (-1, 1)
}


def _check_targets(targets: Targets) -> None:
    if len(targets) != 2 or targets[0] == targets[1]:
        raise ValueError("Two distinct address/visit pairs are required")
    if any(a not in range(2) or n not in range(VISITS) for a, n in targets):
        raise ValueError("Expected address 0 or 1 and a zero-based visit in [0, 5]")


def _schedule(rng: random.Random, sealed: bool) -> list[int]:
    # Inversion parity separates *entire* schedules while retaining both addresses
    # and all six visit indices on each side. 36 is even, so either ordering works.
    order = [0] * VISITS + [1] * VISITS
    while True:
        rng.shuffle(order)
        inversions = sum(order[:i].count(1) for i, a in enumerate(order) if not a)
        if inversions % 2 == sealed:
            return order


def _layout(order: list[int], rng: random.Random) -> list[int]:
    """Sample a liberty-safe final board before drawing any event signs."""
    while True:
        pools = {k: rng.sample(v, VISITS) for k, v in POOLS.items()}
        remaining = sorted(set(range(100)).difference(*pools.values()))
        filler = iter(rng.sample(remaining, WIDTH - 2 * len(order)))
        moves = []
        for a in order:
            moves.extend((pools[a, -1].pop(), next(filler), pools[a, 1].pop(), next(filler)))
        moves.extend(filler)
        # If every final group has a liberty, every prefix group has either that
        # liberty or a path to it whose first unplayed stone is still vacant.
        board = GoBoard.from_stones(10, black=moves[::2], white=moves[1::2])
        pending = set(moves)
        while pending:
            group, liberties = board._group_and_liberties(board.board, pending.pop())
            if not liberties:
                break
            pending.difference_update(group)
        else:
            return moves


def make_batch(
    seed: int, size: int, *, sealed: bool = False, targets: Targets = DEFAULT_TARGETS,
) -> torch.Tensor:
    """Return [size,56] legal histories in (--,-+,+-,++) intervention quartets.

    Every fourth ply through ply 44 is a public event. The left/right half names
    the address and the upper/lower half encodes -1/+1. A same-colour placement
    two plies later completes the pair. The last eight moves are distractors.
    """
    _check_targets(targets)
    if size <= 0 or size % 4:
        raise ValueError("Batch size must be a positive multiple of four")
    rng = random.Random(f"go22/{seed}/{int(sealed)}/{tuple(map(tuple, targets))}")
    rows = []
    for _ in range(size // 4):
        order = _schedule(rng, sealed)
        base = _layout(order, rng)
        plies = {(a, order[:i].count(a)): t for i, (a, t) in enumerate(zip(order, EVENTS))}
        for key, t in plies.items():
            if key not in targets and rng.getrandbits(1):
                base[t], base[t + 2] = base[t + 2], base[t]
        for signs in CELLS:
            row = base.copy()
            for key, sign in zip(targets, signs):
                if sign > 0:
                    t = plies[key]
                    row[t], row[t + 2] = row[t + 2], row[t]
            rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def decode(moves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode [N,56] moves into [N,2,6] signed event bits and zero-based plies."""
    if moves.ndim != 2 or moves.shape[1] != WIDTH:
        raise ValueError(f"Expected [N,{WIDTH}] moves")
    points = moves[:, :48:4].long()
    addresses = points % 10 // 5
    if ((points < 0) | (points >= 100)).any() or (addresses.sum(1) != VISITS).any():
        raise ValueError("Expected six public event placements per address")
    # Preserve the actual chronological order *within* each address.
    indices = addresses.argsort(dim=1, stable=True)
    bits = 2 * (points.gather(1, indices) >= 50).float() - 1
    return bits.reshape(-1, 2, VISITS), (4 * indices).reshape(-1, 2, VISITS)


def verify(
    moves: torch.Tensor, targets: Targets = DEFAULT_TARGETS, *, sealed: bool | None = None,
) -> dict:
    """Independently decode and replay every row. Check masks and isolated interventions."""
    _check_targets(targets)
    assert len(moves) > 0 and len(moves) % 4 == 0
    bits, times = (x.tolist() for x in decode(moves))
    layouts, delays = [], []
    for start in range(0, len(moves), 4):
        family = moves[start : start + 4].tolist()
        for i, row in enumerate(family):
            board = GoBoard(10)
            for p in row:
                assert 0 <= p < 100
                result = board.play(p)
                assert result.captures == 0
            position = board.position_key(), board.legal_moves()
            if i == 0:
                baseline = position
                layouts.append(hashlib.sha256(bytes(s + 1 for s in board.board)).hexdigest())
            assert position == baseline
            visits = [[], []]
            for t in range(0, 48, 4):
                p, paired = row[t], row[t + 2]
                address = int(p % 10 >= 5)
                assert int(paired % 10 >= 5) == address
                assert (p < 50) != (paired < 50)
                n = len(visits[address])
                visits[address].append(t)
                assert bits[start + i][address][n] == (-1 if p < 50 else 1)
            assert visits == times[start + i]
            if sealed is not None:
                inversions = sum(right < left for right in visits[1] for left in visits[0])
                assert inversions % 2 == sealed
            expected = family[0].copy()
            for (a, n), sign in zip(targets, CELLS[i]):
                t = visits[a][n]
                assert bits[start + i][a][n] == sign
                delays.append(WIDTH - 1 - t)
                if sign > 0:
                    expected[t], expected[t + 2] = expected[t + 2], expected[t]
            assert row == expected
    assert len(set(layouts)) == len(layouts)
    return dict(
        quartets=len(layouts), histories=len(moves), layouts=layouts,
        min_delay=min(delays), max_delay=max(delays),
    )
