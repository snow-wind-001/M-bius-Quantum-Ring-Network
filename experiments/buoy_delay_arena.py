"""E14. Postfix, interleaving and paired conflicting interpretations on a 10x10 Go board."""
from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np

from experiments.stride_arena import Arena, _POINTS, _layout, _safe, _freeze
from mqr.go import GoBoard
from mqr.studies.bridge_board import CANDIDATES


def _event(x: list[int]) -> bool:
    return all((i >= 50) != (j >= 50) and (i % 10 >= 5) != (j % 10 >= 5)
               for i,j in zip(x[:2], x[2:], strict=True))


def _extra(rng: random.Random, points: set[int]) -> list[list[int]]:
    """Eight nuisance blocks with permanent liberties, none is a full event."""
    pool = list(sorted(set(_POINTS)-points))
    for _ in range(100):
        rng.shuffle(pool)
        extra = []
        test = points.copy()
        for p in pool:
            if _safe(test | {p}):
                test.add(p)
                extra.append(p)
                if len(extra) == 32:
                    break
        if len(extra) == 32:
            for _ in range(100):
                rng.shuffle(extra)
                blocks = [extra[i:i+4] for i in range(0,32,4)]
                if not any(_event(b) for b in blocks):
                    return blocks
    raise RuntimeError('Unable to place eight safe nuisance blocks')


def teacher(x: np.ndarray) -> np.ndarray:
    """From a physical [32,20] history compute [32,5,4] signs at the first pair."""
    b, w = x[:, ::4], x[:, 1::4]
    return 2*np.stack((b//10 >= 5, b % 10 >= 5, w//10 >= 5, w % 10 >= 5), 2).astype(int)-1


@dataclass(frozen=True)
class Panel:
    short: tuple[np.ndarray, np.ndarray]
    suffix: tuple[np.ndarray, np.ndarray]
    clear: np.ndarray
    mixed: np.ndarray
    labels: tuple[np.ndarray, np.ndarray]
    root: GoBoard

    def game(self) -> Arena:
        """The hidden interpretation is never passed to this transaction."""
        return Arena(self.mixed, self.labels[0], self.root.copy())


def _validate(x: np.ndarray) -> GoBoard:
    """Check all [32,T] rows have permanent liberties and identical colored stone sets.

    Every ordering is therefore legal. Separately replay the common root with GoBoard.
    """
    if x.shape[0] != 32 or x.shape[1] not in (20,56):
        raise ValueError('Unexpected panel size')
    points = set(x[0].tolist())
    if len(points) != x.shape[1] or not _safe(points):
        raise ArithmeticError('Duplicate or unsafe point')
    for i in (0,1):
        rows = np.sort(x[:, i::2], axis=1)
        if not (rows == rows[0]).all():
            raise ArithmeticError('Different colored boards')
    root = GoBoard(10)
    for p in x[0].tolist():
        if root.play(p).captures:
            raise ArithmeticError('Capture')
    if not all(root.is_legal(p) for p in CANDIDATES):
        raise ArithmeticError('Invalid menu')
    return root


def draw(seed: int) -> Panel:
    """One 32-row matched panel, including both five-event selections from six events."""
    rng = random.Random(seed)
    pairs = _layout(rng, [bool(rng.getrandbits(1)) for _ in range(12)])
    extra = _extra(rng, {p for pair in pairs for p in pair})
    white = [rng.randrange(2) for _ in range(6)]
    rows = list(range(32))
    rng.shuffle(rows)
    blocks = np.empty((32,14,4), dtype=np.int64)
    blocks[:, 6:] = np.array(extra)
    for i, r in enumerate(rows):
        for j in range(6):
            a, b = pairs[2*j:2*j+2]
            u, v = (r >> j) & 1 if j < 5 else r.bit_count() % 2, white[j]
            blocks[i,j] = (a[u], b[v], a[1-u], b[1-v])
    short = tuple(_freeze(blocks[:, j:5+j].reshape(32,20)) for j in range(2))
    suffix = tuple(_freeze(blocks[:, order].reshape(32,56)) for order in
                   (list(range(14)),list(range(1,6))+[0]+list(range(6,14))))
    indices = sorted(rng.sample(range(14),6))
    events, other = iter(range(6)), iter(range(6,14))
    perm = [next(events) if j in indices else next(other) for j in range(14)]
    mixed = _freeze(blocks[:, perm].reshape(32,56))
    # Exchange first black of the sixth event and of one nuisance block. Keep colors,
    # root and the first five targets unchanged for this unambiguous control.
    clear = blocks.copy()
    for i in range(32):
        for j in range(6,14):
            for pos in (0,2):
                a, b = blocks[i,5].tolist(), blocks[i,j].tolist()
                a[0], b[pos] = b[pos], a[0]
                if not _event(a) and not _event(b):
                    clear[i,5], clear[i,j] = a, b
                    break
            else:
                continue
            break
        else:
            raise ArithmeticError('Missing unmatched nuisance swap')
    clean = _freeze(clear[:, perm].reshape(32,56))
    for x in short:
        _validate(x)
    root = _validate(mixed)
    for x in (*suffix, clean):
        if _validate(x).position_key() != root.position_key():
            raise ArithmeticError('Mismatch across long conditions')
    return Panel(short, suffix, clean, mixed, tuple(_freeze(teacher(x)) for x in short), root)
