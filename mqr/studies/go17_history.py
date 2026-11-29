"""Legal 10×10 paired histories and their observable, causal event encoding."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import torch

from mqr.go import GoBoard
from mqr.go_agent import GoVectorEncoder


SEEDS = (6101, 6107, 6113, 6121, 6131, 6143)
TASKS = {"A": (0, 0), "B": (1, 1), "C": (0, 1), "D": (1, 0)}
HELD_GROUPS = {(0, 1, 1), (1, 0, 0)}
STEPS, FEATURES = 10, 12
BANDS = tuple(0 if c < 3 else 2 if c < 5 else 3 if c < 7 else 1 for c in range(10))
POINT_BAND = torch.tensor([BANDS[p % 10] for p in range(100)] + [0])
POINTS = [
    [tuple(p for p in range(100) if BANDS[p % 10] == band and (p >= 50) == bit) for bit in range(2)]
    for band in range(4)
]


def band(point: int) -> int:
    return BANDS[point % 10]


def history_label(moves: list[int]) -> int | None:
    """Read the first public placement in each band of this window."""
    first = {}
    for point in moves:
        if point != 100:
            first.setdefault(band(point), int(point >= 50))
    if len(first) < 4:
        return None
    return first[first[2]] ^ first[3]


@dataclass
class Batch:
    moves: torch.Tensor
    labels: torch.Tensor

    def select(self, index) -> Batch:
        return Batch(self.moves[index], self.labels[index])

    def __len__(self) -> int:
        return len(self.labels)

    @staticmethod
    def join(parts: list[Batch]) -> Batch:
        return Batch(torch.cat([p.moves for p in parts]), torch.cat([p.labels for p in parts]))


def observations(moves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode [B,T] actual moves with causal first visits; no future fact or label is used."""
    points = moves.long()
    valid = points < 100
    groups = POINT_BAND[points]
    onehot = torch.nn.functional.one_hot(groups, 4).float() * valid.unsqueeze(-1)
    first = onehot * (onehot.cumsum(1) == 1)
    side = torch.where(points >= 50, 1.0, -1.0) * valid
    row = ((points // 10).float() - 4.5) / 4.5
    col = ((points % 10).float() - 4.5) / 4.5
    placed = valid.float()
    features = torch.cat(
        (
            first * side.unsqueeze(-1),
            onehot * side.unsqueeze(-1),
            first.sum(-1, keepdim=True),
            (row * placed).unsqueeze(-1),
            (col * placed).unsqueeze(-1),
            placed.unsqueeze(-1),
        ),
        dim=-1,
    )
    return features, groups, valid


class HistorySet:
    """Sample distinct board layouts, verifying each opposite-label pair with the Go referee."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.encoder = GoVectorEncoder(10, 306, projection_mode="identity")
        self.signatures: dict[str, set[str]] = {}
        self.used: set[str] = set()
        self.rejected = 0

    def sample(
        self, pairs: int, groups: list[tuple[int, int, int]], split: str,
        *, chronology: tuple[int, int] = (0, 0),
    ) -> Batch:
        """Generate legal opposite-answer pairs, optionally swapping the event and cue orders."""
        if chronology not in ((0, 0), (0, 1), (1, 0), (1, 1)):
            raise ValueError("Event and cue order flags must each be binary")
        event, cue = chronology
        order = (event, 1 - event, event, 1 - event, 2 + cue, 3 - cue, 2 + cue, 3 - cue)
        whole, extra = divmod(pairs, len(groups))
        choices = groups * whole + self.rng.sample(groups, extra)
        self.rng.shuffle(choices)
        rows = []
        for q, z, unselected in choices:
            while True:
                locations = [[self.rng.choice(half) for half in area] for area in POINTS]
                used = {p for pair in locations for p in pair}
                tail = self.rng.sample([p for p in range(100) if p not in used], 2)
                variants = []
                for answer in (0, 1):
                    bits = [unselected, unselected, q, z]
                    bits[q] = answer ^ z
                    flips = (0, 0, 1, 1, 0, 0, 1, 1)
                    moves = [locations[b][bits[b] ^ f] for b, f in zip(order, flips)] + tail
                    game = GoBoard(10, komi=5.5)
                    for move in moves:
                        if not game.is_legal(move):
                            break
                        game.play(move)
                    if len(game.move_history) != STEPS or game.board.count(0) != 90:
                        break
                    if history_label(moves) != answer:
                        raise AssertionError("Referee and constructed history disagree")
                    variants.append((moves, game))
                if len(variants) != 2:
                    self.rejected += 1
                    continue
                a, b = (v[1] for v in variants)
                signature = hashlib.sha256(bytes(v + 1 for v in a.board)).hexdigest()
                if signature in self.used:
                    continue
                if (
                    a.position_key() != b.position_key()
                    or a.legal_moves() != b.legal_moves()
                    or not torch.equal(self.encoder.exact_features(a), self.encoder.exact_features(b))
                ):
                    raise AssertionError("Final observation or legal mask leaks the opposite answer")
                final_features = observations(torch.tensor([v[0] for v in variants]))[0][:, -1]
                if not torch.equal(final_features[0], final_features[1]):
                    raise AssertionError("Final student feature leaks the answer")
                self.used.add(signature)
                self.signatures.setdefault(split, set()).add(signature)
                rows.extend((v[0], y) for y, v in enumerate(variants))
                break
        self.rng.shuffle(rows)
        return Batch(
            torch.tensor([r[0] for r in rows], dtype=torch.uint8),
            torch.tensor([r[1] for r in rows], dtype=torch.uint8),
        )


def groups_for(task: str) -> list[tuple[int, int, int]]:
    return [(*TASKS[task], other) for other in (0, 1)]


def task_order(seed: int) -> str:
    return "ABACBDCA" if seed not in SEEDS or SEEDS.index(seed) % 2 == 0 else "BABDACDB"
