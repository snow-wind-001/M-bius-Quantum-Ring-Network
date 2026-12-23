"""Go21 role queries with held-out semantics and matched cross-address event swaps."""

from __future__ import annotations

import hashlib
import random
from collections import Counter

import torch

from mqr.go import GoBoard
from mqr.go_agent import GoVectorEncoder
from mqr.studies.go17_history import POINT_BAND, POINTS, Batch, band
from mqr.studies.go19_roles import CELLS, WIDTH, legend, role_facts
from mqr.studies.go20_stream import MONITOR, SEALED, TASKS, TRAIN, context

DEV = 10099
SEEDS = tuple(10101 + 2 * i for i in range(16))


def task_order(seed: int) -> str:
    """Each rule returns once, with C and D appearing first equally often."""
    return "BACDBCDA" if seed in SEEDS and SEEDS.index(seed) % 2 else "ABDCACDB"


def _event_order(row: list[int]) -> int:
    events = legend(row)[:2]
    first = next(band(p) for p in row[4:] if p < 100 and band(p) in events)
    return events.index(first)


def _query(r: int, t: int, q: int, order: int) -> int:
    if not r:
        return q
    return 1 - q if t else order


def answer(row: list[int]) -> int | None:
    """Binary action for a public legend and ten moves, including live games with passes."""
    facts = role_facts(row)
    if facts is None:
        return None
    r, t = context(row)
    selected = _query(r, t, facts[2], _event_order(row))
    return facts[selected] ^ facts[3]


def trainable(row: list[int]) -> bool:
    """Allow arena feedback only on complete histories in the teaching split."""
    if legend(row) not in TRAIN:
        return False
    facts = role_facts(row)
    return facts is not None and (facts[2] ^ facts[3]) == _event_order(row)


def reveal(rows: torch.Tensor) -> Batch:
    """Flatten [...,14] teaching histories and return their binary labels."""
    moves = rows.reshape(-1, WIDTH)
    labels = [answer(row) for row in moves.tolist()]
    if None in labels:
        raise ValueError("All four roles must occur before teacher feedback")
    return Batch(moves, torch.tensor(labels, dtype=torch.uint8, device=moves.device))


def swap_order(rows: torch.Tensor) -> torch.Tensor:
    """Intervene on synthetic [...,14] histories without reordering the scored examples."""
    if rows.shape[-1] != WIDTH:
        raise ValueError("Expected 14-move Go21 histories")
    moves = rows.reshape(-1, WIDTH)
    regions = POINT_BAND.to(rows.device)[moves[:, [0, 1, 4]].long()]
    first = 4 + (regions[:, 2:] != regions[:, :2]).all(1).long()
    indices = torch.arange(len(moves), device=rows.device)
    swapped = moves.clone()
    swapped[indices, first] = moves[indices, first + 2]
    swapped[indices, first + 2] = moves[indices, first]
    return swapped.reshape_as(rows)


def _layout(board: GoBoard) -> str:
    return hashlib.sha256(bytes(s + 1 for s in board.board)).hexdigest()


class _Families:
    """Draw a separate legal diagram per quartet and keep all splits disjoint."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed + 210_019)
        self.used: set[str] = set()
        self.manifest: dict[str, list[str]] = {}

    def quartet(self, mapping: tuple, name: str, split: str, q: int, z: int, offset: int) -> torch.Tensor:
        r, t = TASKS[name]
        order = q ^ z ^ int(mapping in SEALED)
        selected = _query(r, t, q, order)
        while True:
            points = [[self.rng.choice(half) for half in POINTS[m]] for m in mapping]
            available = set(range(100)) - {p for pair in points for p in pair}
            header = []
            for role, m in enumerate(mapping):
                choices = [p for p in sorted(available) if band(p) == m and (role != 2 or p // 50 == r)]
                header.append(self.rng.choice(choices))
            available.difference_update(header)
            last = self.rng.choice([p for p in sorted(available) if p // 50 == t])
            tail = [self.rng.choice(sorted(available - {last})), last]
            # Both event first visits use the same colour. Their second visit order
            # is sampled independently, so later positions never reveal the swap.
            second = self.rng.randrange(2)
            roles = (order, 3, 1 - order, 2, second, 3, 1 - second, 2)
            if offset:
                roles = (3, order, 2, 1 - order, 3, second, 2, 1 - second)
            rows = []
            for relevant, irrelevant in CELLS:
                bits = [irrelevant, irrelevant, q, z]
                bits[selected] = relevant
                body = [points[k][bits[k] ^ int(i >= 4)] for i, k in enumerate(roles)]
                rows.append(header + body + tail)
            # For this diagram every variant permutes placements within the same
            # colour. A capture-free result leaves all groups with a liberty, so
            # any prefix also has a liberty or a vacant neighbour from its group.
            # The independent audit replays all four permutations and C swaps.
            board = GoBoard(10)
            try:
                for move in rows[0]:
                    board.play(move)
            except ValueError:
                continue
            sig = _layout(board)
            if board.board.count(0) == 86 and sig not in self.used:
                self.used.add(sig)
                self.manifest.setdefault(split, []).append(sig)
                return torch.tensor(rows, dtype=torch.uint8)

    def family(self, maps: tuple, name: str, split: str, *, diagonal: bool = False) -> torch.Tensor:
        mapping = self.rng.choice(maps)
        offset = self.rng.randrange(2)
        cells = ((0, 0), (1, 1)) * 2 if diagonal else CELLS
        return torch.stack([self.quartet(mapping, name, split, q, z, offset) for q, z in cells])


def make_data(seed: int) -> tuple[dict, dict, list, dict]:
    """Build 32 prior windows, eight phases of four windows, sealed panels and eight game starts."""
    factory = _Families(seed)
    prior = [factory.family(TRAIN, "AB"[w % 2], "prior", diagonal=w < 16) for w in range(32)]
    stream, panels = [], []
    for name in task_order(seed):
        stream.append(torch.stack([factory.family(TRAIN, name, "stream") for _ in range(4)]))
        panels.append(
            {
                key: factory.family(MONITOR, task, "monitor")
                for key, task in (("first", name), ("confirm", name), ("old_a", "A"), ("old_b", "B"))
            }
        )
    qualify = [torch.stack([factory.family(MONITOR, name, "qualify") for name in "AB"]) for _ in range(2)]
    formal = {
        name: torch.stack([factory.family((mapping,), name, "formal") for mapping in SEALED])
        for name in TASKS
    }
    starts = []
    for i in range(8):
        maps = TRAIN if i % 4 < 2 else SEALED
        index = i // 4 * 2 + i % 2
        name = "ABCD"[(index + seed) % 4]
        quartet = factory.quartet(factory.rng.choice(maps), name, "arena", *CELLS[index], factory.rng.randrange(2))
        starts.append(quartet[factory.rng.randrange(4)].tolist())
    data = dict(prior=torch.stack(prior), stream=torch.stack(stream), panels=panels, qualify=qualify)
    return data, formal, starts, factory.manifest


def inspect_history(row: list[int]) -> tuple[tuple, tuple | None]:
    """Independently recover the legend and ((r,t), q, z, order, relevant, irrelevant)."""
    if len(row) != WIDTH:
        raise ValueError("Expected a public legend and ten moves")
    columns = (0, 0, 0, 2, 2, 3, 3, 1, 1, 1)
    mapping = tuple(columns[p % 10] for p in row[:4])
    first = [
        next((i for i in range(4, WIDTH) if row[i] < 100 and columns[row[i] % 10] == m), None)
        for m in mapping
    ]
    if None in first:
        return mapping, None
    left, right, q, z = [int(row[i] // 10 >= 5) for i in first]
    order = int(first[1] < first[0])
    key = (row[2] // 10 >= 5, 5 <= row[-1] // 10 < 10)
    selected = {(False, False): q, (False, True): q, (True, False): order, (True, True): 1 - q}[key]
    return mapping, (key, q, z, order, (left, right)[selected], (right, left)[selected])


def truth(row: list[int]) -> int | None:
    """Independent action referee for a complete public window or a live window with passes."""
    _, facts = inspect_history(row)
    if facts is None:
        return None
    return int(facts[4] != facts[2])


def verify_data(seed: int, data: dict, formal: dict, starts: list) -> dict:
    """Replay all positions and verify role, semantic, quartet and cross-order splits."""
    encoder = GoVectorEncoder(10, 306, projection_mode="identity")
    seen: set[str] = set()
    counts = Counter()
    semantic = {0: set(), 1: set()}

    def replay(row):
        board = GoBoard(10)
        for move in row:
            board.play(move)
        assert board.board.count(0) == 86
        return (
            _layout(board),
            board.position_key(),
            tuple(board.legal_moves()),
            encoder.exact_features(board).numpy().tobytes(),
        )

    def audit(family, name, maps, *, diagonal=False):
        assert family.shape == (4, 4, WIDTH)
        held = int(maps == SEALED)
        offsets = set()
        for j, quartet in enumerate(family.tolist()):
            baseline = None
            for i, row in enumerate(quartet):
                mapping, (key, q, z, order, a, u) = inspect_history(row)
                assert mapping in maps and key == TASKS[name]
                assert (q, z) == ((j % 2, j % 2) if diagonal else CELLS[j])
                assert (q ^ z ^ order) == held and (a, u) == CELLS[i]
                visits = [i for i in range(4, 12) if band(row[i]) in mapping[:2]]
                assert visits in ([4, 6, 8, 10], [5, 7, 9, 11])
                offsets.add(visits[0])
                assert answer(row) == int(a != z)
                semantic[held].add((q, z, order))
                observation = replay(row)
                if baseline is None:
                    baseline = observation
                    assert observation[0] not in seen
                    seen.add(observation[0])
                assert observation == baseline
                assert row[:4] == quartet[0][:4] and row[-2:] == quartet[0][-2:]
                if held and name == "C":
                    altered = swap_order(torch.tensor(row)).tolist()
                    assert replay(altered) == observation
                    assert all(
                        [p for p in row[4:] if band(p) == m] == [p for p in altered[4:] if band(p) == m]
                        for m in mapping
                    )
                    assert truth(altered) == answer(altered) == int(u != z)
                    counts["order_pairs"] += 1
                    counts["order_flip_pairs"] += int(a != u)
            counts["checked_quartets"] += 1
        assert len(offsets) == 1
        counts[f"first_event_move_{offsets.pop() + 1}"] += 1

    assert data["prior"].shape == (32, 4, 4, WIDTH)
    assert data["stream"].shape == (8, 4, 4, 4, WIDTH)
    assert len(data["qualify"]) == 2 and len(data["panels"]) == 8
    for w, family in enumerate(data["prior"]):
        audit(family, "AB"[w % 2], TRAIN, diagonal=w < 16)
    for stage, name in enumerate(task_order(seed)):
        for family in data["stream"][stage]:
            audit(family, name, TRAIN)
        for key, task in (("first", name), ("confirm", name), ("old_a", "A"), ("old_b", "B")):
            audit(data["panels"][stage][key], task, MONITOR)
    for panel in data["qualify"]:
        for i, name in enumerate("AB"):
            audit(panel[i], name, MONITOR)
    for name in TASKS:
        assert formal[name].shape == (8, 4, 4, WIDTH)
        for i, family in enumerate(formal[name]):
            audit(family, name, SEALED)
            assert all(legend(row) == SEALED[i] for row in family.reshape(-1, WIDTH).tolist())
    assert len(starts) == 8
    for i, row in enumerate(starts):
        mapping, (_, q, z, order, a, _) = inspect_history(row)
        held = int(i % 4 >= 2)
        assert mapping in (SEALED if held else TRAIN)
        assert (q ^ z ^ order) == held and answer(row) == int(a != z)
        assert trainable(row) == (held == 0)
        sig = replay(row)[0]
        assert sig not in seen
        seen.add(sig)
    assert len(semantic[0]) == len(semantic[1]) == 4 and semantic[0].isdisjoint(semantic[1])
    assert counts["first_event_move_5"] > 0 and counts["first_event_move_6"] > 0
    return dict(
        counts,
        mapped_layouts=len(seen),
        openings=len(starts),
        train_semantics=sorted(semantic[0]),
        sealed_semantics=sorted(semantic[1]),
    )
