"""E17. Causal imitation on anonymised JGDB game prefixes. CPU only.

Download the official archive into .external first. This script never unpacks
archive paths, emits player metadata, or uses a game more than once per arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mqr.go import GoBoard


ARCHIVE = Path(".external/sail_go.tar.gz")
RESULT = Path("analysis/results/sail_go.json")
SOURCE = "https://pjreddie.com/projects/jgdb/"
ARCHIVE_DIGEST = "0e16a88b094d74fb86472a4169355fd28e385072ca2b43ff2cd5e2ae3b56fce1"
STUDENTS = 32
LENGTHS = (32, 72, 120)
TEACH, CHECK = 64, 32
WINDOW = 16
SIZE = 19
POINTS = SIZE**2
SEED = 17031
GRID = np.arange(POINTS).reshape(SIZE, SIZE)
SYMMETRIES = np.stack([np.rot90(grid, k).ravel()
                       for grid in (GRID, GRID.T) for k in range(4)])
ROW, COL = np.divmod(GRID.ravel(), SIZE)
D2 = (ROW[:, None] - ROW)**2 + (COL[:, None] - COL)**2
EDGE = np.minimum.reduce((ROW, COL, SIZE - 1 - ROW, SIZE - 1 - COL))
NEAR = (D2 == 1).astype(float)
DIAGONAL = (D2 == 2).astype(float)


def parse_prefix(data: bytes, length: int) -> tuple[int, ...]:
    """Parse a JGDB main-line prefix plus one label, ignoring results and future moves."""
    header, _, nodes = data.strip().partition(b";B[")
    if not header.startswith(b"(;") or b";" in header[2:] or not nodes:
        raise ValueError("missing_black_start")
    compact = re.sub(rb"\s+", b"", header)
    size = re.search(rb"SZ\[(.*?)\]", compact)
    if size and size[1] != b"19":
        raise ValueError("size")
    if re.search(rb"(?:AB|AW|AE|HA|PL)\[", compact):
        raise ValueError("setup")
    nodes = re.sub(rb"\s+", b"", b";B[" + nodes)
    moves = []
    for n in range(length + 1):
        offset = 6 * n
        token = nodes[offset:offset + 6]
        if len(token) < 6 or token[:3] != (b";W[" if n % 2 else b";B[") or token[5] != 93:
            raise ValueError("short_pass_or_nonstandard")
        x, y = token[3] - 97, token[4] - 97
        if not (0 <= x < SIZE and 0 <= y < SIZE):
            raise ValueError("coordinate")
        moves.append(x + SIZE * y)
    return tuple(moves)


def canonical_start(moves: tuple[int, ...]) -> bytes:
    """Prevent duplicate openings, including rotations and reflections."""
    if len(moves) < 24:
        raise ValueError("short opening")
    return min(row.tobytes() for row in SYMMETRIES[:, moves[:24]].astype("<u2"))


def replay(moves: tuple[int, ...]) -> GoBoard:
    """Only the observed prefix is played. No future or game result is consulted."""
    board = GoBoard(SIZE)
    for point in moves:
        board.play(point)
    return board


def draw_games(archive: Path) -> tuple[dict, Counter]:
    """Assign split-local shuffled quotas before reading records. Never extract to disk."""
    rng = np.random.default_rng(SEED)
    quota = {}
    for split, count in (("train", TEACH), ("val", CHECK)):
        slots = [(student, phase, split, i)
                 for student in range(STUDENTS) for phase in range(len(LENGTHS))
                 for i in range(count)]
        rng.shuffle(slots)
        quota[split] = slots
    seen, games, counts = set(), {}, Counter()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            tar.members.clear()
            if not member.isfile() or member.size > 100_000:
                continue
            match = re.fullmatch(r"jgdb/sgf/(train|val)/\d+/\d+\.sgf", member.name)
            if not match or not quota[match[1]]:
                continue
            split = match[1]
            key = quota[split][-1]
            counts[split + "_examined"] += 1
            try:
                moves = parse_prefix(tar.extractfile(member).read(), LENGTHS[key[1]])
                opening = canonical_start(moves)
                if opening in seen:
                    raise ValueError("duplicate_opening")
                board = replay(moves[:-1])
                if not board.is_legal(moves[-1]):
                    raise ValueError("illegal_target")
            except ValueError as error:
                counts[split + "_" + str(error).split(":")[0]] += 1
                continue
            seen.add(opening)
            games[quota[split].pop()] = moves
            if not any(quota.values()):
                return games, counts
    raise ValueError("insufficient disjoint JGDB games")


def cyclic_step(state: np.ndarray, write: np.ndarray) -> np.ndarray:
    """Advance [..., 8, channels] by a signed orthogonal shift and add a write."""
    advanced = np.roll(state, 1, axis=-2)
    advanced[..., 0, :] = write - state[..., -1, :]
    return advanced


def ring_features(writes: np.ndarray, length: int, ordered: bool = True) -> np.ndarray:
    """Read [candidates, time, channels] in closed form, identical to cyclic_step."""
    if not 0 <= length <= writes.shape[1]:
        raise ValueError("history outside observed prefix")
    basis = np.zeros((length, 8))
    if length:
        lag = np.arange(length - 1, -1, -1)
        if ordered:
            basis[np.arange(length), lag % 8] = (-1.) ** (lag // 8)
        else:
            # Use equal coefficients in all slots. Norm matches a coherent set of 8 writes.
            basis[:] = 1 / length
    encoding = np.einsum("tl,ntd->nld", basis, writes[:, writes.shape[1] - length:])
    return encoding.reshape(len(writes), -1)


@dataclass(frozen=True)
class Position:
    """One observed board and causal features, with no teacher action."""
    legal: np.ndarray
    board_features: np.ndarray
    writes: np.ndarray

    def encode(self, history: int, ordered: bool = True) -> np.ndarray:
        return np.column_stack((self.board_features, ring_features(self.writes, history, ordered)))


def observe(prefix: tuple[int, ...]) -> Position:
    """Generate legal rows, basic tactical features and last 32 relative writes."""
    board = replay(prefix)
    legal, captures, liberties = [], [], []
    for point, stone in enumerate(board.board):
        if stone:
            continue
        try:
            after, captured, liberty = board._simulate_stone(point)
        except ValueError:
            continue
        if (tuple(after), -board.to_play) in board.position_history:
            continue
        legal.append(point)
        captures.append(captured)
        liberties.append(liberty)
    actions = np.asarray(legal)
    stones = board.to_play * np.asarray(board.board)
    features = np.column_stack((
        np.eye(6)[EDGE[actions].clip(max=5)],
        (NEAR @ (stones == 1))[actions], (NEAR @ (stones == -1))[actions],
        (DIAGONAL @ (stones == 1))[actions], (DIAGONAL @ (stones == -1))[actions],
        np.log1p(captures), np.eye(5)[np.clip(liberties, 1, 5) - 1],
    ))
    distance = D2[np.ix_(actions, prefix[-32:])]
    writes = np.stack((distance == 1, distance == 2, (distance >= 4) & (distance <= 5),
                       np.exp(-distance / 32.)), axis=2)
    return Position(actions, features, writes)


@dataclass(frozen=True)
class Arm:
    history: int = 8
    protect: bool = False
    reset: bool = False
    freeze: bool = False
    precondition: bool = False
    ordered: bool = True


ARMS = {
    "protected": Arm(protect=True), "reset": Arm(reset=True), "plain": Arm(),
    "freeze": Arm(freeze=True), "board": Arm(0, protect=True),
    "last": Arm(1, protect=True), "long": Arm(32, protect=True),
    "bag": Arm(8, protect=True, ordered=False),
    "knowledge": Arm(protect=True, precondition=True),
}


def project(step: np.ndarray, normals: np.ndarray, experience: np.ndarray | None) -> np.ndarray:
    """Optional rank-one historical metric followed by exact pairwise projection."""
    if experience is not None:
        unit = experience / max(float(np.linalg.norm(experience)), 1e-12)
        step = step + unit * (unit @ step)
    if normals.size:
        step = step - normals.T @ (normals @ step)
    return step


def basis(rows: np.ndarray) -> np.ndarray:
    """Orthonormal row basis for protected gaps, including rank deficiency."""
    if not len(rows):
        return rows
    _, singular, vt = np.linalg.svd(rows, full_matrices=False)
    return vt[singular > 1e-10]


def predict(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Commit all candidate logits before observing the human action."""
    return x @ weight


def score(logits: np.ndarray, target: int) -> tuple[float, ...]:
    """Stable ties use the smaller board coordinate, matching argmax."""
    rank = 1 + int((logits > logits[target]).sum()) + int((logits[:target] == logits[target]).sum())
    nll = np.log(np.exp(logits - logits.max()).sum()) + logits.max() - logits[target]
    return 1 / rank, float(rank == 1), float(rank <= 10), float(nll)


def step_after_label(x: np.ndarray, logits: np.ndarray, target: int, normals: np.ndarray,
                     experience: np.ndarray | None) -> np.ndarray:
    """One projected, clipped softmax score update after a paid next move."""
    p = np.exp(logits - logits.max())
    gradient = x[target] - (p / p.sum()) @ x
    change = project(gradient, normals, experience)
    return 0.35 * change / max(1., np.linalg.norm(change))


def gap_vector(x: np.ndarray, weight: np.ndarray, target: int) -> np.ndarray:
    """Freeze the human move versus its highest-scoring alternative at boundary."""
    z = predict(x, weight)
    z[target] = -np.inf
    return x[target] - x[z.argmax()]


def evaluate(rows: list, weight: np.ndarray) -> np.ndarray:
    return np.mean([score(predict(x, weight), target) for x, target in rows], axis=0)


def simulate(data: list, arm: Arm) -> dict:
    """One independent student. Evaluation never enters adaptation."""
    start = time.perf_counter()
    encoded = [[[(p.encode(arm.history, arm.ordered), int(np.flatnonzero(p.legal == y)[0]))
                 for p, y in rows] for rows in phase] for phase in data]
    width = encoded[0][0][0][0].shape[1]
    weight = np.zeros(width)
    anchors = np.empty((0, width))
    gaps = np.empty(0)
    experience = None
    phases, old, drift, paid = [], [], 0., 0
    max_memory, max_buffer = 0, 0
    a_winners = []
    for phase, (teach, check) in enumerate(encoded):
        if arm.reset:
            weight.fill(0.)
        initial = weight.copy()
        normals = basis(anchors)
        online, steps, path = [], [], []
        frozen = arm.freeze and phase > 0
        active_experience = experience if arm.precondition else None
        max_memory = max(max_memory, normals.nbytes + (weight.nbytes if active_experience is not None else 0))
        for t in range(len(teach) + 1):
            if t % WINDOW == 0:
                path.append(evaluate(check, weight))
                if phase:
                    old.append(evaluate(encoded[0][1], weight))
            if t == len(teach):
                break
            x, target = teach[t]
            logits = predict(x, weight)
            # The label only enters the learner when paid. Frozen scores are evaluator-only.
            online.append(score(logits, target))
            if not frozen:
                paid += 1
                delta = step_after_label(x, logits, target, normals, active_experience)
                weight += delta
                steps.append(float(np.linalg.norm(delta)))
                if anchors.size:
                    drift = max(drift, float(np.max(np.abs(anchors @ weight - gaps))))
        if phase == 0:
            old.append(path[-1])
            a_winners = [int(predict(x, weight).argmax()) for x, _ in teach[:4]]
        if arm.protect and phase < len(encoded) - 1:
            max_buffer = max(max_buffer, sum(x.nbytes + 8 for x, _ in teach[:4]))
            new = np.stack([gap_vector(x, weight, y) for x, y in teach[:4]])
            anchors = np.concatenate((anchors, new))
            gaps = np.concatenate((gaps, new @ weight))
        if arm.precondition:
            experience = weight - initial
        n80 = next((i * WINDOW for i, point in enumerate(path) if point[2] >= .8), TEACH + 1)
        phases.append({"curve": np.asarray(path).tolist(), "online": np.mean(online, 0).tolist(),
                       "n80_capped": n80, "updates": len(steps),
                       "nonzero": sum(d > 1e-12 for d in steps), "path_length": sum(steps)})
    flips = sum(predict(x, weight).argmax() != first
                for (x, _), first in zip(encoded[0][0][:4], a_winners))
    return {"phases": phases, "old_a": np.asarray(old).tolist(), "a_top_changes": int(flips),
            "forget_a": float(old[0][0] - min(x[0] for x in old)), "paid": paid,
            "max_gap_drift": drift, "weight_bytes": weight.nbytes,
            "peak_basis_experience_bytes": max_memory, "peak_anchor_buffer_bytes": max_buffer,
            "seconds": time.perf_counter() - start}



def present_student(games: dict, student: int) -> list:
    stream = []
    for phase in range(len(LENGTHS)):
        block = []
        for split, count in (("train", TEACH), ("val", CHECK)):
            records = (games[student, phase, split, i] for i in range(count))
            block.append([(observe(moves[:-1]), moves[-1]) for moves in records])
        stream.append(block)
    return stream


def summarize(records: list[dict]) -> tuple[dict, dict]:
    """Paired within-stream bootstrap. No inference treating repeated tests as independent."""
    summary, signals = {}, {}
    for name in ARMS:
        data = [row[name] for row in records]
        curves = np.array([[phase["curve"] for phase in d["phases"]] for d in data])
        online = np.array([[phase["online"] for phase in d["phases"]] for d in data])
        n80 = np.array([[phase["n80_capped"] for phase in d["phases"]] for d in data])
        signals[name] = {
            "bc_mrr": curves[:, 1:, :, 0].mean((1, 2)),
            "bc_start_mrr": curves[:, 1:, 0, 0].mean(1),
            "bc_end_mrr": curves[:, 1:, -1, 0].mean(1),
            "bc_live_mrr": online[:, 1:, 0].mean(1),
            "bc_top1": curves[:, 1:, :, 1].mean((1, 2)),
            "bc_top10": curves[:, 1:, :, 2].mean((1, 2)),
            "bc_nll": curves[:, 1:, :, 3].mean((1, 2)),
            "forget_a": np.array([d["forget_a"] for d in data]),
        }
        summary[name] = {
            **{key: float(x.mean()) for key, x in signals[name].items()},
            "mean_curve": curves.mean(0).tolist(), "mean_online": online.mean(0).tolist(),
            "mean_old_a": np.mean([d["old_a"] for d in data], axis=0).tolist(),
            "n80_reached": (n80 <= TEACH).sum(0).tolist(),
            "n80_capped": n80.mean(0).tolist(),
            "paid_per_student": data[0]["paid"],
            "weight_bytes": data[0]["weight_bytes"],
            "peak_basis_experience_bytes": max(d["peak_basis_experience_bytes"] for d in data),
            "peak_anchor_buffer_bytes": max(d["peak_anchor_buffer_bytes"] for d in data),
            "max_gap_drift": max(d["max_gap_drift"] for d in data),
            "a_top_changes": sum(d["a_top_changes"] for d in data),
            "seconds": sum(d["seconds"] for d in data),
            "updates": sum(p["updates"] for d in data for p in d["phases"]),
            "nonzero": sum(p["nonzero"] for d in data for p in d["phases"]),
            "mean_path_length": sum(p["path_length"] for d in data for p in d["phases"]) / len(data),
        }
    idx = np.random.default_rng(SEED + 1).integers(len(records), size=(10_000, len(records)))
    comparisons = {}
    for control in ARMS:
        if control == "protected":
            continue
        comparison = {}
        for metric, treatment in signals["protected"].items():
            diff = treatment - signals[control][metric]
            ci = np.quantile(diff[idx].mean(1), [.025, .975])
            comparison[metric] = [float(diff.mean()), *ci.tolist()]
        comparisons[control] = comparison
    return summary, comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    start = time.perf_counter()
    digest = hashlib.sha256()
    with args.archive.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != ARCHIVE_DIGEST:
        raise ValueError("unexpected JGDB release or partial download")
    games, counts = draw_games(args.archive)
    if len(games) != STUDENTS * len(LENGTHS) * (TEACH + CHECK):
        raise RuntimeError("split quota mismatch")
    records, actions = [], []
    for student in range(STUDENTS):
        stream = present_student(games, student)
        actions.append([[len(p.legal) for split in stage for p, _ in split] for stage in stream])
        records.append({name: simulate(stream, arm) for name, arm in ARMS.items()})
        print(f"stream {student + 1}/{STUDENTS}", flush=True)
    summary, comparisons = summarize(records)
    payload = {
        "source": SOURCE, "sha256": ARCHIVE_DIGEST,
        "scope": "offline human move imitation, one next black stone per JGDB game",
        "seed": SEED, "students": STUDENTS, "prefix_lengths": LENGTHS,
        "games": len(games), "draw": counts, "labels_per_stage": TEACH,
        "heldout_per_stage": CHECK, "window": WINDOW,
        "mean_candidates_per_phase": np.mean(actions, axis=(0, 2)).tolist(),
        "metrics": ["MRR", "top1", "top10", "nats"],
        "summary": summary, "protected_minus_control_mean_lo_hi": comparisons,
        "streams": records, "cpu_run_wall_seconds": time.perf_counter() - start,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n")
    print(comparisons["reset"]["bc_mrr"])


if __name__ == "__main__":
    main()
