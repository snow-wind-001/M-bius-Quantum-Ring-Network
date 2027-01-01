"""Generate E29 unknown-delay Go histories, then run all memory controls."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from mqr.go import GoBoard
from mqr.studies.reef_memory import BACKENDS, Dense, Packed, SHAPES, Student, WINDOW, actions, predict

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'analysis/results/reef_memory.json'
SEEDS = range(29701, 29733)
PANEL = 2048
ORDER = (0, 1, 0, 2, 3, 1, 4, 5, 3)
PER_STUDENT = len(ORDER) * 16


def inputs() -> dict:
    """Freeze the plan, rule implementation, student and primary runner."""
    return {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in (
        'analysis/reef_memory_plan.md', 'experiments/reef_memory.py', 'mqr/go.py',
        'mqr/studies/reef_memory.py', 'mqr/studies/dune_agent.py')}


def pick(board: GoBoard, rng: random.Random, n: int) -> list[int]:
    """Sample uniformly from non-pass legal moves, independent of the query."""
    empty = [p for p, v in enumerate(board.board) if not v]
    result = []
    while empty and len(result) < n:
        j = rng.randrange(len(empty))
        p = empty[j]
        empty[j] = empty[-1]
        empty.pop()
        if board.is_legal(p):
            result.append(p)
    return result


def draw(rng: random.Random) -> tuple[str, int]:
    """Record the prefix, delayed question and both possible terminated continuations."""
    dropped = 0
    while True:
        board = GoBoard(10)
        for _ in range(WINDOW):
            stone = pick(board, rng, 1)
            if not stone:
                break
            board.play(stone[0])
        pair = pick(board, rng, 2)
        if len(board.move_history) == WINDOW and len(pair) == 2:
            break
        dropped += 1
    lag = rng.randrange(1, WINDOW + 1)
    for p in pair:
        end = board.copy()
        end.play(p)
        end.play(end.pass_action)
        end.play(end.pass_action)
        assert end.game_over and end.move_history[-3] == p
    return bytes(board.move_history + pair + [lag]).hex(), dropped


def transform(point: int, operation: int) -> int:
    """Evaluator uses coordinates only, without the student's group tables."""
    r, c = divmod(point, 10)
    if operation >= 4:
        c = 9 - c
    for _ in range(operation % 4):
        r, c = c, 9 - r
    return 10 * r + c


def teacher(point: int, pair: tuple[int, int], operation: int) -> int:
    """Return 0 or 1 before comparing it to the selected move."""
    r, c = divmod(transform(point, operation), 10)

    def key(v: int) -> tuple:
        return (r - v // 10) ** 2 + (c - v % 10) ** 2, v

    return int(key(pair[1]) < key(pair[0]))


def curriculum(seed: int) -> list[list[int]]:
    """Generate six distinct operations and one hidden change of calibration."""
    rng = random.Random(seed)
    cues = rng.sample(range(8), 6)
    regular, exception = rng.sample(range(8), 2)
    targets = [transform(transform(12, exception if i == 3 else regular), cue)
               for i, cue in enumerate(cues)]
    return [[cues[i], next(g for g in range(8) if transform(12, g) == targets[i])]
            for i in ORDER]


def sample() -> tuple[list[str], int]:
    """The test panel and each student have distinct random number streams."""
    records, failures = [], 0
    for stream in [29700017, *SEEDS]:
        rng = random.Random(stream if stream == 29700017 else stream + 29700000)
        for _ in range(PANEL if stream == 29700017 else PER_STUDENT):
            game, failed = draw(rng)
            records.append(game)
            failures += failed
    return records, failures


def unpack(records: list[str]) -> tuple:
    """Only the external evaluator uses the original selected coordinates or labels."""
    x = np.frombuffer(bytes.fromhex(''.join(records)), np.uint8).reshape(-1, WINDOW + 3)
    prefix = x[:, :WINDOW]
    pairs, lags = x[:, WINDOW:WINDOW + 2], x[:, -1]
    truth = prefix[np.arange(len(x)), WINDOW - lags]
    labels = np.array([[teacher(int(p), (int(a), int(b)), k) for k in range(8)]
                       for p, (a, b) in zip(truth, pairs)], dtype=bool)
    return prefix, pairs, lags, truth, labels


def observe(mode: str, budget: int, games: list[list[int]], prefix: np.ndarray,
            lags: np.ndarray) -> tuple[np.ndarray, dict]:
    """Write all states before revealing any lag. Return post-query beliefs and costs."""
    n = len(games)
    if mode in BACKENDS[:3]:
        bank = Packed(mode, budget)
        states = []
        for history in games:
            bank.data = bytes(budget)
            for p in history:
                bank.push(p)
            states.append(bank.data)
        assert all(len(b) == budget for b in states)
        codes = []
        for data, lag in zip(states, lags):
            bank.data = data
            codes.append(bank.read(int(lag)))
        return bank.probabilities(np.asarray(codes)), dict(capacity=bank.capacity,
                                                          radix=bank.radix)
    cloud = Dense(mode, budget)
    state = cloud.encode(prefix)
    assert state.nbytes == n * budget
    return cloud.probabilities(state, lags), dict(static=cloud.static_bytes(),
                                                 orthogonality=cloud.error)


def teach(seed: int, prob: np.ndarray, pairs: np.ndarray, labels: np.ndarray,
          transfer: bool) -> dict:
    """Preserve each pre-update choice and its post-receipt program."""
    s = Student(transfer)
    blocks, offset, protected = [], 0, {}
    for frame, target in curriculum(seed):
        s.begin(frame)
        trace, choices = [s.program()], []
        for _ in range(16):
            action, buy = s.offer(prob[offset], pairs[offset])
            assert buy == (frame not in protected)
            choices.append(action)
            s.settle(bool(labels[offset, target] == action) if buy else None)
            if buy:
                trace.append(s.program())
            offset += 1
        s.finish()
        protected.setdefault(frame, trace[-1])
        assert all(s.bank[k] == v for k, v in protected.items())
        blocks.append(dict(frame=frame, target=target, trace=trace, acts=choices))
    assert offset == len(prob) == PER_STUDENT and s.paid == 96
    return dict(ledger=blocks, paid=s.paid, shared=s.shared.tolist())


def run(records: list[str]) -> tuple[dict, dict]:
    """Score test panels only outside the student. Reuse identical activations across priors."""
    prefix, pairs, lags, truth, labels = unpack(records)
    assert len(prefix) == PANEL + PER_STUDENT * len(SEEDS)
    games = prefix.tolist()
    data, elapsed = {}, {}
    for budget in SHAPES:
        previous = None
        for mode in BACKENDS:
            name = f'{mode}{budget}'
            start = perf_counter()
            posterior, info = observe(mode, budget, games, prefix, lags)
            prob = predict(posterior, pairs)
            read_time = perf_counter() - start
            if mode == 'ring':
                previous = posterior
            if mode == 'queue':
                assert np.array_equal(posterior, previous)
            choice = actions(prob[:PANEL], pairs[:PANEL])
            ref = labels[:PANEL]
            # Grid indexed by actual program, then student's program.
            grid = (ref[:, :, None] == choice[:, None, :]).sum(0)
            recall = (posterior[:PANEL].argmax(1) == truth[:PANEL])
            hit = choice == ref
            slices = {}
            for k in (0, 32, 64):
                selected = (lags[:PANEL] > k) & (lags[:PANEL] <= k + 32)
                slices[str(k + 1)] = [int(selected.sum()), int(recall[selected].sum()),
                                      int(hit[selected].sum())]
            streams = {}
            start = perf_counter()
            for j, seed in enumerate(SEEDS):
                s = slice(PANEL + j * PER_STUDENT, PANEL + (j + 1) * PER_STUDENT)
                streams[str(seed)] = {key: teach(seed, prob[s], pairs[s], labels[s], share)
                                      for key, share in (('warm', True), ('cold', False))}
            elapsed[name] = [read_time, perf_counter() - start]
            data[name] = dict(info=info, grid=grid.tolist(), slices=slices, streams=streams,
                              choice_digest=sha256(actions(prob, pairs).tobytes()).hexdigest())
            if mode == 'queue':
                assert data[name] == data[f'ring{budget}']
            print(name, 'oracle', round(hit.mean(), 4), 'point', round(recall.mean(), 4),
                  'seconds', [round(v, 3) for v in elapsed[name]], flush=True)
    return data, elapsed


def main() -> None:
    lock = inputs()
    old = json.loads(RAW.read_bytes()) if RAW.exists() else None
    if old:
        assert old['inputs'] == lock
    records, dropped = sample()
    if old:
        assert old['records'] == records and old['dropped'] == dropped
    print('accepted', len(records), 'excluded', dropped, flush=True)
    data, elapsed = run(records)
    assert lock == inputs()
    if old:
        assert data == old['arms']
        print('All scores, trajectories and posterior records reproduced')
        return
    RAW.write_text(json.dumps(dict(inputs=lock, records=records, dropped=dropped,
                                   arms=data, seconds=elapsed), allow_nan=False,
                              separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()

