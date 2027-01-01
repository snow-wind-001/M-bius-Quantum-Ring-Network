"""Generate and replay legal same-board prefixes before any E30 decoder training."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from analysis.reef_memory_check import WITNESS, certificate
from mqr.go import GoBoard
from mqr.studies.tidal_orth import BLOCK, LENGTH, SLOTS, TOTAL

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'analysis/tidal_orth_plan.md'
RAW = ROOT / 'analysis/results/tidal_orth_games.json'
SEEDS = range(30701, 30733)
PANEL = 768
STEPS = BLOCK * SLOTS
PAIR = (50, 78)


def symbols(points: np.ndarray) -> np.ndarray:
    """Encode +1 iff closer to 78. Ties choose 50."""
    def dist(p: int) -> np.ndarray:
        return (points // 10 - p // 10) ** 2 + (points % 10 - p % 10) ** 2
    return 2 * (dist(78) < dist(50)).astype(np.int8) - 1


def play(pre: np.ndarray, menu: list[int]) -> tuple:
    """End both possible trajectories by double pass. Return the common decision state."""
    b = GoBoard(10)
    for stone in pre:
        b.play(int(stone))
    assert b.legal_moves(include_pass=False) == menu
    for m in PAIR:
        end = b.copy()
        end.play(m)
        end.play(end.pass_action)
        end.play(end.pass_action)
        assert end.game_over and len(end.move_history) == TOTAL + 3
    return b.position_key()


def games(rng: np.random.Generator, n: int) -> np.ndarray:
    """Independent color-preserving shuffles. Suffix and query positions are disjoint."""
    rows = np.tile(np.asarray(WITNESS, dtype=np.uint8), (n, 1))
    for c in (0, 1):
        rows[:, c:LENGTH:2] = rng.permuted(rows[:, c:LENGTH:2], axis=1)
    return rows


def student(seed: int) -> dict:
    """Teacher metadata, distinct prefixes, and post-read queries, grouped by lesson."""
    rng = np.random.default_rng(seed)
    shift = int(rng.integers(LENGTH))
    sequence = rng.permutation(SLOTS)
    queries = 6 * sequence[:, None] + rng.integers(6, size=(SLOTS, BLOCK))
    prefix = games(rng, STEPS)
    return dict(shift=shift, sequence=sequence.tolist(), queries=queries.ravel().tolist(),
                history=prefix[:, :LENGTH].tobytes().hex())


def decode(history: str) -> np.ndarray:
    """Reconstruct full games using the publicly fixed suffix."""
    p = np.frombuffer(bytes.fromhex(history), dtype=np.uint8).reshape(-1, LENGTH)
    return np.column_stack([p, np.tile(WITNESS[LENGTH:], (len(p), 1))])


def load() -> dict:
    """Load records only if the plan and simulator are unchanged."""
    data = json.loads(RAW.read_bytes())
    assert data['plan'] == sha256(PLAN.read_bytes()).hexdigest()
    assert data['simulator'] == sha256(Path(__file__).read_bytes()).hexdigest()
    assert data['rules'] == sha256((ROOT / 'mqr/go.py').read_bytes()).hexdigest()
    return data


def main() -> None:
    start = perf_counter()
    menu = certificate()['menu']
    common = play(np.asarray(WITNESS), menu)
    panel = games(np.random.default_rng(3070009), PANEL)
    streams = {str(s): student(s) for s in SEEDS}
    seen = set()
    for game in [panel] + [decode(rec['history']) for rec in streams.values()]:
        signs = symbols(game[:, :LENGTH].astype(int))
        assert np.all(signs[:, ::2].sum(1) == 0) and np.all(signs[:, 1::2].sum(1) == 0)
        for row in game:
            key = row[:LENGTH].astype('u1').tobytes()
            assert key not in seen and play(row, menu) == common
            seen.add(key)
    data = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),
                simulator=sha256(Path(__file__).read_bytes()).hexdigest(),
                rules=sha256((ROOT / 'mqr/go.py').read_bytes()).hexdigest(), common=repr(common),
                distinct=len(seen), suffix=list(WITNESS[LENGTH:]), legal=menu,
                panel=panel[:, :LENGTH].tobytes().hex(), streams=streams)
    if RAW.exists():
        old = load()
        old.pop('seconds')
        assert old == data
    else:
        with RAW.open('x') as f:
            json.dump(dict(data, seconds=perf_counter() - start), f, separators=(',', ':'))
    print('Verified', len(seen), 'distinct prefixes and two continuations each', perf_counter()-start)


if __name__ == '__main__':
    main()
