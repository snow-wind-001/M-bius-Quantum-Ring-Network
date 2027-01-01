"""Sealed continuous E32 stream. Hidden programs are evaluator-only metadata."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.arc_growth_games import (
    ROOT, WITNESS, certificate, digest, games, play, symbols,
)
from experiments.arc_growth_trim_games import PANEL as PREVIOUS, SEEDS as PRIOR, get
from experiments.arc_growth_games import PANEL as FIRST, SEEDS as EARLY, stream

PLAN = ROOT / 'analysis/loom_growth_plan.md'
DEST = ROOT / 'analysis/results/loom_growth_games.json'
SEEDS = range(32401, 32449)
PANEL = 3240009
HIDDEN = 'A0 B1 C2 B0 A1 A0 C1 - B2 C2 A3 A2 C3 B1 C0 B3'.split()
RETURN = [5, 9, 13]
NOVEL = [3, 4, 6, 8, 11, 12, 14, 15]
FRESH = [0, 1, 2, 10]


def generate(seed: int) -> tuple:
    """Moves, late cue, hidden programs, durations, answer signs and physical noise."""
    rng = np.random.default_rng(seed)
    size = 1536 if seed == PANEL else 1024
    move = games(rng, size)
    x = symbols(move[:, :72].astype(int))
    cue = rng.integers(24, size=size)
    if seed == PANEL:
        program = np.arange(72)
        lengths = np.zeros(0, dtype=int)
        addr = (cue[:, None] + program) % 24 + 24*(program//24)
        answer = x[np.arange(size)[:, None], addr] > 0
    else:
        band = rng.permutation(3)
        offset = rng.permutation(24)[:4]
        program = np.array([-1 if k == '-' else
                            24*band['ABC'.index(k[0])] + offset[int(k[1])] for k in HIDDEN])
        a = rng.integers(48, 81, size=8)
        lengths = rng.permutation(np.r_[a, 128-a])
        p = np.repeat(program, lengths)
        answer = x[np.arange(size), 24*(p//24) + (p+cue) % 24] > 0
        answer[p < 0] = rng.integers(2, size=(p < 0).sum())
    return move, cue, program, lengths, answer, rng.standard_normal((size, 3, 22))


def hashes() -> dict:
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in (
        PLAN, Path(__file__), ROOT / 'mqr/go.py', ROOT / 'analysis/reef_memory_check.py',
        ROOT / 'experiments/tidal_orth_games.py', ROOT / 'experiments/arc_growth_games.py',
        ROOT / 'experiments/arc_growth_trim_games.py')}


def load() -> dict:
    data = json.loads(DEST.read_bytes())
    assert data['sources'] == hashes()
    return data


def checked(seed: int, record: dict) -> tuple:
    data = generate(seed)
    assert digest(data) == record['data'][str(seed)]
    return data


def main() -> None:
    start = perf_counter()
    seen, data = set(), {}
    for draw, seeds in ((stream, [FIRST, *EARLY]), (get, [PREVIOUS, *PRIOR])):
        for seed in seeds:
            seen.update(row.tobytes() for row in draw(seed)[0])
    n_before = len(seen)
    assert n_before == 76800
    menu = certificate()['menu']
    fixed = play(np.array(WITNESS), menu)
    for seed in [PANEL, *SEEDS]:
        batch = generate(seed)
        assert not symbols(batch[0][:, :72].astype(int)).reshape(-1, 3, 12, 2).sum(2).any()
        for row in batch[0]:
            key = row.tobytes()
            assert key not in seen and play(row, menu) == fixed
            seen.add(key)
        data[str(seed)] = digest(batch)
        if seed % 10 == 0:
            print(seed, len(seen)-n_before, round(perf_counter()-start, 2), flush=True)
    n = len(seen)-n_before
    result = dict(sources=hashes(), distinct=n, branches=2*n, data=data, menu=menu)
    if DEST.exists():
        old = load()
        old.pop('seconds')
        assert old == result
    else:
        with DEST.open('x') as f:
            json.dump(dict(result, seconds=perf_counter()-start), f, indent=2)
    print('Verified', n, perf_counter()-start)


if __name__ == '__main__':
    main()
