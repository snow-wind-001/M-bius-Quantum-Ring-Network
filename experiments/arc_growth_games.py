"""Reproducible 10x10 late-query games, with independent color-balanced segments."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from analysis.reef_memory_check import WITNESS, certificate
from experiments.tidal_orth_games import play, symbols

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'analysis/arc_growth_plan.md'
RAW = ROOT / 'analysis/results/arc_growth_games.json'
SEEDS = range(31401, 31449)
PANEL = 3140009
LESSONS = ('A0', 'A1', 'B1', '-', 'C1', 'C0', 'A0', 'B0', 'B2', '-', 'C2', 'A2')


def games(rng: np.random.Generator, size: int) -> np.ndarray:
    """[size,96] legal plies. Independent six-of-twelve signs per color and segment."""
    rows = np.tile(np.array(WITNESS, dtype=np.uint8), (size, 1))
    for color in range(2):
        base = rows[:, color:72:2]
        positive = symbols(base[0].astype(int)) > 0
        mask = rng.permuted(np.tile(np.arange(12) < 6, (size, 3, 1)), axis=2)
        plus = rng.permuted(base[:, positive], axis=1)
        minus = rng.permuted(base[:, ~positive], axis=1)
        base[mask.reshape(size, 36)] = plus.ravel()
        base[~mask.reshape(size, 36)] = minus.ravel()
    return rows


def stream(seed: int) -> tuple:
    """[game,96] moves, query, true program, target, standardized physical error."""
    rng = np.random.default_rng(seed)
    size = 1536 if seed == PANEL else len(LESSONS) * 64
    if seed == PANEL:
        programs = np.arange(72)
    else:
        bands = np.r_[0, rng.permutation([1, 2])]
        offsets = rng.permutation(24)[:3]
        programs = np.array([-1 if item == '-' else
                             24 * bands['ABC'.index(item[0])] + offsets[int(item[1])]
                             for item in LESSONS])
    histories = games(rng, size)
    x = symbols(histories[:, :72].astype(int))
    query = rng.integers(24, size=size)
    if seed == PANEL:
        p = programs[None, :]
        target = x[np.arange(size)[:, None], 24 * (p // 24) + (query[:, None] + p) % 24] > 0
    else:
        p = np.repeat(programs, 64)
        target = x[np.arange(size), 24 * (p // 24) + (query + p) % 24] > 0
        target[p < 0] = rng.integers(2, size=(p < 0).sum())
    noise = rng.standard_normal((size, 3, 22))
    return histories, query, programs, target, noise


def digest(data: tuple) -> str:
    """Fingerprint all inputs, including hidden objectives and perturbations."""
    h = sha256()
    for item in data:
        h.update(item.tobytes())
    return h.hexdigest()


def hashes() -> dict:
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in (
        PLAN, Path(__file__), ROOT / 'mqr/go.py', ROOT / 'analysis/reef_memory_check.py',
        ROOT / 'experiments/tidal_orth_games.py')}


def load() -> dict:
    """Require recorded environment verification before running students."""
    data = json.loads(RAW.read_bytes())
    assert data['sources'] == hashes()
    return data


def main() -> None:
    start = perf_counter()
    menu = certificate()['menu']
    common = play(np.asarray(WITNESS), menu)
    seen, traces = set(), {}
    for seed in [PANEL, *SEEDS]:
        data = stream(seed)
        signs = symbols(data[0][:, :72].astype(int))
        assert not signs.reshape(-1, 3, 12, 2).sum(2).any()
        for row in data[0]:
            key = row.tobytes()
            assert key not in seen and play(row, menu) == common
            seen.add(key)
        traces[seed] = digest(data)
        if seed % 10 == 0:
            print(seed, len(seen), round(perf_counter() - start, 2), flush=True)
    result = dict(sources=hashes(), distinct=len(seen), branches=len(seen)*2, legal=menu,
                  board=repr(common), data={str(k): v for k, v in traces.items()})
    if RAW.exists():
        old = load()
        old.pop('seconds')
        assert old == result
    else:
        with RAW.open('x') as f:
            json.dump(dict(result, seconds=perf_counter()-start), f, indent=2)
    print('Verified', len(seen), 'prefixes', perf_counter() - start)


if __name__ == '__main__':
    main()
