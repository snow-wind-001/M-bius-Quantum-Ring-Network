"""Fresh, nonoverlapping E31b game stream after observing E31a."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.arc_growth_games import (
    PANEL as OLD_PANEL, RAW, ROOT, SEEDS as OLD_SEEDS, WITNESS, certificate,
    digest, games, load, play, stream, symbols,
)

PLAN = ROOT / 'analysis/arc_growth_trim_plan.md'
DEST = RAW.with_name('arc_growth_trim_games.json')
SEEDS = range(31501, 31549)
PANEL = 3150009


def get(seed: int) -> tuple:
    if seed != PANEL:
        return stream(seed)
    rng = np.random.default_rng(PANEL)
    history = games(rng, 1536)
    x = symbols(history[:, :72].astype(int))
    q = rng.integers(24, size=len(x))
    p = np.arange(72)
    addr = 24 * (p // 24) + (q[:, None] + p) % 24
    target = x[np.arange(len(q))[:, None], addr] > 0
    return history, q, p, target, rng.standard_normal((len(q), 3, 22))


def hashes() -> dict:
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in (PLAN, Path(__file__), RAW)}


def read() -> dict:
    load()
    data = json.loads(DEST.read_bytes())
    assert data['sources'] == hashes()
    return data


def main() -> None:
    start = perf_counter()
    old = load()
    seen, data = set(), {}
    for seed in [OLD_PANEL, *OLD_SEEDS]:
        prior = stream(seed)
        assert old['data'][str(seed)] == digest(prior)
        seen.update(row.tobytes() for row in prior[0])
    assert len(seen) == old['distinct']
    menu = certificate()['menu']
    common = play(np.array(WITNESS), menu)
    for seed in [PANEL, *SEEDS]:
        item = get(seed)
        signs = symbols(item[0][:, :72].astype(int))
        assert not signs.reshape(-1, 3, 12, 2).sum(2).any()
        for row in item[0]:
            key = row.tobytes()
            assert key not in seen and play(row, menu) == common
            seen.add(key)
        data[str(seed)] = digest(item)
    n = len(seen)-old['distinct']
    result = dict(sources=hashes(), distinct=n, branches=2*n, data=data)
    if DEST.exists():
        previous = read()
        previous.pop('seconds')
        assert result == previous
    else:
        with DEST.open('x') as f:
            json.dump(dict(result, seconds=perf_counter()-start), f, indent=2)
    print('Verified', n, perf_counter()-start)


if __name__ == '__main__':
    main()
