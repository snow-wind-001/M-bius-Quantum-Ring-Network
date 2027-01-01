"""Fresh same-board games for the noisy-terminal-code follow-up."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from analysis.reef_memory_check import WITNESS, certificate
from experiments.tidal_orth_games import ROOT, decode, games, load, play
from mqr.studies.tidal_orth import LENGTH, SLOTS

PLAN = ROOT / 'analysis/tidal_orth_noise_plan.md'
RAW = ROOT / 'analysis/results/tidal_orth_noise_games.json'
SEEDS = range(30801, 30865)
PANEL = 1536
BLOCK = 16
STEPS = BLOCK * SLOTS


def student(seed: int) -> dict:
    """A hidden parent offset, random lesson exceptions and fully recorded queries."""
    rng = np.random.default_rng(seed)
    offset = int(rng.integers(LENGTH))
    shifts = np.where(rng.random(SLOTS) < .8, offset, rng.integers(LENGTH, size=SLOTS))
    order = rng.permutation(SLOTS)
    t = 6 * order[:, None] + rng.integers(6, size=(SLOTS, BLOCK))
    history = games(rng, STEPS)
    return dict(offset=offset, shifts=shifts.tolist(), order=order.tolist(),
                queries=t.ravel().tolist(), history=history[:, :LENGTH].tobytes().hex())


def main() -> None:
    start = perf_counter()
    prev = load()
    seen = {row.tobytes() for rec in [prev['panel']] + [
        s['history'] for s in prev['streams'].values()]
            for row in decode(rec)[:, :LENGTH].astype('u1')}
    assert len(seen) == prev['distinct']
    menu = certificate()['menu']
    common = play(np.asarray(WITNESS), menu)
    panel = games(np.random.default_rng(3080009), PANEL)
    streams = {str(s): student(s) for s in SEEDS}
    for game in [panel] + [decode(rec['history']) for rec in streams.values()]:
        for row in game:
            key = row[:LENGTH].astype('u1').tobytes()
            assert key not in seen and play(row, menu) == common
            seen.add(key)
    data = dict(plan=sha256(PLAN.read_bytes()).hexdigest(),
                simulator=sha256(Path(__file__).read_bytes()).hexdigest(),
                distinct=len(seen)-prev['distinct'], suffix=list(WITNESS[LENGTH:]), legal=menu,
                panel=panel[:, :LENGTH].tobytes().hex(), streams=streams)
    if RAW.exists():
        old = json.loads(RAW.read_bytes())
        old.pop('seconds')
        assert old == data
    else:
        with RAW.open('x') as f:
            json.dump(dict(data, seconds=perf_counter() - start), f, separators=(',', ':'))
    print('Verified', data['distinct'], 'more prefixes and both branches of each.',
          perf_counter() - start)


if __name__ == '__main__':
    main()
