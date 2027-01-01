"""Supplement E7 with renewed monitoring after evidence conflicts and weaker coverage."""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.compose_online import ROOT, inputs, run, sample
from mqr.studies.compose_arena import Arena, Episode
from mqr.studies.compose_portable import Portable, Reserve


def dispersed_window(arena: Arena, lag: int, rng: np.random.Generator) -> Episode:
    """Sample one row per layout without inspecting any answer."""
    eps = [arena.draw(lag) for _ in range(4)]
    selected = []
    for ep in eps:
        group = np.unique(np.sort(ep.moves[:, :4], axis=1), axis=0, return_inverse=True)[1]
        for g in range(4):
            selected.append((ep, int(rng.choice(np.flatnonzero(group == g)))))
    rng.shuffle(selected)
    if len({tuple(sorted(ep.moves[i, :4])) for ep, i in selected}) != 16:
        raise RuntimeError('Expected independent layout identities')
    return Episode(np.stack([ep.moves[i] for ep, i in selected]),
                   [ep.boards[i] for ep, i in selected],
                   {k:np.stack([ep.states[k][i] for ep, i in selected]) for k in eps[0].states})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', required=True, type=int)
    seed = parser.parse_args().seed
    event, forms = inputs()
    data = sample(seed, 'cross', event)
    if seed >= 7801:
        kind = 'dispersed'
        rng = np.random.default_rng([seed, 781])
        arena = Arena(seed, event)
        # Advance exactly the evaluation layouts, using the same source to ensure disjointness.
        for _ in range(2):
            for lag in range(2, 31, 4):
                arena.draw(lag)
        batches = [[dispersed_window(arena, (2, 6, 10, 6)[j % 4], rng)
                    for j in range(len(ep))] for ep in data[1]]
        data = data[0], batches, data[2], data[3]
        keys = ('reserve', 'local', 'full')
    else:
        kind = 'reserve'
        keys = ('reserve', 'active', 'local', 'discount', 'full', 'reset')
    rows = []
    for key in keys:
        mode = {'reserve':'active', 'discount':'cheap', 'reset':'active'}.get(key, key)
        cls = Reserve if key in ('reserve', 'discount', 'reset') else Portable
        rec = run(seed, mode, event, forms, data, factory=cls,
                  reset=key == 'reset', pooled=kind == 'dispersed')
        rec['mode'] = key
        rows.append(rec)
    path = ROOT/'.external'/f'compose_main_{kind}_{seed}.json'
    path.write_text(json.dumps(rows, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
