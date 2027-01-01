"""Incrementally add text to the calibrated E30B feature space. No normalization across students."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.tidal_meaning import score, PATH, Internal
from mqr.studies.tidal_arrivals import NEW
from mqr.studies.tidal_words import OUT, ROOT
from mqr.studies.tidal_semantic import ITEMS, representation, unit

CACHE = OUT/'tidal_expand.npz'
INFO = OUT/'tidal_expand.json'


def expand(rows: dict, mode: str = 'inject') -> tuple:
    """Reuse the original calibration on extra messages. Do not use future features for training."""
    if mode not in ('inject', 'cue', 'frozen'):
        raise ValueError('Unknown semantic extension')
    with np.load(PATH, allow_pickle=False) as data:
        values = []
        for k in ('inject', 'neutral', 'diagnostic'):
            a = data[k]
            x = np.concatenate((a[:-4], rows[k], a[-4:])).astype(float)
            values.append(x)
    y, u, raw = values
    raw = np.tanh((raw[:-4]-raw[-4:].mean(0))/2.)
    b = raw.reshape(-1, 2, 7).mean(1)
    fixed, change, black = b[:, 4:].T
    prior = .35*b[:, :4]+.2*np.stack((-fixed-change, -fixed+change, fixed-black, fixed+black), 1)
    x = unit(np.c_[raw, np.full(len(raw), .5)])
    if mode == 'inject':
        d = y-u
        r = unit(d[:-4]-d[-4:].mean(0)).reshape(len(raw), -1)
        z = unit(u[:-4, 0]-u[-4:, 0].mean(0))
        x = np.c_[x, (.6/np.sqrt(3.))*np.c_[z, r]]
    x = unit(x)
    with np.load(PATH, allow_pickle=False) as data:
        ref, start = representation(data, mode)
        np.testing.assert_allclose(x[:len(ITEMS)], ref, rtol=0, atol=1.e-12)
        np.testing.assert_allclose(prior[:len(ITEMS)], start, rtol=0, atol=1.e-12)
    return x, prior


def observe(net: Internal, word: str) -> dict:
    """One new sentence is encoded without knowing its teacher or any correct answer."""
    return dict(inject=net.run([word, word], [0, 1], 'inject')[0],
                neutral=net.run([word], [0], 'neutral')[0], diagnostic=score(net, word))


def main() -> None:
    t = perf_counter()
    torch.set_num_threads(1)
    net = Internal()
    rows = [observe(net, word) for word in NEW]
    cache = {k: np.stack([q[k] for q in rows]) for k in rows[0]}
    expand(cache)
    h = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), ROOT/'analysis/tidal_stream_plan.md', ROOT/'mqr/studies/tidal_arrivals.py',
        PATH, ROOT/'experiments/tidal_meaning.py', ROOT/'mqr/studies/tidal_semantic.py')}
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as recorded:
            for k in cache:
                np.testing.assert_allclose(recorded[k], cache[k], atol=2.e-4, rtol=1.e-4)
        assert json.loads(INFO.read_bytes())['inputs']==h
    else:
        np.savez_compressed(CACHE, **cache)
        info = dict(inputs=h, tokens=net.tokens, seconds=perf_counter()-t, peak=torch.cuda.max_memory_allocated(),
                    cache=sha256(CACHE.read_bytes()).hexdigest())
        INFO.write_text(json.dumps(info, allow_nan=False)+'\n')
        print(info)


if __name__ == '__main__':
    main()
