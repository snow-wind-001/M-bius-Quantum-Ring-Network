"""Post hoc depth check for a fixed E30A learner. Reuse the cached neutral response."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from analysis.tidal_score import assess
from experiments import tidal_encode as core
from experiments.tidal_trace import trained
from mqr.studies.tidal_loop import encode
from mqr.studies.tidal_words import OUT, WORDS


def main() -> None:
    t = perf_counter()
    torch.set_num_threads(1)
    s = trained()
    original = core.BLOCK
    n = len(WORDS)
    with np.load(core.CACHE, allow_pickle=False) as d:
        u0 = d['neutral'].astype(float)
        delta = d['inject'].astype(float)-u0
    info = {}
    try:
        net = core.Internal()
        for block in (10, 19, 25):
            core.BLOCK = block
            net.run(['']*3, [0, 1, 2], 'calibrate')
            pairs = [(w, c) for w in WORDS+core.NULLS for c in range(2)]
            rows = []
            for j in range(0, len(pairs), 12):
                x, a = zip(*pairs[j:j+12])
                rows.append(net.run(list(x), list(a), 'inject')[0])
            injected = np.concatenate(rows).reshape(-1, 2, 1024)
            diff = injected-u0
            cue = encode(np.repeat(u0[:n], 2, axis=1), injected[:n].astype(float),
                         u0[n:].mean(0), diff[n:].mean(0))
            out = (cue @ s.w)>1.e-9
            tally = assess(out.astype(int)[None])
            info[str(block)] = dict(normal=float(tally['normal'][0]), paired=float(tally['primary'][0]),
                trained=float(tally['trained'][0]), single=float(tally['single'][0]),
                effect=float(np.linalg.norm(diff)/np.linalg.norm(delta)),
                changes=int(np.count_nonzero(out!=(s.scores>1.e-9))))
    finally:
        core.BLOCK = original
    assert info['10']['changes']==0
    print(info)
    result = dict(scores=info, tokens=net.tokens, seconds=perf_counter()-t,
                  source=sha256(Path(__file__).read_bytes()).hexdigest())
    path = OUT/'tidal_partial.json'
    if path.exists():
        assert json.loads(path.read_bytes())['scores']==info
    else:
        path.write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__=='__main__':
    main()
