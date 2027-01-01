"""Encode the new E31 exam with the exact frozen E30 interface, without the grouping."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.tidal_expand import Internal, observe, expand, CACHE, INFO, PATH
from mqr.studies.arc_select_words import PROBES as BLANK
from mqr.studies.tidal_words import ROOT, OUT

BANK = OUT / 'arc_select_encode.npz'
META = OUT / 'arc_select_encode.json'


def lock() -> dict:
    return {str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in (
        ROOT/'analysis/arc_select_plan.md', ROOT/'mqr/studies/arc_select_words.py', ROOT/'experiments/tidal_expand.py',
        CACHE, PATH, INFO, Path(__file__).resolve())}


def features() -> tuple:
    """Calibration uses only the same unrelated four sentences as E30."""
    info = json.loads(META.read_bytes())
    assert info['inputs'] == lock() and info['sha'] == sha256(BANK.read_bytes()).hexdigest()
    with np.load(CACHE, allow_pickle=False) as old, np.load(BANK, allow_pickle=False) as new:
        return expand({k: np.concatenate([old[k], new[k]]) for k in new})


def main() -> None:
    torch.set_num_threads(1)
    t = perf_counter()
    net = Internal()
    before = net.tokens
    t1 = perf_counter()
    rows = [observe(net, s) for s in BLANK]
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if BANK.exists():
        with np.load(BANK, allow_pickle=False) as prev:
            for k in data:
                np.testing.assert_allclose(data[k], prev[k], atol=2.e-4, rtol=1.e-4)
        features()
        return
    np.savez_compressed(BANK, **data)
    meta = dict(inputs=lock(), sha=sha256(BANK.read_bytes()).hexdigest(), tokens=net.tokens-before,
                elapsed=perf_counter()-t1, seconds=perf_counter()-t, peak=torch.cuda.max_memory_allocated(),
                frozen=sum(p.numel() for p in net.model.parameters()))
    META.write_text(json.dumps(meta, allow_nan=False)+'\n')
    print(meta)


if __name__ == '__main__':
    main()
