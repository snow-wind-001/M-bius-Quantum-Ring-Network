"""Read only the text and the old neutral calibration. No student preference enters Qwen."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.loom_encode import Encoder
from experiments import loom_shift_encode as base
from mqr.studies.prism_words import TACTIC, HISTORY, DECK
from mqr.studies.tidal_words import OUT, ROOT

FILE = OUT/'prism_language.npz'
META = FILE.with_suffix('.json')


def lock() -> dict:
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), ROOT/'analysis/prism_confirm_plan.md', base.META,
        ROOT/'mqr/studies/prism_words.py')}


def load() -> np.ndarray:
    info = json.loads(META.read_text())
    assert info['inputs']==lock() and info['hash']==sha256(FILE.read_bytes()).hexdigest()
    with np.load(FILE,allow_pickle=False) as f:
        return f['scores'].argmax(1)


def main() -> None:
    base.load()
    with np.load(base.FILE,allow_pickle=False) as f:
        neutral = f['neutral']
    torch.set_num_threads(1)
    e = Encoder()
    start = perf_counter()
    scores = np.zeros((72,6))
    for j,block in enumerate((TACTIC,HISTORY)):
        words = sorted(s for group in block for s in group)
        scores[[DECK.index(s) for s in words]] = base.channel(e,words,bool(j))-neutral[j]
    if FILE.exists():
        with np.load(FILE,allow_pickle=False) as f:
            np.testing.assert_allclose(f['scores'],scores,rtol=.0001,atol=.0002)
        np.testing.assert_array_equal(load(),scores.argmax(1))
        return
    np.savez_compressed(FILE,scores=scores)
    info = dict(inputs=lock(),hash=sha256(FILE.read_bytes()).hexdigest(),tokens=e.tokens,
                seconds=perf_counter()-start,peak=torch.cuda.max_memory_allocated())
    META.write_text(json.dumps(info)+'\n')
    for block in (TACTIC,HISTORY):
        print([[int(load()[DECK.index(s)]) for s in group] for group in block])


if __name__=='__main__':
    main()
