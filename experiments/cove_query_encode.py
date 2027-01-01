"""Extract the frozen classroom's six scores per utterance. No teacher preferences."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments import loom_shift_encode as base
from experiments import prism_language as prior
from experiments.bridge_qwen import DEFAULT_MODEL
from experiments.loom_encode import Encoder
from mqr.studies.cove_query_words import BOARD, COACH, HISTORY
from mqr.studies.prism_words import DECK
from mqr.studies.tidal_words import ROOT, OUT

CACHE = OUT / 'cove_query_encode.npz'
DETAIL = CACHE.with_suffix('.json')


def digest(path: Path) -> str:
    """Stream local files, including the 1.2 GB weights."""
    h = sha256()
    with path.open('rb') as f:
        for page in iter(lambda: f.read(2**20), b''):
            h.update(page)
    return h.hexdigest()


def lock() -> dict:
    return {str(p.relative_to(ROOT)): digest(p) for p in (
        Path(__file__).resolve(), ROOT / 'analysis/cove_query_plan.md',
        ROOT / 'mqr/studies/cove_query_words.py', ROOT / 'experiments/loom_encode.py',
        ROOT / 'experiments/bridge_qwen.py', prior.META, base.META, Path(base.__file__).resolve())}


def load() -> dict:
    """Load public scores without a device or access to private archives."""
    info = json.loads(DETAIL.read_text())
    assert info['inputs'] == lock() and info['hash'] == digest(CACHE)
    prior.load()
    with np.load(prior.FILE, allow_pickle=False) as f:
        data = dict(zip(DECK, f['scores'], strict=True))
    with np.load(CACHE, allow_pickle=False) as f:
        data.update(zip(f['phrase'].tolist(), f['scores'], strict=True))
    return data


def main() -> None:
    torch.set_num_threads(1)
    base.load()
    with np.load(base.FILE, allow_pickle=False) as f:
        neutral = f['neutral']
    start = perf_counter()
    e = Encoder()
    ready = perf_counter()
    texts, values = [], []
    for j, block in enumerate((BOARD + COACH[:3], HISTORY + COACH[3:])):
        words = sorted(t for group in block for t in group)
        # One at a time, as in the classroom, independently of neighbours and future requests.
        for word in words:
            values.append(base.channel(e, [word], bool(j))[0] - neutral[j])
            texts.append(word)
    elapsed = perf_counter() - ready
    versions = {p: digest(DEFAULT_MODEL / p) for p in ('model.safetensors', 'tokenizer.json', 'config.json')}
    if CACHE.exists():
        old = load()
        assert versions == json.loads(DETAIL.read_text())['model']
        np.testing.assert_allclose([old[t] for t in texts], values, rtol=.0001, atol=.0002)
        np.testing.assert_array_equal(np.argmax([old[t] for t in texts], 1), np.argmax(values, 1))
        print('Verified predictions and score tolerances', len(texts))
        return
    np.savez_compressed(CACHE, phrase=texts, scores=np.stack(values))
    info = dict(inputs=lock(), hash=digest(CACHE), model=versions, tokens=e.tokens, count=len(values),
                seconds=elapsed, load_seconds=ready-start, peak=torch.cuda.max_memory_allocated(),
                parameters=sum(p.numel() for p in e.model.parameters()))
    DETAIL.write_text(json.dumps(info, allow_nan=False) + '\n')
    print(info)


if __name__ == '__main__':
    main()
