"""E25 seven-view E24 and E25 message keys for independent offline runs."""

from __future__ import annotations

from hashlib import sha256
import json
import numpy as np

from mqr.studies.lagoon_loop import TEXTS as OLD
from mqr.studies.shoal_loop import TABLE, TEXTS, signature

VIEWS = TABLE.with_name('shoal_loop_views.json')
PRIOR = TABLE.with_name('shoal_loop_prior.json')


def load() -> dict[str, np.ndarray]:
    """Return 208 independent FP64 unit keys of width 1024. No model required."""
    content = VIEWS.read_bytes()
    data = json.loads(content)
    old = json.loads(PRIOR.read_bytes())
    if data['corpus'] != signature() or old['source'] != sha256(content).hexdigest():
        raise ValueError('E25 cache version mismatch')
    keys = {}
    for cache, groups in ((old, OLD), (data, TEXTS)):
        if set(cache['keys']) != {s for g in groups for s in g}:
            raise ValueError('Incompatible vocabulary')
        keys.update({k: np.asarray(v, dtype=np.float64) for k, v in cache['keys'].items()})
    if len(keys) != 208 or not all(
        x.shape == (1024,)
        and np.isfinite(x).all()
        and np.isclose(np.linalg.norm(x), 1.0, rtol=0, atol=1.0e-7)
        for x in keys.values()
    ):
        raise ValueError('Corrupted seven-view key')
    return keys
