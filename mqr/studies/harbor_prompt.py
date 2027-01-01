"""Visible E13 prompts. The council name separates the new questions from E12."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mqr.studies.relay_student import Query
from mqr.studies.tide_language import TRIPLES, NAMES, PREFIX, SUFFIX

CACHE = Path(__file__).resolve().parents[2]/'.external/harbor_prompts.npz'


def bodies(key: tuple) -> tuple[str, str, str]:
    """Return teaching, monitoring and unseen wordings with no hidden function ID."""
    if key not in TRIPLES:
        raise ValueError('Expected a sorted triple')
    a, b, c = [NAMES[j] for j in key]
    return (f'On the council test for {a}, {b} and {c}, would this history pass?',
            f'Would the council approve these moves under {b}, {c} and {a}?',
            f'The council has reviewed {c} and {b}. Taking {a} into account as well, '
            'would it accept this game?')


def texts() -> list[str]:
    return [PREFIX+q+SUFFIX for k in TRIPLES for q in bodies(k)]


def bank() -> tuple[dict, np.ndarray]:
    """Frozen question cues and full-vocabulary sign lookup indexed by prompt and residual."""
    with np.load(CACHE, allow_pickle=False) as data:
        q, scale, b, top = [data[x] for x in ('cue', 'scale', 'bias', 'top')]
        if (data['text'].tolist() != texts() or q.shape != (360, 512)
                or not np.allclose(np.linalg.norm(q, axis=1), 1., atol=1.e-10, rtol=0.)
                or not np.all((scale > 0) & np.isfinite(scale) & (np.abs(b) < 1.))
                or top.shape != (360, 3) or not np.isin(top, (-1, 0, 1)).all()):
            raise ValueError('Invalid prompt cache')
    return {k:tuple((body, Query(q[3*i+j], float(b[3*i+j]), float(scale[3*i+j])))
                    for j, body in enumerate(bodies(k))) for i,k in enumerate(TRIPLES)}, top.reshape(120,3,3)
