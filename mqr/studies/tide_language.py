"""E12 visible questions only. Existing E11 names now occur in unordered triples."""
from __future__ import annotations

from itertools import combinations
from numbers import Integral
from pathlib import Path

import numpy as np

from mqr.studies.relay_student import Query
from mqr.studies.stride_language import NAMES, PREFIX, SUFFIX

FAMILIES = ('T', 'P', 'H', 'U')
TRIPLES = tuple(combinations(range(len(NAMES)), 3))
CACHE = Path(__file__).resolve().parents[2]/'.external/tide_questions.npz'


def bodies(family: str, i: int, j: int, k: int) -> str:
    """T/P list canonical names, H reverses them, U distributes them across clauses."""
    keys = i, j, k
    if (family not in FAMILIES or any(isinstance(x, bool) or not isinstance(x, Integral)
                                      or not 0 <= x < len(NAMES) for x in keys) or len(set(keys)) != 3):
        raise ValueError('Expected T/P/H/U and three distinct valid indices')
    a, b, c = (NAMES[x] for x in sorted(keys))
    if family == 'T':
        return f'Do the {a}, {b} and {c} rules give this play a pass?'
    if family == 'P':
        return f'Consider these moves under {a} together with {b} and {c}. Would they qualify?'
    if family == 'H':
        return (f'Think back to how Black and White played. '
                f'Would the test combining {c}, {b} and {a} accept their moves?')
    return (f'A reviewer has been asked to apply {b} to the game. '
            f'The instructions say that {c} must be considered as well, '
            f'and that {a} is also part of the assessment. '
            'Taking all three into account, would the play pass?')


def text(i: int, j: int, k: int, form: int) -> str:
    """Complete question, with form indices 0=T, 1=P, 2=H, 3=U."""
    if isinstance(form, bool) or not isinstance(form, Integral) or not 0 <= form < len(FAMILIES):
        raise ValueError('Expected a form index from 0 to 3')
    return PREFIX+bodies(FAMILIES[form], i, j, k)+SUFFIX


def corpus() -> list[str]:
    """All T, then P, H and U, with the same lexicographic triple order each time."""
    return [text(*triple, form) for form in range(len(FAMILIES)) for triple in TRIPLES]


def questions() -> dict[tuple[int, int, int], list[Query]]:
    """Read only frozen language features. No curriculum, label or action tables."""
    with np.load(CACHE, allow_pickle=False) as data:
        prompt, cue, bias, scale = (data[k] for k in ('text', 'cue', 'bias', 'scale'))
    n = len(TRIPLES)*len(FAMILIES)
    if (prompt.tolist() != corpus() or cue.shape != (n, 512) or bias.shape != (n,)
            or scale.shape != (n,) or not np.isfinite(scale).all() or not (scale > 0).all()
            or not (np.abs(bias) < 1.).all()
            or not np.allclose(np.linalg.norm(cue, axis=1), 1., rtol=0, atol=1e-10)):
        raise ValueError('Unexpected E12 text, shapes, scale, bias or cue normalization')
    return {triple: [Query(cue[q].copy(), float(bias[q]), float(scale[q]))
                     for q in range(p, n, len(TRIPLES))] for p, triple in enumerate(TRIPLES)}
