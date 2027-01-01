"""E11 unordered name pairs. Only visible words and frozen question features."""
from __future__ import annotations

from itertools import combinations
from numbers import Integral
from pathlib import Path

import numpy as np

from mqr.studies.relay_student import Query
from mqr.studies.weave_language import PREFIX, SUFFIX

FAMILIES = ('T', 'P', 'H')
NAMES = ('Bison', 'Mango', 'Satin', 'Pencil', 'Harp', 'Daisy', 'Pearl', 'Owl', 'Ginger', 'Coral')
PAIRS = tuple(combinations(range(len(NAMES)), 2))
CACHE = Path(__file__).resolve().parents[2]/'.external/stride_questions.npz'


def bodies(family: str, i: int, j: int) -> str:
    """Canonicalize two distinct name indices. Reverse mention order only in H."""
    if (family not in FAMILIES or any(isinstance(k, bool) or not isinstance(k, Integral)
                                      or not 0 <= k < len(NAMES) for k in (i, j)) or i == j):
        raise ValueError('Use T/P/H and two distinct valid word indices')
    a, b = (NAMES[k] for k in sorted((i, j)))
    if family == 'T':
        return f'Do the {a} and {b} rules give these moves a pass?'
    if family == 'P':
        return f'Consider this play under {a} together with {b}. Would it qualify?'
    return (f'Review how Black and White played. '
            f'Would the test pairing {b} with {a} accept their moves?')


def text(i: int, j: int, form: int) -> str:
    """Full prompt for form 0=T, 1=P, 2=H. The header and A/B suffix match E10."""
    if (isinstance(form, bool) or not isinstance(form, Integral)
            or not 0 <= form < len(FAMILIES)):
        raise ValueError('Expected an integer form 0, 1 or 2')
    return PREFIX+bodies(FAMILIES[form], i, j)+SUFFIX


def corpus() -> list[str]:
    """45 lexicographically ordered index pairs for each of T, P, H."""
    return [text(i, j, f) for f in range(len(FAMILIES)) for i, j in PAIRS]


def questions() -> dict[tuple[int, int], list[Query]]:
    """Read the query bank only. No student schedule or output labels are loaded."""
    with np.load(CACHE, allow_pickle=False) as data:
        texts, cue, bias, scale = (data[k] for k in ('text', 'cue', 'bias', 'scale'))
    n = len(PAIRS)*len(FAMILIES)
    if (texts.tolist() != corpus() or cue.shape != (n, 512) or bias.shape != (n,)
            or scale.shape != (n,) or not np.isfinite(scale).all() or not (scale > 0).all()
            or not (np.abs(bias) < 1.).all()
            or not np.allclose(np.linalg.norm(cue, axis=1), 1., rtol=0, atol=1e-10)):
        raise ValueError('Invalid E11 question order, shape, scale, bias or normalization')
    return {pair: [Query(cue[k].copy(), float(bias[k]), float(scale[k]))
                   for k in range(p, n, len(PAIRS))] for p, pair in enumerate(PAIRS)}
