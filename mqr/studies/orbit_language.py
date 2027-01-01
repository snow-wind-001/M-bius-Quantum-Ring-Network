"""E10 opaque English exercise keys; no teaching schedule or target labels."""
from __future__ import annotations

from numbers import Integral
from pathlib import Path

import numpy as np

from mqr.studies.weave_language import PREFIX, SUFFIX
from mqr.studies.relay_student import Query

FAMILIES = ('T', 'P', 'H')
NAMES = ('Falcon', 'Orchid', 'Basil', 'Velvet', 'Quartz', 'Heron', 'Tundra', 'Apricot',
         'Lilac', 'Brook', 'Waffle', 'Opal', 'Lemon', 'Cricket', 'Canyon', 'Saffron')
CACHE = Path(__file__).resolve().parents[2]/'.external/orbit_questions.npz'


def bodies(family: str, nick: int) -> str:
    """Question body without a rule number or answer. Each name occurs once."""
    if family not in FAMILIES or isinstance(nick, bool) or not isinstance(nick, Integral):
        raise ValueError('Expected family T/P/H and a name index')
    if not 0 <= nick < len(NAMES):
        raise ValueError('Name outside the new vocabulary')
    name = NAMES[nick]
    if family == 'T':
        return f"Do the early moves by Black and White satisfy the {name} rule?"
    if family == 'P':
        return (f"Apply the {name} rule to the opening play. "
                "Do the placements by Black and White pass this test?")
    return (f"Look back at how White and Black played in the opening. "
            f"Would the {name} rule accept those moves?")


def text(i: int, form: int) -> str:
    """Complete prompt for name i and form 0=T, 1=P, 2=H."""
    if isinstance(form, bool) or not isinstance(form, Integral) or not 0 <= form < 3:
        raise ValueError('Unknown wording')
    return PREFIX+bodies(FAMILIES[form], i)+SUFFIX


def corpus() -> list[str]:
    """T0..15, P0..15 and H0..15."""
    return [text(i, f) for f in range(len(FAMILIES)) for i in range(len(NAMES))]


def questions() -> dict[int, list[Query]]:
    """Read unlabelled cached features. Return the original numerator bias and scale."""
    with np.load(CACHE, allow_pickle=False) as data:
        texts, cue, bias, scale = (data[k] for k in ('text', 'cue', 'bias', 'scale'))
    n = len(FAMILIES)*len(NAMES)
    if (texts.tolist() != corpus() or cue.shape != (n, 512) or bias.shape != (n,)
            or scale.shape != (n,) or not np.isfinite(bias).all() or not np.isfinite(scale).all()
            or not (scale > 0).all()
            or not np.allclose(np.linalg.norm(cue, axis=1), 1., rtol=0, atol=1e-10)):
        raise ValueError('Unexpected E10 feature cache')
    return {i: [Query(cue[j].copy(), float(bias[j]), float(scale[j]))
                for j in range(i, n, len(NAMES))] for i in range(len(NAMES))}
