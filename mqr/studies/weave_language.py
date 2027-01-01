"""E9 opaque English exercise names. No answer, program or curriculum enters this module."""
from __future__ import annotations

from numbers import Integral
from pathlib import Path

import numpy as np

from mqr.studies.relay_student import Query

FAMILIES = ('T', 'P', 'H')
NAMES = (
    'Lark', 'Pebble', 'Acorn', 'Violin', 'Lantern', 'Hazel', 'Marble', 'Sparrow',
    'Comet', 'Cello', 'Walnut', 'Thistle', 'Violet', 'Willow', 'Cedar', 'Copper',
    'Badger', 'Wren', 'Flint', 'Clover', 'Finch', 'Juniper', 'Meadow', 'Otter',
    'Kettle', 'Ribbon', 'Tulip', 'Pine', 'Linden', 'Robin', 'Maple', 'Poppy',
)
CACHE = Path(__file__).resolve().parents[2]/'.external/weave_questions.npz'
PREFIX = '10x10 Go. Rows 1-10, columns ABCDEFGHJK. '
SUFFIX = ' Answer A for yes or B for no. Answer:'


def bodies(family: str, nick: int) -> str:
    """Render one visible question body. The number is a corpus index only."""
    if family not in FAMILIES or isinstance(nick, bool) or not isinstance(nick, Integral):
        raise ValueError('Expected a known family and an integer name index')
    if not 0 <= nick < len(NAMES):
        raise ValueError('Name index out of range')
    name = NAMES[nick]
    if family == 'T':
        return f"Do Black's first move and White's first move satisfy the {name} rule?"
    if family == 'P':
        return (f"Apply the {name} rule to the opening stone of each player. "
                "Do the initial placements by Black and White pass this test?")
    return (f"Look back at where White started and where Black started. "
            f"Would the {name} rule accept those two first moves?")


def corpus() -> list[str]:
    """96 full prompts in family-major order, T[0:32], P[0:32], H[0:32]."""
    return [PREFIX+bodies(f, i)+SUFFIX for f in FAMILIES for i in range(len(NAMES))]


def questions() -> dict[int, list[Query]]:
    """Read an existing E8-style bank without initializing an inference model."""
    with np.load(CACHE, allow_pickle=False) as data:
        text, cue, bias, scale = (data[k] for k in ('text', 'cue', 'bias', 'scale'))
    n = len(FAMILIES)*len(NAMES)
    if (text.tolist() != corpus() or cue.shape != (n, 512) or bias.shape != (n,)
            or scale.shape != (n,) or not np.isfinite(bias).all()
            or not np.isfinite(scale).all() or not (scale > 0).all()
            or not np.allclose(np.linalg.norm(cue, axis=1), 1., rtol=0, atol=1e-10)):
        raise ValueError('Unexpected E9 language cache, shapes or normalization')
    return {nick: [Query(cue[i].copy(), float(bias[i]), float(scale[i]))
                   for i in range(nick, n, len(NAMES))] for nick in range(len(NAMES))}
