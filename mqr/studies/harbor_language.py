"""Matched English instructions and a protected online readout over existing policies."""
from __future__ import annotations

from itertools import combinations, product
import re

import numpy as np

from mqr.studies.tide_exclude import Router
from mqr.studies.tide_language import NAMES

FAMILIES = {
    'A': ('The judge plans to keep', 'The judge plans to drop'),
    'B': ('The official intends to retain', 'The official intends to discard'),
    'N': ('The judge does not plan to drop', 'The judge does not plan to keep'),
    'U': ('The official does not intend to discard', 'The official does not intend to retain'),
}
COLORS = ('copper','silver')
CELLS = tuple(product(range(2), repeat=3))


def question(keys: tuple, family: str, cell: int) -> tuple[str, int]:
    """Assign colors, order the imperatives and exchange the color to keep."""
    fixed = sorted(set(keys[0]) & set(keys[1]))
    choices = [NAMES[next(iter(set(key)-set(fixed)))] for key in keys]
    bind, order, keep = CELLS[cell]
    names = [choices[j ^ bind] for j in range(2)]
    words = FAMILIES[family]
    text = (f'Apply {NAMES[fixed[0]]} and {NAMES[fixed[1]]}. Exactly one more rule must be kept. '
            f'The copper rule is {names[0]}. The silver rule is {names[1]}. ')
    for j in [order, 1-order]:
        text += f'{words[j ^ keep]} the {COLORS[j]} rule. '
    return (text + f'Which extra rule stays? A. {choices[0]} B. {choices[1]} '
            'Reply with A or B only.'), bind ^ keep


def locate(text: str) -> tuple[list, list, int]:
    """Align options to command spans using explicit repeated words, without class labels."""
    names = re.findall(r'The (?:copper|silver) rule is (\w+)\.', text)
    options = re.findall(r'[AB]\. (\w+)', text)
    commands = list(re.finditer(r'(\w+) the (copper|silver) rule\.', text))
    if len(commands) != 2 or len(set(names)) != 2 or set(names) != set(options):
        raise ValueError('Incomplete instructions')
    by_name = {names[COLORS.index(m.group(2))]:m for m in commands}
    spans, clauses = [], []
    for word in options:
        match = by_name[word]
        spans.append((match.end(1), match.end(2), match.end()))
        clauses.append(text[text.rfind('.',0,match.start())+1:match.end()])
    return spans, clauses, int(spans[1][0] < spans[0][0])


def syntax(clauses: list[str], negate: bool) -> int:
    """Hand-coded lexical polarity control restricted to the declared grammar."""
    positive = [bool(re.search(r'\b(keep|retain)\b', s)) ^ (negate and ' not ' in s)
                for s in clauses]
    if sum(positive) != 1:
        raise ValueError('Ambiguous sentence pair')
    return positive.index(True)


def design(seed: int, keys: list) -> list:
    """Sample independently of scores, including previously mislearned policies."""
    rng = np.random.default_rng([seed,13557])
    keys = set(keys)
    groups = [[t for t in combinations(u,3) if t in keys] for u in combinations(range(10),4)]
    eligible = [g for g in groups if len(g) >= 2]
    if len(eligible) < 56:
        raise ValueError('Insufficient published rules')
    cells = np.concatenate([rng.permutation(np.tile(np.arange(8),2)) for _ in 'ABN'])
    out = []
    for k, item in enumerate(rng.permutation(len(eligible))[:56]):
        g = eligible[item]
        pair = tuple(g[i] for i in rng.choice(len(g),2,replace=False))
        rows = np.sort(rng.choice(32,2,replace=False))
        prompts = ([('ABN'[k//16],int(cells[k]))] if k < 48
                   else list(product(FAMILIES,range(8))))
        out.append((pair,rows,[(family,cell,*question(pair,family,cell)) for family,cell in prompts]))
    return out


class Guard(Router):
    """One learned vector, optional exact projection onto the paid anchor nullspace."""

    def __init__(self, dim: int = 3072, w: np.ndarray | None = None, anchors: tuple = ()):
        super().__init__(dim)
        if w is not None:
            self.w[:] = w
        self.anchors = list(anchors)
        self.basis = np.empty((0,dim))
        if self.anchors:
            _, s, vt = np.linalg.svd(np.stack(self.anchors), full_matrices=False)
            self.basis = vt[s > s[0]*1.e-10]

    def settle(self, verdicts: list[bool], collect: bool = False) -> dict:
        """Save only informative feature differences on purchased rows during stage A."""
        before = self.w.copy()
        if collect and self.pending is not None and len(self.anchors) < 4:
            features, actions, _ = self.pending
            if (actions[0] != actions[1]).any():
                self.anchors.append(features[0]-features[1])
        count = self.feedback(verdicts)
        step = self.w-before
        step -= self.basis.T @ (self.basis @ step)
        self.w[:] = before + step
        return dict(compatible=count, step=float(np.linalg.norm(step)))
