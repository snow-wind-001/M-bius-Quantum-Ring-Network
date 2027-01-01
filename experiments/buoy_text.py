"""E14 evaluator. Only plain strings and archived descriptions may enter retrieval."""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

import numpy as np

from mqr.studies.harbor_prompt import bodies
from mqr.studies.stride_language import NAMES
from mqr.studies.tide_language import TRIPLES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'.external'
SEEDS = tuple(range(15301,15333))
TASKS = 'ABNU'
EXAMS = TASKS+'HZR'
HAN = ('野牛','芒果','缎子','铅笔','竖琴','雏菊','珍珠','猫头鹰','生姜','珊瑚')
VERBS = {'A': ('will keep','will drop'), 'B': ('plans to retain','plans to discard'),
         'N': ('will not drop','will not keep'), 'U': ('does not intend to discard','does not intend to retain'),
         'H': ('has decided to include','has decided to remove')}


def instruction(pair: tuple, family: str, cell: int) -> tuple[str, int]:
    """Swap clauses and which name survives. All four prompts have the same word bag."""
    names = HAN if family == 'Z' else NAMES
    shared = sorted(set(pair[0]) & set(pair[1]))
    left, right = [names[k] for k in shared]
    extra = [names[next(iter(set(p)-set(shared)))] for p in pair]
    keep, first = divmod(cell, 2)
    if family == 'R':
        a,b = extra[first],extra[1-first]
        colors = ['blue','red']
        wanted = colors[first ^ keep]
        other = colors[1 ^ first ^ keep]
        text = (f'Use {left} and {right}. In these notes {a} is blue and {b} is red. '
                f'The judge will keep the {wanted} rule and drop the {other} rule.')
    else:
        v = VERBS['A' if family == 'Z' else family]
        text = f'Use {left} and {right}.'
        for j in [first, 1-first]:
            text += f' The judge {v[j ^ keep]} {extra[j]}.'
    return text+' Does the game pass the council test?', keep


def registered(seed: int) -> list:
    log = json.loads((DATA/f'harbor_rank_{seed}.json').read_text())
    return [TRIPLES[r['key']] for r in log['runs']['early_quarter']['rows'][:64] if r['released']]


def design(seed: int, bank: list) -> tuple:
    """Each set of four words belongs to only one training transaction or one exam."""
    rng = np.random.default_rng([seed,19321])
    index = set(bank)
    groups = [[k for k in combinations(s,3) if k in index] for s in combinations(range(10),4)]
    order = rng.permutation(len(groups)).tolist()
    test = [i for i in order if len(groups[i])==4][:8]
    train = [i for i in order if len(groups[i])>=2 and i not in test][:96]
    if (len(set(train+test)),len(test)) != (104,8):
        raise ValueError('Insufficient combinations')
    cells = np.concatenate([rng.permutation(np.tile(np.arange(4),6)) for _ in TASKS])
    items = []
    for n, i in enumerate(train+test):
        g = groups[i]
        pair = tuple(g[j] for j in rng.choice(len(g),2,replace=False))
        req = int(rng.integers(32))
        prompts = ([(TASKS[n//24],int(cells[n]))] if n<96
                   else [(f,c) for f in EXAMS for c in range(4)])
        items.append((pair,req,[(f,c,*instruction(pair,f,c)) for f,c in prompts]))
    return items[:96],items[96:]


def corpus() -> list[str]:
    prompts = {bodies(k)[0] for k in TRIPLES}
    for seed in SEEDS:
        for part in design(seed,registered(seed)):
            for _,_,rows in part:
                prompts.update(row[2] for row in rows)
    return sorted(prompts)

