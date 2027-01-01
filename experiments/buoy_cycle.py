"""Independent order, histories and noun sets for the E14 lifecycle intervention."""
from __future__ import annotations

from itertools import combinations
import numpy as np

from experiments.buoy_text import NAMES, SEEDS, registered, instruction

FAMILIES = 'ABNUCD'
OTHER = {'C':('has opted to use','has opted to exclude'),
         'D':('has not opted to exclude','has not opted to use'),
         'E':('would prefer to preserve','would prefer to reject'),
         'F':('would rather not reject','would rather not preserve')}
EXAMS = FAMILIES+'EF'


def text(pair: tuple, family: str, cell: int) -> tuple[str,int]:
    if family not in OTHER:
        return instruction(pair,family,cell)
    shared = sorted(set(pair[0]) & set(pair[1]))
    a,b = [NAMES[k] for k in shared]
    extra = [NAMES[next(iter(set(p)-set(shared)))] for p in pair]
    keep,first = divmod(cell,2)
    q = f'Use {a} and {b}.'
    for j in [first,1-first]:
        q += f' The judge {OTHER[family][j ^ keep]} {extra[j]}.'
    return q+' Does the game pass the council test?',keep


def schedule(seed: int) -> tuple:
    rng = np.random.default_rng([seed,19349])
    bank = set(registered(seed))
    g = [[t for t in combinations(s,3) if t in bank] for s in combinations(range(10),4)]
    rand = rng.permutation(len(g)).tolist()
    test = [i for i in rand if len(g[i])==4][:8]
    teach = [i for i in rand if len(g[i])>=2 and i not in test][:96]
    order = 'ABNU'+''.join(rng.permutation(list('ABNU')))+'CD'+''.join(rng.permutation(list('CD')))
    # Separate the two appearances of a family to require reactivation.
    if order[3]==order[4]:
        order = order[:4]+order[5:8]+order[4]+order[8:]
    if order[9]==order[10]:
        order = order[:10]+'CD'
    if any(a==b for a,b in zip(order,order[1:])) or len(test)+len(teach)!=104:
        raise ValueError('Invalid schedule')
    cells = np.concatenate([rng.permutation(np.tile(np.arange(4),2)) for _ in order])
    records = []
    for j,i in enumerate(teach+test):
        pair = tuple(g[i][k] for k in rng.choice(len(g[i]),2,replace=False))
        prompts = ([(order[j//8],int(cells[j]))] if j<96 else [(f,n) for f in EXAMS for n in range(4)])
        records.append((pair,int(rng.integers(32)),[(f,n,*text(pair,f,n)) for f,n in prompts]))
    return order,records


def prompts() -> list:
    return sorted({q for seed in SEEDS for _,_,qs in schedule(seed)[1] for _,_,q,_ in qs})

