"""E15 delayed mailbox. Neither the teacher's rule nor the target ID enters learning."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np

from experiments.buoy_online import (DATA, SEEDS, TRIPLES, Encoder, course, digest, draw,
                                     inputs, restore, rotation, sign, truth)
from mqr.studies import buoy_archive

HEADERS = ('Official record.', 'Practice record.', 'Approved report.', 'Rehearsal report.')
MAPPING = ('Assign blue to the left and red to the right.',
           'Assign red to the left and blue to the right.')
TASKS = ('Choose {} and reject {}.', 'Keep {} and drop {}.',
         'Do not reject {}. Do not choose {}.', 'Do not drop {}. Do not keep {}.',
         'Select {} in preference to {}.')
QUESTIONS = tuple(t.format(a, b) for t in TASKS for a, b in [('blue','red'), ('red','blue')])


def mail(rng: np.random.Generator, length: int, a: int, b: int) -> np.ndarray:
    """Raw message [sender, header text index, assignment text index], shuffled."""
    if length < 4 or length % 2:
        raise ValueError('Even mailbox length >= 4 required')
    x = np.empty((length, 3), dtype=np.int64)
    x[:, 0] = np.arange(length) % 2
    x[:, 1] = 1
    x[:, 2] = rng.integers(2, size=length)
    x[:2, 1] = 0
    x[:2, 2] = a, b
    rng.shuffle(x)
    return x


def panels(seed: int, length: int) -> tuple:
    """All 16 interventions per layout. Hold nuisance content fixed within a layout."""
    rng = np.random.default_rng([seed, 151621, length])
    rows = []
    for j in range(8):
        m = mail(rng, length, 0, 0)
        for cell in range(16):
            a,b,k,t = split(cell)
            w = m.copy()
            w[w[:, 1]==0, 2] = a
            w[(w[:, 0]==1) & (w[:, 1]==0), 2] = b
            rows.append((w, k, t, (a,b)[k] ^ t, j))
    return tuple(np.stack(a) for a in zip(*rows))


def split(cell: int) -> tuple[int, ...]:
    return tuple((cell >> n) & 1 for n in (3,2,1,0))


@dataclass
class Trial:
    board: object
    scores: np.ndarray
    follow: np.ndarray
    y: np.ndarray
    row: int

    def submit(self, pick: int) -> tuple[int, bool, int]:
        """Submit one route, finish all 32 lines, then purchase exactly one verdict."""
        g = self.board.fork()
        action = self.scores[pick]
        g.play(action)
        branch, _ = g.reply()
        g.finish(self.follow[np.arange(32), branch])
        verdict, = g.feedback(self.y, np.arange(32)==self.row)
        if g.paid != 1 or g.complete != 32:
            raise RuntimeError('Missing receipts')
        # Convert paid verdict to evidence for option 1 only on disagreeing rows.
        evidence = (2*pick-1)*(2*int(verdict)-1) if np.ptp(self.scores[:,self.row]) else 0
        return evidence, bool(verdict), int((action==self.y).sum())


def prepare(seed: int, extra: bool | str = False) -> tuple:
    event, forms = inputs()
    s,bank,_,codes,root = restore(seed,event)
    archive = (DATA/f'buoy_{seed}_112.e14').read_bytes()
    _, clock = buoy_archive.load(archive, root)
    encoder = Encoder(s.parent.parent.parent,event)
    ids,_,rules = course(seed)
    oracle = {TRIPLES[i]:r for i,r in zip(ids,rules)}
    rng = np.random.default_rng([seed, 151620])
    pairs = list(combinations(range(len(bank)), 2))
    rng.shuffle(pairs)
    cells = np.concatenate([rng.permutation(16) for _ in range(4)])
    teach, test, layouts = [], [], set()
    manifest = []
    extra_train, extra_test = [], []
    coded = extra=='code'
    total = 176 if coded else (144 if extra else 72)
    for i, pair in enumerate(pairs[:total]):
        if coded and i>=72:
            pair = pairs[144+i-72]
        if i==72:
            cells = np.concatenate([rng.permutation(16) for _ in range(6 if coded else 4)])
        offset = i+72 if coded and i>=72 else i
        ep = draw(804000000+1000*(seed-SEEDS[0])+offset, 2*(i%6) if i<64 else 12+2*(i%7))
        layouts.add(tuple(sorted(ep.moves[0,:20].tolist())))
        z = encoder.encode(ep.moves)
        left, right = rng.permutation(pair).tolist()
        actions = np.stack([rotation(z.bits,codes[n]) for n in (left,right)])
        y = np.stack([truth(ep.truth,oracle[bank[n]]) for n in (left,right)])
        manifest.append((left,right))
        if (64<=i<72) or i>=total-8:
            (test if i<72 else extra_test).append((actions,y))
            continue
        a,b,k,t = split(int(cells[i-72 if i>=72 else i]))
        target = (a,b)[k] ^ t
        follow = np.stack([sign(encoder.old.book.score(z.base,forms[0][2*(i%2)+j]))
                           for j in (0,1)],axis=1)
        pos = (int(rng.integers(32))+np.arange(32))%32
        row = int(pos[np.argmax(actions[0,pos]!=actions[1,pos])])
        trial = Trial(ep, actions, follow, y[target], row)
        if i<72:
            teach.append((mail(rng,4,a,b), k, 2*(i//16)+t, target, trial))
        else:
            extra_train.append((mail(rng,64,a,b), k, 10+2*((i-72)//8)+t, target, trial))
    if len(layouts)!=total or clock!=112:
        raise ArithmeticError('Layout collision or unrecognized ancestor')
    meta = dict(seed=seed, source=root, prior=digest(archive), pairs=manifest,
                layouts=digest(np.array(sorted(layouts),dtype='<i8').tobytes()))
    if extra:
        return teach, np.array(test), meta, extra_train, np.array(extra_test)
    return teach, np.array(test), meta


if __name__ == '__main__':
    t = perf_counter()
    for student in SEEDS[:1]:
        a,b,m = prepare(student)
        print(b.shape, a[0][-1].submit(0), m['source'], perf_counter()-t)
