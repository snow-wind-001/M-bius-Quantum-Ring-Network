"""Compute the exact paired survival law by map composition and a separate recurrence."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from mqr.studies.tidal_new import RESERVE
from mqr.studies.tidal_words import BLIND, OUT, WORDS

INDEX = WORDS + tuple(sorted(w for g in RESERVE for w in g))


def law(right: int, wrong: int, lost: int, n: int) -> Fraction:
    """Exact probability for n iid uniform queries of truly relative expressions."""
    if n < 1 or min(right, wrong, lost) < 0 or right+wrong+lost < 1:
        raise ValueError('Need a nonempty language and a positive length')
    return Fraction((right+wrong)**n+(right-wrong)**n, 2*(right+wrong+lost)**n)


def check(table: str, group: tuple) -> dict:
    ops = Counter()
    for k, row in enumerate(group[:2]):
        for t in row:
            i = 2*INDEX.index(t)
            ops[k, int(table[i]), int(table[i+1])] += 1
    r = sum(c for (j, a, b), c in ops.items() if a!=b and a==j)
    e = sum(c for (j, a, b), c in ops.items() if a!=b and a!=j)
    l = sum(ops.values())-r-e
    paths = Counter({(0, 0, 1): 1})
    exact = {}
    for n in range(1, 33):
        nxt = Counter()
        for (sign, x, y), count in paths.items():
            for (op, a, b), num in ops.items():
                nxt[sign^op, (a, b)[x], (a, b)[y]] += count*num
        paths = nxt
        p = Fraction(paths[0, 0, 1]+paths[1, 1, 0], sum(paths.values()))
        assert p==law(r, e, l, n)
        exact[n] = float(p)
    return dict(right=r, reversed=e, lost=l, exact=exact, primary=(exact[8]+exact[32])/2)


def main() -> None:
    f = OUT/'tidal_maps.json'
    d = json.loads(f.read_bytes())
    out = {}
    for arm, students in d['record'].items():
        tables = {stages[-1]['table'] for stages in students.values()}
        assert len(tables)==1
        table = tables.pop()
        out[arm] = {k: check(table, g) for k, g in (('fresh', RESERVE), ('previous', BLIND))}
        s = out[arm]['fresh']
        print(arm, s['right'], s['reversed'], s['lost'], s['primary'])
    ref = out['inject']['fresh']
    assert ref==out['outer']['fresh']==out['explicit']['fresh']
    result = dict(scores=out, source=sha256(Path(__file__).read_bytes()).hexdigest(),
                  evidence=sha256(f.read_bytes()).hexdigest())
    path = OUT/'tidal_law.json'
    text = json.dumps(result, allow_nan=False)+'\n'
    if path.exists():
        assert text==path.read_text()
    else:
        path.write_text(text)


if __name__=='__main__':
    main()
