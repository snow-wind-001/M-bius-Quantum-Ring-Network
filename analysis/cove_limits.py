"""E36 finite-deck oracle: what does one binary answer actually identify?"""
from __future__ import annotations

from itertools import product
import json
import random

import numpy as np

from analysis.cove_score import deck, load, TESTS
from experiments import cove_trial as c

OUT = c.go.OUT / 'cove_limits.json'
SIGNS = list(product((-1, 1), repeat=2))


def oracle(y: np.ndarray) -> tuple:
    """Four counterfactual rows in (--,-+,+-,++) order. Check exact single-bit dependence."""
    if y.shape != (4, TESTS):
        raise ValueError('Expected four signs on the complete panel')
    flip_a, flip_b = y[0] != y[2], y[0] != y[1]
    if np.any(flip_a & flip_b) or np.any(y[3] != (y[0] ^ flip_a ^ flip_b)):
        raise ValueError('The answer also depends on the second bit')
    n, m = sorted([int(flip_a.sum()), int(flip_b.sum())])
    return n, m, TESTS-n-m


def main() -> None:
    cases, _ = deck()
    exam = {b.position_key() for b, _ in cases}
    overlap = moves = 0
    lock = c.manifest()
    # Reuse all four teacher rows for the same ratio and pair of axes, never a student vote.
    cache, totals = {}, []
    for seed in c.SEEDS:
        data = load(seed, lock)
        for k, (_, (a, b, _, _, style, ratio)) in enumerate(c.schedule(seed)):
            key = (a, b, style, ratio if style == 'mix' else None)
            if key not in cache:
                y = np.asarray([[c.label(board, pair, (a,b,u,v,style,ratio))
                                 for board,pair in cases] for u,v in SIGNS])
                cache[key] = oracle(y)
            n,m,ties = cache[key]
            totals.append(dict(seed=seed, index=k, style=style, minor=n, major=m, ties=ties,
                               zero=.5+.5*ties/TESTS, one=1.-.5*n/TESTS,
                               certain=int(1.-((n+1)//2)/TESTS >= .8)))
            for record in data.values():
                for g in range(2):
                    board = c.go.prefix(random.Random(seed*1000+2*k+g))
                    for step in record['log'][k]['moves'][g*16:g*16+16]:
                        overlap += int(board.position_key() in exam)
                        moves += 1
                        board.play(step[2])
                        board.play(step[3])
    assert not overlap
    report = {}
    for style in ('all', *c.STYLES):
        rows = [r for r in totals if style == 'all' or r['style'] == style]
        report[style] = dict(count=len(rows), both=sum(r['minor'] > 0 for r in rows),
                             guaranteed=sum(r['certain'] for r in rows),
                             zero=np.mean([r['zero'] for r in rows]),
                             one=np.mean([r['one'] for r in rows]),
                             worst_minor=min(r['minor'] for r in rows))
    result = dict(exam=TESTS, training=moves, overlap=overlap, summary=report, data=totals)
    if OUT.exists():
        assert result == json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1)
    print(report)


if __name__ == '__main__':
    main()
