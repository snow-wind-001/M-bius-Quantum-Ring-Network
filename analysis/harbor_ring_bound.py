"""Exact finite-state and missing-observation bounds for E34, without stream simulation."""
from collections import Counter
from itertools import combinations
from math import comb, log2
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent/'results/harbor_ring_bound.json'
WEIGHTS = (0,1,2,3,6,10)


def signs() -> list[int]:
    """Count valid interleavings, ordered B_i then W_i in each of 36 pairs."""
    states = Counter({(0,0,0):1})
    for _ in range(36):
        after = Counter()
        for (b,w,n),freq in states.items():
            for x in range(2):
                for y in range(2):
                    if b+x<=6 and w+y<=6:
                        after[b+x,w+y,n+x*(1-w%2)] += freq
        states = after
    result = [states[6,6,n] for n in range(7)]
    assert sum(result)==comb(36,6)**2
    return result


def distributions() -> list[list[int]]:
    counts = []
    for n in range(7):
        possible = Counter((2*sum(c)-sum(WEIGHTS))%17 for c in combinations(WEIGHTS,n))
        counts.append([possible[d] for d in range(17)])
    assert min(counts[3])>0
    return counts


def bounds() -> dict:
    lanes = signs()
    hist = distributions()
    optima = []
    total = np.zeros(17)
    for count,vals in zip(lanes,hist):
        p = np.array(vals)/sum(vals)
        yes = np.array([sum(p[(s-q)%17] for s in range(8)) for q in range(17)])
        optima.append(float(np.maximum(yes,1.-yes).mean()))
        total += p*count/sum(lanes)
    yes = np.array([sum(total[(s-q)%17] for s in range(8)) for q in range(17)])
    oracle = float(np.average(optima,weights=lanes))
    assert oracle<.80
    return dict(sign_count=lanes,phase_count=hist,conditional_best=optima,
                with_lane_schedule=oracle,without_schedule=float(np.maximum(yes,1.-yes).mean()),
                states=17**6,min_bits=(17**6-1).bit_length(),bits=6*log2(17),
                conditional_marginal=total.tolist(),query_gap=2/17)


def main() -> None:
    result = dict(bounds(),source=sha256(Path(__file__).read_bytes()).hexdigest())
    if OUTPUT.exists():
        assert result==json.loads(OUTPUT.read_text())
    else:
        with OUTPUT.open('x') as f:
            json.dump(result,f,indent=2)
    print(result)


if __name__=='__main__':
    main()
