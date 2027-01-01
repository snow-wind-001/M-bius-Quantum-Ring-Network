"""E11 finite identities for ideal compound queries. No learned model or logs."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import json
from math import comb, sqrt
from pathlib import Path

OUTPUT = Path(__file__).with_name('results') / 'stride_theory.json'
EDGES = tuple((i, j) for i, j in combinations(range(10), 2) if i//2 != j//2)
SCOPES = tuple(combinations(range(5), 2))
# Each integer is the column of negative signs after the all-positive reference.
FIXED = {6: (0, 18, 4, 13, 2, 7, 11, 8, 28, 0),
         7: (0, 27, 45, 1, 14, 2, 4, 8, 16, 32),
         8: (0, 1, 2, 4, 8, 16, 32, 64, 15, 51)}


def answer(x: int, edge: tuple[int, int], sign: int) -> int:
    """Axis bit 2i is upper, 2i+1 right. A set bit means negative."""
    a, b = edge
    return sign*(-1)**(((x >> a) ^ (x >> b)) & 1)


def axes(order: int, orientation: int) -> int:
    """Each of 32 layouts has 32 black orders. Bit 1 means a negative sign."""
    return sum((((order >> j) & 1) << (2*j)) |
               ((((orientation ^ order) >> j) & 1) << (2*j+1)) for j in range(5))


def history_checks() -> dict:
    """Check missing required slots, terminal capacity and one-window aliases."""
    states = set()
    full = set()
    pairs = 0
    for o in range(32):
        xs = [axes(z, o) for z in range(32)]
        states.update(xs)
        words = {tuple(answer(x, e, 1) for e in EDGES) for x in xs}
        full.update(words)
        assert len(words) == 16
        observed = Counter()
        for edge, sign in product(EDGES, (-1, 1)):
            labels = tuple(answer(x, edge, sign) for x in xs)
            observed[labels] += 1
            for j in edge:
                bit = 1 << (j//2)
                for z in range(32):
                    if not z & bit:
                        assert labels[z] == -labels[z ^ bit]
                        pairs += 1
        assert len(observed) == 20 and set(observed.values()) == {4}
    assert len(states) == 1024 and len(full) == 512
    return dict(inputs=len(states), product_states=len(full), states_given_orientation=16,
                signed_vectors_per_board=20, aliases_per_vector=4, paired_involutions=pairs)


def adaptive_queries(edge: tuple[int, int], sign: int) -> list[tuple[int, int]]:
    """Simulate a binary tree. Only ask() can inspect the hidden signed edge."""
    transcript = []

    def ask(x: int) -> int:
        y = answer(x, edge, sign)
        transcript.append((x, y))
        return y

    polarity = ask(0)

    def contains(block: int) -> bool:
        return ask(3 << (2*block)) != polarity

    if contains(0):
        # Remaining endpoint in {1,2,3,4}. Two queries encode its index.
        mask = 0
        for k in range(2):
            x = sum(3 << (2*i) for i in range(1, 5) if (i-1) & (1 << k))
            mask |= int(ask(x) != polarity) << k
        scope = (0, 1+mask)
    else:
        # A star or triangle with three possible edges. Split 1 vs 2.
        star = contains(1)
        choices = [(i, j) for i, j in SCOPES if i and (i == 1) == star]
        for block in (2, 3):
            seen = contains(block)
            choices = [p for p in choices if (block in p) == seen]
            if len(choices) == 1:
                break
        scope, = choices
    found = tuple(2*k+int(ask(2 << (2*k)) != polarity) for k in scope)
    assert found == edge
    return transcript


def design_checks() -> dict:
    """Verify all paths, fixed teaching signatures and a one-known-endpoint design."""
    leaves = set()
    branching = {}
    lengths = Counter()
    for edge, sign in product(EDGES, (-1, 1)):
        path = adaptive_queries(edge, sign)
        prefix = ()
        for x, y in path:
            assert branching.setdefault(prefix, x) == x
            prefix += (y,)
        lengths[len(path)] += 1
        leaves.add(prefix)
    assert len(leaves) == 80 and leaves.isdisjoint(branching)
    fixed = {}
    for n, cols in FIXED.items():
        rows = [0]+[sum(((c >> k) & 1) << j for j, c in enumerate(cols)) for k in range(n-1)]
        classes = {tuple(answer(x, e, s) for x in rows) for e, s in product(EDGES, (-1, 1))}
        fixed[n] = dict(columns=cols, signatures=len(classes),
                        accuracy=str(Fraction(1, 2)+Fraction(len(classes), 160)))
    for atom in range(10):
        others = [j for j in range(10) if j//2 != atom//2]
        rows = [0]+[sum(1 << j for i, j in enumerate(others) if (i >> k) & 1) for k in range(3)]
        assert len({tuple(answer(x, (atom, j), s) for x in rows)
                    for j, s in product(others, (-1, 1))}) == 16
    return dict(adaptive_lengths=dict(lengths), adaptive_mean=str(Fraction(sum(map(len, leaves)), 80)),
                fixed=fixed, mean_accuracy_upper_five=.5+(32+48*(sqrt(5)-1)/4)/160,
                known_one_fixed=4, known_both_fixed=1)


def first_two_checks() -> dict:
    """Enumerate the 31 order differences and their ideal surviving hypotheses."""
    terms = tuple(((a, i), (b, j)) for a, b in SCOPES for i, j in product(range(4), repeat=2))
    counts = Counter()
    signatures = [0, 0, 0]
    for d in range(1, 32):
        # In each segment, both black axes flip together. White axes stay fixed.
        changed = {(k, a): (d >> k) & int(a < 2) for k, a in product(range(5), range(4))}
        ratios = [changed[i] ^ changed[j] for i, j in terms]
        distance = d.bit_count()
        assert sum(ratios) == 4*distance*(9-distance)
        x = axes(d, 0)
        for k, domain in enumerate((EDGES, [e for e in EDGES if 0 in e], [(0, 2)])):
            signatures[k] += len({(s, answer(x, e, s)) for e, s in product(domain, (-1, 1))})
        for edge in EDGES:
            ratio = int(answer(x, edge, 1) < 0)
            counts[ratios.count(ratio)] += 1
    k = min(counts)
    top = Fraction(49**2, k*(49**2+1)+(160-k)*2*49)
    return dict(zero_error_histogram=dict(counts), max_reset_posterior=float(top),
                ideal_identification=[str(Fraction(n, 31*size))
                                      for n, size in zip(signatures, (80, 16, 2))])


def full_rank(w: int) -> Fraction:
    """Probability of both independent orientation contrasts after w layouts."""
    if w < 2:
        return Fraction(0)
    q = Fraction(1, 2**(w-1))
    return (1-q)*(1-2*q)


def passive_checks() -> dict:
    """Two uniform distinct rows per independent board. No confidence stopping."""
    p = Fraction(comb(16, 2), comb(32, 2))
    table = []
    for w in range(1, 9):
        # Span of the contrasts has dimension 0, 1 or 2.
        size = 4**(w-1)
        n0 = 1
        n1 = 3*(2**(w-1)-1)
        n2 = size-n0-n1
        assert Fraction(n2, size) == full_rank(w)
        assert Fraction(3*n0+n1, size) == Fraction(6, 2**w)
        row = dict(windows=w, unique_upper=float(full_rank(w)))
        for h in (80, 320):
            extra = (h-8)*p**w
            row[str(h)] = dict(wrong_mean=float(Fraction(6, 2**w)+extra),
                               unique_lower=float(max(0, full_rank(w)-extra)))
        table.append(row)
    bounds = {}
    for h, cut in ((80, 4), (320, 5)):
        tail = sum(full_rank(w) for w in range(3, cut))+(h-8)*p**cut/(1-p)
        bounds[h] = [float(Fraction(13, 3)), float(Fraction(13, 3)+tail)]
    # For the seven-of-eight threshold only, not the entire publication gate.
    false_pass = p**4+4*(1-2*p)*p**3
    return dict(different_ratio_match=str(p), by_window=table,
                monitor_7_of_8=dict(wrong_axis_same_scope=1/16,
                                    different_black_support=float(false_pass)),
                expected_windows_until_unique_unbounded=bounds)


def old_edges(t: int) -> tuple[Fraction, ...]:
    """Count how many target endpoints have at least two old, correctly known neighbors."""
    n = [0, 0, 0]
    for a, b in product(range(8), repeat=2):
        rest = t-a-b
        if 0 <= rest <= 25:
            n[int(a >= 2)+int(b >= 2)] += comb(7, a)*comb(7, b)*comb(25, rest)
    assert sum(n) == comb(39, t)
    return tuple(Fraction(count, sum(n)) for count in n)


def order_checks() -> dict:
    """Uniform order of clean edges, without errors or rejected clean lessons."""
    for v in range(10):
        incident = [e for e in EDGES if v in e]
        assert len(incident) == 8
        assert all(set(e) & set(f) == {v} for e, f in combinations(incident, 2))
    by_time = [old_edges(t) for t in range(40)]
    average = tuple(sum(v)/40 for v in zip(*by_time))
    cost = sum(n*q for n, q in zip(average, (Fraction(32, 5), 4, 1)))
    return dict(order='none, one, both; exact accepted edges and local intersection only',
                snapshots={t: list(map(float, by_time[t])) for t in range(0, 33, 8)},
                average=list(map(str, average)), ideal_adaptive_mean=str(cost))


def report() -> dict:
    return dict(scope='Ideal signs and independent uniform layouts. No measured learner results.',
                history=history_checks(), designs=design_checks(), first_two=first_two_checks(),
                passive=passive_checks(), transfer=order_checks())


if __name__ == '__main__':
    result = report()
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print('Ideal designs', result['designs'])
    print('Two purchases', result['first_two'])
    print('After eight windows', result['passive']['by_window'][-1])
    print('Ideal local intersections', result['transfer'])
