"""E10 finite checks for late random access. Standard library only, no model runs."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import json
from math import comb, log2
from pathlib import Path
import random

OUTPUT = Path(__file__).with_name('results') / 'orbit_theory.json'
PAIRS = tuple(combinations(range(3), 2))
SINGLES = tuple(1 << i for i in range(6))
CROSS = tuple(tuple((1 << (2*a+i)) | (1 << (2*b+j))
                    for i, j in product(range(2), repeat=2)) for a, b in PAIRS)
PRODUCTS = sum(CROSS, ())


def word(order: int, orientation: int) -> int:
    """Six bits, axis 2b = upper and 2b+1 = right. 1 means positive."""
    out = 0
    for b in range(3):
        u = (order >> b) & 1
        r = u ^ (1-((orientation >> b) & 1))
        out |= (u+2*r) << (2*b)
    return out


def answer(x: int, mask: int) -> int:
    """Positive polarity. Negating a question negates both comparison labels."""
    return (-1)**((mask & ~x).bit_count())


def response(x: int, masks: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(answer(x, m) for m in masks)


def matched_checks() -> dict:
    """Enumerate all direction assignments, within-layout orders and white flips."""
    tested = 0
    for o, m, polarity in product(range(8), SINGLES+PRODUCTS, (-1, 1)):
        involved = [b for b in range(3) if m & (3 << (2*b))]
        for b in involved:
            pairs = {}
            for t, white in product(range(8), (0, 1)):
                reduced = t & ~(1 << b), white
                pairs.setdefault(reduced, []).append(polarity*answer(word(t, o), m))
            assert len(pairs) == 8 and all(sum(v) == 0 for v in pairs.values())
            tested += len(pairs)
    return dict(paired_involutions=tested, required_missing_accuracy=0.5,
                upper_by_number_of_fixed_retained_blocks=[
                    dict(blocks=n, supported=2*n+3*comb(n, 2),
                         max_accuracy=str(Fraction(15+2*n+3*comb(n, 2), 30))) for n in range(4)])


def syllabus(omissions: tuple[int, int, int]) -> tuple[int, ...]:
    return SINGLES+tuple(m for row, omit in zip(CROSS, omissions)
                         for j, m in enumerate(row) if j != omit)


def independent(masks: list[int]) -> bool:
    """Test whether a collection of parity queries has all joint outcomes."""
    pivots = {}
    for mask in masks:
        while mask and mask.bit_length() in pivots:
            mask ^= pivots[mask.bit_length()]
        if not mask:
            return False
        pivots[mask.bit_length()] = mask
    return True


def balanced_bases(queries: tuple[int, ...], n: int) -> list[list[int]]:
    """Find five n-query bases with each course used n/3 times. Certify by enumeration."""
    vectors = [sum(1 << b for b in range(3) if m & (3 << (2*b))) for m in queries]
    if n == 6:
        vectors = list(queries)
    for seed in range(1000):
        rng = random.Random(seed)
        use = [0]*15
        parts = []
        for _ in range(5):
            options = list(range(15))
            rng.shuffle(options)
            basis = []
            for idx in sorted(options, key=lambda j: use[j]):
                if use[idx] < n//3 and independent([vectors[k] for k in basis+[idx]]):
                    basis.append(idx)
                    use[idx] += 1
            if len(basis) != n:
                break
            parts.append(basis)
        if len(parts) == 5:
            assert use == [n//3]*15
            for part in parts:
                selected = tuple(vectors[i] for i in part)
                assert len({response(x, selected) for x in range(1 << n)}) == 1 << n
            return parts
    raise AssertionError('Need an explicit balanced cover')


def access_checks() -> dict:
    """Count distinct answers for every omission pattern and every orientation."""
    by_o = [[word(t, o) for t in range(8)] for o in range(8)]
    assert sorted(x for xs in by_o for x in xs) == list(range(64))
    by_count = [set(x for o, xs in enumerate(by_o) if o.bit_count() == k for x in xs)
                for k in range(4)]
    report = {}
    for omitted in product(range(4), repeat=3):
        q = syllabus(omitted)
        for queries, full, fixed in ((q, 64, 8), (q[6:], 32, 4)):
            assert len({response(x, queries) for x in range(64)}) == full
            assert all(len({response(x, queries) for x in xs}) == fixed for xs in by_o)
        report[''.join(map(str, omitted))] = {n: balanced_bases(q, n) for n in (3, 6)}
    assert [len(xs) for xs in by_count] == [8, 24, 24, 8]
    return dict(unconditional_states=64, known_orientations=8, products_only=[32, 4],
                conditional_on_count=[len(xs) for xs in by_count],
                entropy_given_orientation_count=3+.75*log2(3), balanced_bases=report)


def sphere_bound(n: int, states: int) -> Fraction:
    """Minimum mean coordinate error from the union bound for Hamming balls."""
    volume = 0
    total = 1 << n
    errors = 0
    for r in range(n):
        volume += comb(n, r)
        errors += max(0, total-states*volume)
    return Fraction(errors, n*total)


def distortion(n: int, representatives: list[int]) -> Fraction:
    """Uniform mean coordinate error of nearest terminal reconstruction."""
    return Fraction(sum(min((x ^ r).bit_count() for r in representatives)
                        for x in range(1 << n)), n*(1 << n))


def causal_three_bits() -> dict:
    """Three two-bit inputs in order. At most eight states at every block boundary."""
    mid = [4, 7, 1, 3, 6, 7, 1, 7, 0, 3, 3, 3, 0, 0, 0, 3]
    late = [[2, 0, 2, 2], [3, 0, 3, 3], [0]*4, [7, 6, 5, 4],
            [0, 0, 3, 0], [0]*4, [0, 0, 1, 0], [1, 0, 1, 1]]
    decode = [17, 22, 50, 10, 47, 46, 45, 44]
    errors = []
    for a, b, c in product(range(4), repeat=3):
        after_a = a
        after_b = mid[4*after_a+b]
        after_c = late[after_b][c]
        reconstructed = decode[after_c]
        errors.append(((16*a+4*b+c) ^ reconstructed).bit_count())
    assert sum(errors) == 76
    return dict(first='a', second=mid, third=late, decode=decode, total_errors=sum(errors),
                total_questions=384, mean_error=str(Fraction(sum(errors), 384)))


def finite_limits() -> list:
    """Tight state counts for terminal single-coordinate recovery at two error levels."""
    witnesses = {
        (3, 10): [0, 7, 1, 2, 3, 4], (3, 20): [0, 7, 1, 2],
        (6, 10): [8*i+b for i in range(8) for b in (0, 7)]+[8*i+b for i in range(5) for b in (1, 2)],
        (6, 20): [0, 7, 25, 30, 42, 45, 51],
    }
    results = []
    for (n, percent), reps in witnesses.items():
        allowed = Fraction(percent, 100)
        m = len(reps)
        assert len(set(reps)) == m and distortion(n, reps) <= allowed < sphere_bound(n, m-1)
        e = float(allowed)
        results.append(dict(n=n, error=percent, states=m, binary_bits=(m-1).bit_length(),
                            fano_bits=n*(1+e*log2(e)+(1-e)*log2(1-e)),
                            lower_at_one_fewer=str(sphere_bound(n, m-1)),
                            witness_error=str(distortion(n, reps)), representatives=reps))
    return results


def monitor_tail(per_window: int, windows: int, threshold: int) -> Fraction:
    """Exact chance under uniform sampling from 8 successes in 16 rows per board."""
    counts = Counter({0: 1})
    for _ in range(windows):
        after = Counter()
        for s, c in counts.items():
            for k in range(per_window+1):
                after[s+k] += c*comb(8, k)*comb(8, per_window-k)
        counts = after
    assert sum(counts.values()) == comb(16, per_window)**windows
    return Fraction(sum(c for s, c in counts.items() if s >= threshold), sum(counts.values()))


def report() -> dict:
    return dict(
        conventions=['task masks have ascending low bits A upper, A right, B upper, B right, '
                     'C upper, C right. Complementing the requested sign preserves all counts.',
                     'Omission digits index excluded axis pairs UU, UR, RU, RR in AB, AC, BC. '
                     'Basis indices start at 0. The first six tasks are singletons, then the '
                     'nine retained products in block-pair and axis order.',
                     'Finite witnesses address uniform single-axis queries only. The three-bit '
                     'streaming witness concatenates two-bit inputs with A first, high to low.',
                     'The clock is external. Neither learned readout accuracy nor cost is measured.'],
        matched=matched_checks(), access=access_checks(), finite=finite_limits(),
        streaming=causal_three_bits(), monitor_tail_14_of_16=str(monitor_tail(4, 4, 14)),
        bytes_per_example={f'float{8*size}': dict(single_block=64*size,
                           all_three=192*size, compact_after_close=64*size+2,
                           compact_recurrent_peak=64*size+5) for size in (4, 8)})


if __name__ == '__main__':
    result = report()
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print('Matched pairs:', result['matched']['paired_involutions'])
    print('Schedules:', len(result['access']['balanced_bases']))
    print('Minimum states:', [(r['n'], r['error'], r['states']) for r in result['finite']])
