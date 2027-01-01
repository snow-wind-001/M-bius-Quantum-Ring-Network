"""E9 exact reference calculations on eight pairs. No model or training data."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
from math import comb, factorial, prod
from pathlib import Path

import numpy as np

Shape = tuple[int, ...]
State = tuple[tuple[int, int], ...]
CUTS = tuple(1+sum(1 << j for j in c) for c in combinations(range(1, 8), 3))
FULL = (1 << 16)-1
SEPARATED = (1,)*8
OUTPUT = Path(__file__).with_name('results') / 'weave_theory.json'


def partitions(n: int = 8, start: int = 1):
    """Yield nondecreasing integer partitions, measured in latent clusters."""
    if n == 0:
        yield ()
    for size in range(start, n+1):
        for rest in partitions(n-size, size):
            yield (size,) + rest


@lru_cache(None)
def refinements(shape: Shape) -> Counter:
    """Refine any fixed representative by each of the 35 unoriented cuts."""
    out = Counter()
    for cut in CUTS:
        child = []
        for size in shape:
            n = (cut & ((1 << size)-1)).bit_count()
            child.extend(v for v in (n, size-n) if v)
            cut >>= size
        out[tuple(sorted(child))] += 1
    return out


def histories() -> list[Counter]:
    """Exactly count unordered t-subsets by cluster signature multiplicities."""
    layers = [Counter({(8,): 1})]
    for t in range(35):
        new = Counter()
        for shape, count in layers[-1].items():
            for child, mult in refinements(shape).items():
                choices = mult-t*int(child == shape)
                assert choices >= 0
                new[child] += choices*count
        assert all(n % (t+1) == 0 for n in new.values())
        layers.append(Counter({s: n//(t+1) for s, n in new.items() if n}))
        assert sum(layers[-1].values()) == comb(35, t+1)
    return layers


def compatible(shape: Shape) -> int:
    """Number of pairings consistent with complete signs, without geometric priors."""
    return prod(prod(range(1, 2*m, 2)) for m in shape)


@lru_cache(None)
def restricted(mask: int) -> int:
    """Perfect matching count with distance-one edges removed from a 4-bit cube."""
    if not mask:
        return 1
    first = mask & -mask
    i = first.bit_length()-1
    rest = mask ^ first
    return sum(restricted(rest ^ (1 << j)) for j in range(i+1, 16)
               if (rest >> j) & 1 and (i ^ j).bit_count() >= 2)


def restricted_counts() -> tuple[dict, list[Fraction]]:
    """Uniform over all legal matchings, then uniform over blocks of a given shape."""
    hist = {r: Counter() for r in range(2, 17, 2)}
    unique = []
    for mask in range(1, FULL+1):
        size = mask.bit_count()
        if size % 2:
            continue
        n = restricted(mask)
        hist[size][n] += 1
        if size == 4 and n == 1:
            unique.append(mask)
    assert len(unique) == 792 and restricted(FULL) == 187249
    assert all(min(hist[r]) >= 2 for r in range(6, 17, 2))

    @lru_cache(None)
    def ways(mask: int, k: int) -> int:
        if k == 0:
            return restricted(mask)
        if mask.bit_count() == 4:
            return int(restricted(mask) == 1)
        count = sum(ways(mask ^ block, k-1) for block in unique if (block & mask) == block)
        assert count % k == 0
        return count//k

    p = []
    details = []
    for k in range(5):
        partitions_of_edges = factorial(8)//(2**k*factorial(k)*factorial(8-2*k))
        numerator = ways(FULL, k)
        denominator = restricted(FULL)*partitions_of_edges
        p.append(Fraction(numerator, denominator))
        details.append(dict(four_row_blocks=k, unique=numerator, total=denominator))
    return dict(valid_matchings=restricted(FULL), induced_subsets_by_vertex_count={
        r: dict(subsets=sum(v.values()), unique=v[1], impossible=v[0], minimum=min(v))
        for r, v in hist.items()}, unique_given_shape=details), p


def candidate_count(shape: Shape) -> int:
    """Coefficient of x^4 in the product of even-positive block polynomials."""
    coefficients = [1, 0, 0, 0, 0]
    for m in shape:
        coefficients = [sum(coefficients[k-j]*comb(2*m, 2*j) for j in range(min(m,k)+1))
                        for k in range(5)]
    return coefficients[4]


def fixed(shape: Shape) -> int:
    """Exact nonadaptive budget with known balance and no forbidden old classes."""
    return 16-len(shape)-int(1 in shape)


@lru_cache(None)
def adaptive(state: State, positives: int) -> tuple[int, int]:
    """Feasible extensions and optimal worst-case additional queries.

    Each entry is (number of unasked rows, required parity of positive count).
    Unknown matching, known balance, no geometry or class-exclusion prior.
    """
    if positives < 0 or positives > sum(r for r, _ in state):
        return 0, 0
    if not state:
        return 1, 0
    best, count = 17, None
    for block in sorted(set(state)):
        r, parity = block
        other = list(state)
        other.remove(block)
        branches = []
        for y in (0, 1):
            if r == 1 and parity != y:
                continue
            after = other + ([(r-1, parity ^ y)] if r > 1 else [])
            number, depth = adaptive(tuple(sorted(after)), positives-y)
            if number:
                branches.append((number, depth))
        subtotal = sum(n for n, _ in branches)
        if subtotal <= 1:
            return subtotal, 0
        assert count is None or count == subtotal
        count = subtotal
        if len(branches) == 2:
            best = min(best, 1+max(d for _, d in branches))
    assert count and best < 17
    return count, best


def stopping_times() -> dict:
    """Ask fixed distinct cluster representatives until all 4 of either sign seen."""
    histogram = Counter()
    for plus in combinations(range(8), 4):
        minus = [i for i in range(8) if i not in plus]
        histogram[1+min(max(plus), max(minus))] += 1
    return dict(histogram=dict(histogram), mean=sum(k*n for k, n in histogram.items())/70)


def normalized_preconditioner(a: np.ndarray) -> np.ndarray:
    """Reference symmetric normalization of I+9(D+A) for nonnegative affinities."""
    a = np.asarray(a, dtype=float)
    if (a.ndim != 2 or a.shape[0] != a.shape[1] or not np.array_equal(a, a.T)
            or not np.isfinite(a).all() or (a < 0).any()):
        raise ValueError('Expected symmetric nonnegative finite affinity')
    b = np.eye(len(a))+9*(np.diag(a.sum(axis=1))+a)
    diagonal = np.sqrt(np.diag(b))
    return b / np.outer(diagonal, diagonal)


def adverse_example() -> dict:
    """Two rows from distinct clusters get the same 15 old votes and then disagree."""
    old = [cut for cut in CUTS if cut & 2]
    new = [cut for cut in CUTS if not cut & 2]
    assert len(old) == 15 and len(new) == 20
    p = normalized_preconditioner(np.array([[0., 1.], [1., 0.]]))
    propagated = p @ np.array([1., 0.])
    return dict(colliding_old_classes=len(old), disagreeing_remaining_classes=len(new),
                eigenvalues=np.linalg.eigvalsh(p).round(12).tolist(),
                update=propagated.tolist(), next_row_target=-1)


def ideal_eight() -> dict:
    """Uniform fixed 8-row purchases. Compare a perfect or stale pair graph to identity."""
    counts = Counter()
    for subset in combinations(range(16), 8):
        selected = set(subset)
        # XOR by 3 pairs all vertices at allowed distance two.
        inferred = sum((r ^ 3) not in selected for r in subset)
        counts[inferred] += 1
    frequency = Fraction(sum(k*n for k, n in counts.items()), 16*comb(16, 8))
    assert frequency == Fraction(4, 15)
    base = Fraction(3, 4)
    before = base + frequency/2
    assert before == Fraction(53, 60)
    # Number of completions containing a fixed old edge, minus the old matching.
    keep = {}
    for i, j in combinations(range(16), 2):
        distance = (i ^ j).bit_count()
        if distance >= 2:
            n = restricted(FULL ^ (1 << i) ^ (1 << j))-1
            assert keep.setdefault(distance, n) == n
    denominator = restricted(FULL)-1
    retained = Fraction(max(keep.values()), denominator)
    agree_upper = (3+4*retained)/7
    gap = frequency*(agree_upper-Fraction(1, 2))
    assert gap == Fraction(-872, 175545)
    return dict(unbought_partners_histogram=dict(counts), total_subsets=sum(counts.values()),
                expected_inferred_fraction=str(frequency), identity=str(base),
                perfect=str(before), stale_keep_numerators=keep,
                stale_keep_denominator=denominator, stale_agreement_upper=str(agree_upper),
                stale_minus_identity_upper=str(gap), stale_accuracy_upper=float(base+gap))


def ideal_edges(t: int) -> dict:
    """Exact threshold counts for complete historical votes on every row."""
    # (1.9**s) * (.1**(t-s)) >= 15 is the exact integer test below.
    accepted = [s for s in range(t+1) if 19**s >= 15 * 10**t]
    hits = sum(comb(15, s)*comb(20, t-s) for s in accepted)
    wrong = Fraction(hits, comb(35, t))
    return dict(min_same=min(accepted) if accepted else None,
                true_pairs_active=t in accepted, per_false_edge_subsets=hits,
                expected_false_edges=float(112*wrong),
                probability_any_false_upper=min(1., float(28*wrong)))


def report() -> dict:
    """Construct exact counts, with decimal expectations only for readability."""
    layout, probs = restricted_counts()
    designs = []
    for shape in partitions():
        k, depth = adaptive(tuple((2*m, 0) for m in shape), 8)
        assert k == candidate_count(shape) and depth == fixed(shape)
        designs.append(dict(shape=shape, compatible_pairings=compatible(shape),
                            next_signed_targets=k, preselected=fixed(shape), adaptive=depth))
    result = []
    for t, layer in enumerate(histories()):
        n = comb(35, t)
        collisions = sum(c*sum(comb(m, 2) for m in s) for s, c in layer.items())
        assert collisions == 28*comb(15, t)
        unique = layer[SEPARATED]
        if t >= 8:
            assert unique == n-collisions
        geometry = sum(probs[s.count(2)]*c for s, c in layer.items() if max(s) <= 2)/n
        assert unique/n <= float(geometry) <= 1
        singles = sum(c*s.count(1) for s, c in layer.items())
        assert singles == 8*sum((-1)**j*comb(7,j)*comb(comb(7-j, 3-j) if j <= 3 else 0, t)
                                for j in range(8))
        result.append(dict(t=t, subsets=n, signature_unique=unique, p_signature_unique=unique/n,
                           uniform_valid_prior_unique=str(geometry),
                           p_uniform_valid_prior_unique=float(geometry),
                           expected_unresolved_cluster_pairs=collisions/n, mean_identified=singles/n,
                           mean_compatible_unrestricted=sum(c*compatible(s) for s, c in layer.items())/n,
                           mean_minimax_unknown_exclusion=(sum(c*fixed(s) for s, c in layer.items())/n
                                                           if t < 35 else None),
                           counts_by_shape={''.join(map(str, s)): count for s, count in layer.items()}))
    assert [result[t]['signature_unique'] for t in (2, 3, 4, 5)] == [0, 840, 22050, 245070]
    for row in result:
        row['complete_vote_graph'] = ideal_edges(row['t'])
    late = sum(Fraction(28*ideal_edges(t)['per_false_edge_subsets'], comb(35, t))
               for t in range(16, 24))
    return dict(cut_classes=len(CUTS), geometry=layout, layers=result, minimax=designs,
                stop=stopping_times(), adverse=adverse_example(), ideal_eight=ideal_eight(),
                probability_any_false_before_lessons_17_to_24_upper=float(late),
                scope=['Complete and correct old labels, opaque cues, unsigned cuts sampled without '
                       'replacement, independent fair sign orientation.',
                       'Only the geometry column assumes a uniform prior on all matchings that '
                       'avoid distance-one edges. Other pairing counts allow arbitrary matchings.',
                       'Query budgets assume known balance, no elimination of previous tasks by '
                       'the learner and no geometric restrictions. They concern exact recovery.'])


if __name__ == '__main__':
    data = report()
    OUTPUT.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n')
    for row in data['layers'][:9]:
        print(row['t'], row['p_signature_unique'], row['p_uniform_valid_prior_unique'],
              row['mean_minimax_unknown_exclusion'])
