"""Finite E7 checks. No model, labels, network or third-party libraries are required."""
from __future__ import annotations

import json
import math
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path

SIGNS = (-1, 1)
CUBE = tuple(product(SIGNS, repeat=4))
ALL = (1 << len(CUBE)) - 1


def signature(predictions) -> int:
    """Bit i equals one iff the output at lexicographic input i is positive."""
    return sum((1 << i) for i, value in enumerate(predictions) if value == 1)


def families() -> dict[str, list[int]]:
    """Ordered programs, with duplicate truth functions retained for counting."""
    pair, boolean = [], []
    for i, j in permutations(range(4), 2):
        pair.append(signature(x[i] * x[j] for x in CUBE))
        for f in product(SIGNS, repeat=4):
            boolean.append(signature(f[2 * (x[i] > 0) + (x[j] > 0)] for x in CUBE))
    return dict(product=pair, signed_product=pair + [ALL ^ c for c in pair], boolean=boolean)


def adaptive_tree(words: list[int]) -> dict:
    """Search within the counting bound and replay every leaf of the certificate."""
    budget = (len(words) - 1).bit_length()
    positive = [sum(1 << j for j, word in enumerate(words) if (word >> i) & 1)
                for i in range(len(CUBE))]
    decisions = {}

    @lru_cache(None)
    def possible(active: int, remaining: int) -> bool:
        count = active.bit_count()
        if count <= 1:
            return True
        if count > (1 << remaining):
            return False
        # Try the most even informative split. Backtrack if either child fails.
        candidates = []
        for i, ones in enumerate(positive):
            yes = active & ones
            if yes and yes != active:
                candidates.append((abs(count - 2 * yes.bit_count()), i, yes))
        for _, i, yes in sorted(candidates):
            if possible(yes, remaining-1) and possible(active ^ yes, remaining-1):
                decisions[active, remaining] = i
                return True
        return False

    root = (1 << len(words)) - 1
    assert possible(root, budget)
    tree = {}
    depths = []
    for j, word in enumerate(words):
        active, history = root, ''
        while active.bit_count() > 1:
            index = decisions[active, budget - len(history)]
            tree[history] = index
            y = (word >> index) & 1
            active = active & positive[index] if y else active & ~positive[index]
            history += str(y)
        assert active == 1 << j and len(history) <= budget
        depths.append(len(history))
    assert len(tree) == len(words) - 1
    return dict(optimal_worst_case=budget, depth_histogram=dict(Counter(depths)),
                row_index_by_answer_prefix=tree)


def identifying_sets(words: list[int]) -> dict:
    """Exhaust all 65,536 observed subsets and derive the exact passive IID probability."""
    good = [0] * 17
    first = None
    for m in range(17):
        for chosen in combinations(range(16), m):
            mask = sum(1 << i for i in chosen)
            if len({code & mask for code in words}) == len(words):
                good[m] += 1
                if first is None:
                    first = chosen
    guaranteed = min(m for m, count in enumerate(good) if count == math.comb(16, m))
    # Each distinct support of size m admits exactly m! S(n,m) histories.
    onto = [1] + [0] * 16
    iid = {}
    earliest = None
    for draws in range(1, 101):
        onto = [0] + [m * (onto[m-1] + onto[m]) for m in range(1, 17)]
        assert sum(math.comb(16, m) * n for m, n in enumerate(onto)) == 16**draws
        count = sum(a*b for a, b in zip(good, onto))
        if earliest is None and 20*count >= 19*16**draws:
            earliest = draws
        if draws in (4, 7, 8, 12, 16, 24, 32, 64):
            iid[draws] = count / 16**draws
    return dict(number_identifying_by_distinct_size=good, witness=list(first),
                minimum_fixed=len(first), guaranteed_distinct=guaranteed,
                iid_all_identified=iid, first_iid_draws_at_95_percent=earliest)


def quartet_counts(words: list[int]) -> dict:
    """An E6 orientation fixes x3=a*x1 and x4=b*x2, leaving four choices."""
    masks = []
    for a, b in product(SIGNS, repeat=2):
        mask = sum(1 << i for i, x in enumerate(CUBE) if x[2] == a*x[0] and x[3] == b*x[1])
        assert mask.bit_count() == 4
        masks.append(mask)
    assert sum(masks) == ALL
    return {m: dict(Counter(len({word & sum(subset) for word in words})
                            for subset in combinations(masks, m))) for m in range(1, 5)}


def evaluation_subset(words: list[int]) -> dict:
    """Separate each of rules 8..19 from all rivals, including non-targets."""
    axes = ((0, 1), (2, 3))
    crossed = ((0, 3), (2, 1))
    targets = [signature((x[i]*x[j], -x[i]*x[j], min(x[i], x[j]), max(x[i], x[j]))[op]
                         for x in CUBE)
               for pairs, ops in ((axes, range(2)), (crossed, range(4)))
               for op in ops for i, j in pairs]
    assert len(set(targets)) == 12 and set(targets) < set(words)
    differences = sorted({target ^ v for target in targets for v in words if target != v},
                         key=int.bit_count)
    good = [mask for mask in range(ALL + 1) if all(mask & diff for diff in differences)]
    witness = min(good, key=int.bit_count)
    counts = Counter(mask.bit_count() for mask in good)
    assert min(counts) == 7 and counts[7] == 48
    restricted = identifying_sets(targets)
    assert restricted['minimum_fixed'] == 4
    return dict(rule_8_to_19_words=targets, against_all_counts=dict(counts),
                against_all_witness=[i for i in range(16) if witness & (1 << i)],
                restricted_to_12=restricted)


def error_examples() -> dict:
    """Verify product-error identity without independent error assumptions."""
    for a in range(16):
        for b in range(16):
            count = (a ^ b).bit_count()
            assert count == a.bit_count() + b.bit_count() - 2 * (a & b).bit_count()
            assert abs(a.bit_count() - b.bit_count()) <= count
            assert count <= min(a.bit_count()+b.bit_count(), 8-a.bit_count()-b.bit_count())
    # All individual old skills are perfect on the restricted sample.
    # Both product explanations agree there and conflict on its complement.
    visible = [x for x in CUBE if x[0]*x[2] == x[1]*x[3]]
    agree = lambda x: x[0]*x[1] == x[2]*x[3]
    assert len(visible) == 8 and all(map(agree, visible))
    assert sum(map(agree, CUBE)) == 8
    return dict(biased_sample_size=len(visible), sample_disagreements=0,
                uniform_cube_disagreements=8, verified_pairs_of_four_bit_error_masks=256)


def main() -> None:
    result = dict(rows=CUBE, convention='negative=0, positive=1, zero-based lexicographic rows',
                  finite_checks=error_examples())
    for name, programs in families().items():
        words = sorted(set(programs))
        counts = Counter((u ^ v).bit_count() for u, v in combinations(words, 2))
        distance = min(counts)
        assert sum(counts.values()) == math.comb(len(words), 2)
        stats = identifying_sets(words)
        summary = dict(programs=len(programs), functions=len(words),
                       distances=dict(sorted(counts.items())), minimum_distance=distance,
                       guaranteed_corrections=(distance-1)//2, fixed=stats,
                       adaptive=adaptive_tree(words), quartets=quartet_counts(words))
        result[name] = summary
        print(name, len(words), distance, stats)
    assert [result[k]['functions'] for k in families()] == [6, 12, 70]
    assert [result[k]['minimum_distance'] for k in families()] == [8, 8, 4]
    assert [result[k]['fixed']['minimum_fixed'] for k in families()] == [3, 4, 8]
    assert result['boolean']['fixed']['number_identifying_by_distinct_size'][8] == 184
    assert result['boolean']['quartets'] == {1: {16: 4}, 2: {38: 4, 64: 2}, 3: {70: 4}, 4: {70: 1}}
    result['evaluation_subset'] = evaluation_subset(sorted(set(families()['boolean'])))
    target = Path(__file__).with_name('results') / 'compose_limits.json'
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
