"""E8 finite certificates over four perfect binary judgments. Standard library only."""
from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

CUBE = tuple(product((0, 1), repeat=4))
PAIRS = tuple(combinations(range(4), 2))
OPS = {9: 'eq', 6: 'xor', 8: 'and', 14: 'or'}
N = len(CUBE)
ALL = (1 << N) - 1
OUTPUT = Path(__file__).with_name('results') / 'factor_theory.json'


def word(i: int, j: int, code: int) -> int:
    """Truth vector, bit r = 1 for positive output on lexicographic input r."""
    return sum(((code >> (2*x[i]+x[j])) & 1) << r for r, x in enumerate(CUBE))


def labels() -> tuple[dict, dict]:
    """Deduplicate using the complete 16-row behavior. Names use 1-based axes."""
    full, targets = {}, {}
    for i, j in PAIRS:
        for code in range(16):
            f = word(i, j, code)
            name = f'{OPS.get(code, "table"+str(code))}({i+1},{j+1})'
            if code in (0, 15):
                name = 'constant-' if code == 0 else 'constant+'
            elif code in (3, 5, 10, 12):
                name = ('-' if code in (3, 5) else '') + 'x' + str(1+(i if code in (3, 12) else j))
            if code in OPS:
                targets[f] = (name, i, j, code)
            assert full.setdefault(f, name) == name
    assert len(set(full.values())) == len(full) == 70 and len(targets) == 24
    return full, targets


def masks() -> tuple[tuple, tuple]:
    """Index all 65536 subsets by size and membership, as packed Boolean arrays."""
    rows = [bytearray(1 << (N-3)) for _ in range(N)]
    sizes = [bytearray(1 << (N-3)) for _ in range(N+1)]
    for s in range(1 << N):
        pos, value = s >> 3, 1 << (s & 7)
        sizes[s.bit_count()][pos] |= value
        while s:
            bit = s & -s
            rows[bit.bit_length()-1][pos] |= value
            s ^= bit
    pack = lambda xs: tuple(int.from_bytes(x, 'little') for x in xs)
    return pack(rows), pack(sizes)


ROWS, SIZES = masks()


@lru_cache(None)
def hits(difference: int) -> tuple[int, int, int]:
    """Entry k-1 flags every subset intersecting the difference on at least k rows."""
    one = two = three = 0
    while difference:
        bit = difference & -difference
        row = ROWS[bit.bit_length()-1]
        one, two, three = one | row, two | (one & row), three | (two & row)
        difference ^= bit
    return one, two, three


def covers(targets: set[int], rivals: set[int]) -> dict:
    """Find minimum covers of multiplicity 1, 2 and 3 for all target-rival pairs."""
    distances = {u ^ v for u in targets for v in rivals if u != v}
    assert min(map(int.bit_count, distances)) == 4
    out = {}
    for k in (1, 2, 3):
        ok = (1 << (1 << N)) - 1
        for diff in distances:
            ok &= hits(diff)[k-1]
        counts = [(ok & size).bit_count() for size in SIZES]
        n = next(m for m, count in enumerate(counts) if count)
        smallest = ok & SIZES[n]
        certificate = (smallest & -smallest).bit_length()-1
        assert certificate.bit_count() == n
        assert all((diff & certificate).bit_count() >= k for diff in distances)
        out[k] = dict(minimum=n, optimal_count=counts[n],
                      witness=[r for r in range(N) if certificate & (1 << r)],
                      counts_by_size=counts)
    return out


def single_summary(targets: set[int], rivals: set[int]) -> dict:
    """Summarize all target-specific minima, retaining optimal design counts."""
    singles = [covers({t}, rivals) for t in sorted(targets)]
    summary = {}
    for k in (1, 2, 3):
        hist = Counter((s[k]['minimum'], s[k]['optimal_count']) for s in singles)
        summary[k] = [dict(minimum=n, optimal_designs=count, targets=num)
                      for (n, count), num in sorted(hist.items())]
    return summary


def score(target: int, g: int, cells: list[int]) -> tuple[Fraction, Fraction]:
    """Exact balanced accuracy and worst target-cell recall under uniform input."""
    correct = ALL ^ (target ^ g)
    recalls = [Fraction((correct & mask).bit_count(), mask.bit_count())
               for mask in (target, ALL ^ target)]
    cell = min(Fraction((correct & mask).bit_count(), 4) for mask in cells)
    return sum(recalls, Fraction()) / 2, cell


def target_checks(full: dict, targets: dict) -> tuple[dict, dict]:
    """Count every wrongly passing hypothesis. Check constructive 4/12-row designs."""
    results, wrong = {}, Counter()
    for f, (name, i, j, code) in targets.items():
        cells = [word(i, j, 1 << h) for h in range(4)]
        other = [t for t in range(4) if t not in (i, j)]
        slices = [sum(1 << r for r, x in enumerate(CUBE) if tuple(x[t] for t in other) == pair)
                  for pair in product((0, 1), repeat=2)]
        assert all(mask.bit_count() == 4 for mask in slices)
        for g in full:
            if g != f:
                assert all((mask & (g ^ f)).bit_count() >= 1 for mask in slices)
                assert all(((ALL ^ mask) & (g ^ f)).bit_count() >= 3 for mask in slices)
        scores = {g: score(f, g, cells) for g in full if g != f}
        p80 = sorted(full[g] for g, (b, c) in scores.items() if b >= Fraction(4, 5))
        p90 = [g for g, (b, c) in scores.items() if b >= Fraction(9, 10)]
        cell80 = [g for g, (b, c) in scores.items() if c >= Fraction(4, 5)]
        assert not p90 and not cell80
        best = max(b for b, _ in scores.values())
        if code in (6, 9):
            assert not p80 and best == Fraction(3, 4)
        else:
            alternative = 'eq' if code == 8 else 'xor'
            expected = [f'x{i+1}', f'x{j+1}', f'{alternative}({i+1},{j+1})']
            assert p80 == sorted(expected) and best == Fraction(5, 6)
        wrong.update(p80)
        results[name] = dict(best_wrong_balanced=str(best), wrong_at_80=p80,
                             wrong_at_90=len(p90), wrong_four_cell_80=len(cell80))
    assert sum(wrong.values()) == 36 and len(wrong) == 16
    return results, dict(wrong)


def main() -> None:
    full, targets = labels()
    h, t = set(full), set(targets)
    cases = dict(target24_vs_24=(t, t), target24_vs_70=(t, h), all70_vs_70=(h, h))
    summary = {name: dict(proposed=single_summary(u, v), fixed_design=covers(u, v))
               for name, (u, v) in cases.items()}
    expected = [(7, 172, 10, 92, 14, 28), (8, 220, 10, 56, 14, 8), (8, 184, 10, 56, 14, 8)]
    for data, reference in zip(summary.values(), expected):
        fixed = data['fixed_design']
        assert tuple(fixed[k][key] for k in (1, 2, 3)
                     for key in ('minimum', 'optimal_count')) == reference
    examples = {}
    for code, op in OPS.items():
        f = word(0, 1, code)
        examples[op] = {size: covers({f}, pool) for size, pool in ((24, t), (70, h))}
        assert examples[op][24][1]['minimum'] == 3
        assert examples[op][70][1]['minimum'] == 4
        assert examples[op][70][2]['minimum'] == 8
        assert examples[op][70][3]['minimum'] == 12
    for code, name in ((0, 'constant-'), (12, 'x1')):
        examples[name] = {70: covers({word(0, 1, code)}, h)}
    scores, passing = target_checks(full, targets)
    result = dict(
        convention='Rows 0..15 = binary x1x2x3x4. 1 denotes +1. Coordinates in names start at 1. '
                   'Cover keys 1, 2 and 3 specify minimum required disagreements per rival.',
        code_names=OPS, hypotheses=len(full), targets=len(targets), subsets=1 << N,
        summary=summary, examples=examples, score_checks=scores,
        wrong_at_80_target_counts=passing, wrong_pairs_checked=len(t)*(len(h)-1))
    OUTPUT.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n')
    print('Targets, hypotheses, wrong pairs, N80 wrong passes:',
          len(t), len(h), result['wrong_pairs_checked'], sum(passing.values()))
    for name, data in summary.items():
        print(name, data['proposed'])


if __name__ == '__main__':
    main()
