"""E13 exact finite checks. No fitted weights or experiment logs."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
import json
from math import comb
from pathlib import Path

OUT = Path(__file__).with_name('results')/'harbor_theory.json'
# Here a set bit k in a law integer means that k positives yield a positive label.
MAJ, EXACT, PARITY = 12, 4, 10
NAMES = {MAJ: 'majority', EXACT: 'exactly_two', PARITY: 'product'}
ALL = (1 << 32)-1
AXES = tuple(sum(1 << z for z in range(32) if z & (1 << j)) for j in range(5))
SCOPES = tuple(combinations(range(5), 3))
PAIRS = tuple(combinations(range(32), 2))


def programs(rights: int) -> tuple:
    """An unsigned selection is three (slot, axis) tuples. Right axis is 1."""
    return tuple(tuple(zip(scope, roles)) for scope in SCOPES
                 for roles in product(range(2), repeat=3) if sum(roles) == rights)


@lru_cache(None)
def bins(selection: tuple, o: int) -> tuple[int, ...]:
    """Four 32-bit indicator columns indexed by count. A set orientation bit reverses right."""
    a, b, c = [AXES[k] ^ (ALL if r and o & (1 << k) else 0) for k, r in selection]
    n0, n3 = (a | b | c) ^ ALL, a & b & c
    n2 = ((a & b) | (a & c) | (b & c)) ^ n3
    return n0, ALL ^ n0 ^ n2 ^ n3, n2, n3


def labels(selection: tuple, o: int, law: int) -> int:
    return sum(mask for k, mask in enumerate(bins(selection, o)) if law & (1 << k))


def aliases() -> dict:
    """Signed-table uniqueness on a fixed layout with a known count of right axes."""
    report = {}
    for r in range(4):
        programs_r = programs(r)
        identified = Counter()
        for o in range(32):
            groups = Counter(labels(p, o, law) for p in programs_r for law in range(1, 15))
            for op in range(1, 15):
                identified[op] += sum(groups[labels(p, o, op)] == 1 for p in programs_r)
        expected = 1 if r in (0, 3) else F(5, 8)
        for op in range(1, 15):
            correct = 0 if r in (1, 2) and op in (5, 10) else expected
            assert identified[op] == correct*len(programs_r)*32
        report[r] = dict(signed_hypotheses=14*len(programs_r),
                         unique={name:float(F(identified[op], len(programs_r)*32))
                                 for op, name in NAMES.items()})
    return report


def first_challenge() -> dict:
    """Maximize conflict against six equally likely inside-to-outside swaps."""
    out = {}
    for r in range(4):
        initial = programs(r)[0]
        changed = [tuple((dest if k == drop else k, role) for k, role in initial)
                   for drop, dest in product(range(3), (3, 4))]
        opt = Counter()
        random_hits = 0
        for o in range(32):
            old = labels(initial, o, MAJ)
            alternative = [old ^ labels(other, o, MAJ) for other in changed]
            scores = [sum(((v >> a) ^ (v >> b)) & 1 for v in alternative) for a, b in PAIRS]
            best = max(scores)
            assert best == 4+(o >> 3).bit_count()*int(r in (1, 2))
            opt[best] += 1
            random_hits += sum(scores)
        out[r] = dict(best_hit_counts=dict(opt), optimum=str(F(sum(k*n for k, n in opt.items()), 32*6)),
                      random=str(F(random_hits, 32*6*len(PAIRS))))
    return out


def random_gate(matches: tuple[int, ...]) -> F:
    """At least seven of eight. Integrate over layouts before four independent draws."""
    total = len(matches)*comb(32, 2)
    two = F(sum(comb(m, 2) for m in matches), total)
    one = F(sum(m*(32-m) for m in matches), total)
    return two**4+4*two**3*one


def monitor() -> dict:
    """Search all competitors of each true program, fixing its scope by slot symmetry."""
    report = {}
    for op in (MAJ, EXACT):
        entries = {}
        for r in range(4):
            space = programs(r)
            truth = [labels(space[0], o, op) for o in range(32)]
            worst_gate, worst_acc = F(0), F(0)
            for p, candidate in product(space, range(1, 15)):
                if p == space[0] and candidate == op:
                    continue
                matches = tuple(32-(truth[o] ^ labels(p, o, candidate)).bit_count() for o in range(32))
                assert all(m == 32 or m <= 28 for m in matches)
                worst_gate = max(worst_gate, random_gate(matches))
                worst_acc = max(worst_acc, F(sum(matches), 1024))
            assert worst_gate == random_gate((28,)) and worst_acc == F(7, 8)
            entries[r] = dict(wrong_checked=len(space)*14-1, worst_gate=float(worst_gate),
                              worst_acc=float(worst_acc))
        report[NAMES[op]] = entries
    return dict(by_target=report, majority_vs_exact=str(random_gate((28,))),
                distinct_slot_keep_two=str(random_gate((24,))),
                same_slot_two_axes=str(random_gate((32, 16, 16, 16))),
                first_pair_law_conflict=str(F(4*28, len(PAIRS))))


def pure_witness() -> dict:
    """Candidate ABC. Rotate the old minority, fixing both outsiders negative."""
    pairs = [(31, 31 ^ (7 ^ (1 << j))) for j in (0, 1, 2, 0)]
    # Orientations are irrelevant once every segment uses the same effective axis.
    words = [labels(p, 0, MAJ) for p in programs(0)]
    errors = Counter()
    for pred in words:
        if pred == words[0]:
            continue
        n = sum(((pred ^ words[0]) >> x) & 1 for pair in pairs for x in pair)
        errors[n] += 1
        errors[8-n] += 1
    assert sum(errors.values()) == 18 and min(errors) >= 2
    return dict(pairs=pairs, wrong_errors=dict(errors))


def role_witness() -> dict:
    """Known three slots and mixed axes. Cover up to two changed roles without their labels."""
    report = {}
    for r in (1, 2):
        masks = programs(r)[:3]
        by_layout = {}
        for o in range(8):
            p, a, b = (labels(t, o, MAJ) for t in masks)
            differences = (p ^ a, p ^ b)
            visible = sum(1 << j for j, d in enumerate(differences) if d)
            for target in (0, visible):
                match = ALL
                for j, d in enumerate(differences):
                    match &= d if target & (1 << j) else ALL ^ d
                eligible = [i for i in range(32) if match & (1 << i)]
                assert len(eligible) >= 8
                # The complement has the opposite candidate prediction.
                i = eligible[0]
                assert 31-i in eligible
                by_layout[o, bool(target)] = (visible, tuple(((d >> i) & 1)+((d >> (31-i)) & 1)
                                                           for d in differences))
        counts = [0, 0, 0, 0]
        any_bad = 0
        for sequence in product(range(8), repeat=4):
            seen = 0
            errors = [0, 0]
            for o in sequence:
                visible = by_layout[o, False][0]
                cover = bool(visible & ~seen)
                _, misses = by_layout[o, cover]
                if cover:
                    seen |= visible
                errors = [n+k for n, k in zip(errors, misses)]
            accepted = [n <= 1 for n in errors+[8-x for x in errors]]
            counts = [v+int(hit) for v, hit in zip(counts, accepted)]
            any_bad += any(accepted)
        assert counts == [16, 16, 0, 0] and any_bad == 31
        report[r] = dict(layout_sequences=8**4, mistakes_by_rival=counts, any_mistake=any_bad)
    return report


def gap_checks() -> dict:
    """Two-error lead over all other signed tables on the same three inputs."""
    out = {}
    for op in (MAJ, EXACT, PARITY):
        needed = tuple(2*int((op ^ (1 << k)) in range(1, 15)) for k in range(4))
        for counts in product(range(4), repeat=4):
            def gap(law):
                return sum(n for k, n in enumerate(counts) if (law ^ op) & (1 << k))
            ok = all(gap(l) >= 2 for l in range(1, 15) if l != op)
            assert ok == all(n >= m for n, m in zip(counts, needed))
        out[NAMES[op]] = needed
    return out


def report() -> dict:
    return dict(scope='Ideal 32-row layouts and signed laws. No training records or real acceptance claims.',
                bit_convention='orientation bit 1 reverses the right sign; table bit k means positive',
                layouts=aliases(), directed=first_challenge(), monitor=monitor(),
                pure_coverage=pure_witness(), mixed_coverage=role_witness(), necessary_gap=gap_checks())


if __name__ == '__main__':
    result = report()
    OUT.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n')
    print(result['layouts'], result['directed'])
    for key in ('monitor', 'pure_coverage', 'mixed_coverage', 'necessary_gap'):
        print(key, result[key])
