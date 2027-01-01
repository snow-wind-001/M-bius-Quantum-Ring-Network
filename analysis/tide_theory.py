"""Finite E12 checks for ideal, observable old axes. No learning logs or fitted model."""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json
from math import comb
from pathlib import Path

OUT = Path(__file__).with_name('results')/'tide_theory.json'
MAPS = tuple(permutations(range(5)))
SUPPORTS = tuple(combinations(range(5), 3))
ROLES = tuple(product(range(2), repeat=3))


def image(scope: tuple, perm: tuple) -> int:
    return sum(1 << perm[j] for j in scope)


def parity(scope: int, diff: int) -> int:
    return (scope & diff).bit_count() % 2


def program(scope: tuple, role: tuple, perm: tuple) -> int:
    """Bit 2j denotes upper, bit 2j+1 right in segment j."""
    return sum(1 << (2*perm[j]+r) for j, r in zip(scope, role))


def crossed() -> dict:
    """Coverage of the old-support contrast, with independently uniform episode signs."""
    stages = {'swap': (1, 0, 2, 3, 4), 'three_cycle': (1, 2, 0, 3, 4),
              'four_cycle': (1, 2, 3, 0, 4)}
    coverage = {}
    for name, perm in stages.items():
        cnt = Counter()
        for scope, role in product(SUPPORTS, ROLES):
            before = image(scope, MAPS[0])
            after = image(scope, perm)
            if before == after:
                kind = 'identical' if program(scope, role, perm) == program(scope, role, MAPS[0]) else 'axes_only'
            else:
                kind = 'detected' if parity(before, before ^ after) else 'missed_scope'
            cnt[kind] += 1
        coverage[name] = dict(counts=dict(cnt), no_alarm_eight=comb(80-cnt['detected'], 8)/comb(80, 8))
    signatures = Counter(tuple(parity(image(c, MAPS[0]), image(c, p)) for c in SUPPORTS) for p in MAPS)
    sizes = {r: len(set(program(SUPPORTS[0], (1,)*r+(0,)*(3-r), p) for p in MAPS)) for r in range(4)}
    return dict(visibility=coverage, class_sizes=dict(Counter(signatures.values())), programs=sizes)


def initial_entropy() -> dict:
    """First-pair raw correlation. Symmetric independent sign noise scales all modes equally."""
    old = 7
    raw = {}
    for d in range(1, 32):
        clean = F(sum((-1)**parity(image(c, MAPS[0]), d) for c in SUPPORTS), 10)
        # Four axes per slot. Black flips with order, white never does.
        nuisance = F(sum((-1)**(sum((d >> j) & 1 for j, a in zip(c, cols) if a < 2))
                         for c in SUPPORTS for cols in product(range(4), repeat=3)), 640)
        assert nuisance == F(comb(5-d.bit_count(), 3), 10)
        raw[d] = dict(flat_active=nuisance, independent=(19*clean+nuisance)/20,
                      active=(19*(9*(-1)**parity(old, d)+clean)/10+nuisance)/20)
    one_change = [image(c, MAPS[0]) for c in SUPPORTS if (image(c, MAPS[0]) ^ old).bit_count() == 2]
    report = {}
    for mode in raw[1]:
        low = min(abs(r[mode]) for r in raw.values())
        masks = [d for d in raw if abs(raw[d][mode]) == low]
        n = sum(parity(old ^ a, d) for a in one_change for d in masks)
        report[mode] = dict(masks=masks, min_abs=str(low), one_change=str(F(n, len(masks)*6)))
    return report


def extend(basis: tuple, x: int) -> tuple | None:
    """Canonical span of parity contrasts. Each integer is a binary incidence row."""
    for b in basis:
        x = min(x, x ^ b)
    if not x:
        return None
    return tuple(sorted((x, *(min(t, x ^ t) for t in basis)), reverse=True))


def rank(rows) -> int:
    basis = ()
    for x in rows:
        basis = extend(basis, x) or basis
    return len(basis)


def coefficients(mixed: bool) -> dict:
    """Inclusion-exclusion over tied unsigned alternatives, grouping by row space."""
    masks = [program(c, r, MAPS[0]) for c in SUPPORTS for r in ROLES if sum(r) == int(mixed)]
    spans = {(): 1}
    for other in masks[1:]:
        future = defaultdict(int)
        for basis, weight in spans.items():
            larger = extend(basis, masks[0] ^ other)
            if larger is not None:
                future[basis] += weight
                future[larger] -= weight
            # If dependent, selecting and omitting this competitor cancel.
        spans = {b: w for b, w in future.items() if w}
    result = Counter()
    for b, weight in spans.items():
        projected = rank((x ^ (x >> 1)) & 0b0101010101 for x in b)
        result[len(b), projected] += weight
    return result


def passive(mixed: bool) -> dict:
    """Exact random paired survival, using the same 32-row board for both choices."""
    coef = coefficients(mixed)
    unique = []
    for w in range(1, 9):
        p = sum(t*F(2**(5-b)-1, 31)**w*F(1, 2**a)**(w-1) for (a, b), t in coef.items())
        unique.append(p)
    wait = F(1)
    for (a, b), t in coef.items():
        if a:
            q = F(2**(5-b)-1, 31)
            wait -= t*q/(1-q/F(2**a))
    assert sorted(unique) == unique and unique[0] == 0 and unique[-1] < 1
    return dict(coefficients=[[a, b, t] for (a, b), t in sorted(coef.items())],
                unique=list(map(float, unique)), expected_windows=float(wait),
                capped_windows=float(8-sum(unique[:7])))


def support_tree() -> dict:
    """Pure-axis identification by two rows per board, including unknown polarity."""
    leaves = []
    for c, sign in product(SUPPORTS, range(2)):
        scope = image(c, MAPS[0])
        # Use the common axis as the five effective input signs. A first row of
        # all positives reveals sign. Second asks whether position zero occurs.
        out = (sign, sign ^ parity(scope, 1))
        # Codes of omitted endpoints. First branch is a four-leaf star.
        cols = (0, 0, 1, 2, 3) if not scope & 1 else (0, 0, 0, 1, 2)
        for k in (0, 1):
            mask = sum(1 << i for i, val in enumerate(cols) if (val >> k) & 1)
            out += (sign ^ parity(scope, mask),)
        if scope & 1 and parity(scope, 1 << 3) != parity(scope, 1 << 4):
            out += (sign, sign ^ parity(scope, 1 << 1))
        leaves.append(out)
    assert len(set(leaves)) == 20 and not any(x[:4] in leaves for x in leaves if len(x) == 6)
    # Any informative first test gives a 4/6 split. Exhaust two simultaneous
    # linear tests for both children, not an unrestricted binary decision tree.
    maxima = []
    for d in range(1, 32):
        if d == 31:
            continue
        groups = [[image(c, MAPS[0]) for c in SUPPORTS if parity(image(c, MAPS[0]), d) == v]
                  for v in (0, 1)]
        possible = sum(max(sum(n == 1 for n in Counter((parity(h, i), parity(h, j))
                                                      for h in group).values())
                           for i, j in combinations(range(32), 2)) for group in groups)
        maxima.append(possible)
    assert max(maxima) == 6
    return dict(leaf_counts=dict(Counter(len(x)//2 for x in leaves)),
                max_second_window_identified_scopes=max(maxima), expected_windows=2.4)


def mixed_tree() -> dict:
    """Scope-only balanced contrasts, followed by orientation-contrast resolution."""
    scopes = tuple(image(c, MAPS[0]) for c in SUPPORTS)
    paths = {}
    for h in scopes:
        possible = scopes
        path = []
        while len(possible) > 1:
            diff = 7 if not path else min(range(1, 32), key=lambda d:
                abs(2*sum(parity(v, d) for v in possible)-len(possible)))
            obs = parity(h, diff)
            possible = [v for v in possible if parity(v, diff) == obs]
            path.append([diff, obs])
        paths[h] = path
    assert sorted(map(len, paths.values())) == [3]*6+[4]*4
    unique = [F(sum(len(p) <= w for p in paths.values()), 10)*(1-F(1, 2**(w-1)))**2
              for w in range(1, 9)]
    wait = sum(F(n)+F(4, 2**(n-1))-F(4, 3*4**(n-1)) for n in map(len, paths.values()))/10
    return dict(paths=paths, unique=list(map(float, unique)), expected_windows=float(wait),
                capped_windows=float(8-sum(unique[:7])))


def total_depth(n: int) -> int:
    """Minimum aggregate leaf depth for n equiprobable binary outcomes."""
    k = n.bit_length()
    return n*(k+1)-2**k


def shared_tree() -> dict:
    """Known reference scopes can be chosen. One fresh label pair per new question."""
    tests = [(c, d, sum(1 << i for i, p in enumerate(MAPS) if parity(image(c, p), d)))
             for c in SUPPORTS for d in range(1, 16)]

    def find(state: int):
        n = state.bit_count()
        if n == 1:
            return state.bit_length()-1
        goal = total_depth(48)+total_depth(72) if n == 120 else total_depth(n)-n
        for c, d, s in sorted(tests, key=lambda z: abs(2*(state & z[2]).bit_count()-n)):
            yes, no = state & s, state & ~s
            if not yes or not no or total_depth(yes.bit_count())+total_depth(no.bit_count()) != goal:
                continue
            left, right = find(no), find(yes)
            if left is not None and right is not None:
                return [image(c, MAPS[0]), d, left, right]
        return None

    tree = find((1 << 120)-1)
    counts = Counter()
    for i, perm in enumerate(MAPS):
        t, n = tree, 0
        while isinstance(t, list):
            scope, diff, zero, one = t
            c = tuple(j for j in range(5) if scope & (1 << j))
            t = one if parity(image(c, perm), diff) else zero
            n += 1
        assert i == t
        counts[n] += 1
    return dict(lengths=dict(counts), mean=sum(n*k for n, k in counts.items())/120, tree=tree)


def discrimination(roles: bool) -> dict:
    """Exact separation by m fully identified tasks sampled without replacement."""
    tasks = [tuple((1+(r[c.index(i)] if roles else 0)) if i in c else 0 for i in range(5))
             for c in SUPPORTS for r in ROLES]
    edges = tuple(combinations(range(5), 2))
    weights = Counter()
    for m in range(1 << len(edges)):
        selected = [edge for i, edge in enumerate(edges) if (m >> i) & 1]
        kept = sum(all(row[i] == row[j] for i, j in selected) for row in tasks)
        weights[kept] += (-1)**len(selected)
    return {n: sum(t*comb(k, n) for k, t in weights.items())/comb(80, n) for n in range(1, 9)}


def report() -> dict:
    return dict(scope='Perfect old axes. Ideal uniform orientations. No adaptation logs.',
                crossed=crossed(), entropy=initial_entropy(), pure_active=support_tree(),
                mixed_active=mixed_tree(), pure_random=passive(False), mixed_random=passive(True),
                shared=shared_tree(), identified_by_support=discrimination(False),
                identified_by_roles=discrimination(True))


if __name__ == '__main__':
    result = report()
    OUT.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
    for key, row in result.items():
        print(key, {k:v for k, v in row.items() if k not in ('tree', 'paths', 'coefficients')}
              if isinstance(row, dict) else row)
