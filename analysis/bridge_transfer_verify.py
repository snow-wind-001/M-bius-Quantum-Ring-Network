"""Exact finite mechanism checks for bridge_math_transfer.md, with no model training."""

from fractions import Fraction as F
from itertools import permutations, product
import json
from pathlib import Path

GRID = (0, 16, 32, 48, 64)
OUT = Path(__file__).resolve().parent / "results/bridge_transfer_verify.json"
SIGNS = (-1, 1)
Rule = tuple[int, ...]


def qualifies(rule: Rule, target: Rule) -> bool:
    """At least 80% correct on uniformly weighted roles, including exact ties."""
    assert len(rule) == len(target) > 0
    return 5 * sum(a == b for a, b in zip(rule, target)) >= 4 * len(rule)


def consistent(candidates: list[Rule], seen: dict[int, int]) -> list[Rule]:
    """Filter the prior using only feedback for observed roles, preserving order."""
    return [h for h in candidates if all(h[i] == y for i, y in seen.items())]


def certified(candidates: list[Rule], target: Rule) -> bool:
    """An oracle diagnostic. Never let an empty version space certify success."""
    if target not in candidates:
        raise ValueError("The certificate requires a realizable target")
    return all(qualifies(h, target) for h in candidates)


def published(old_relation: int, seen: dict[int, int]) -> Rule:
    """Two-role student. The reliability of historical supervision is hidden."""
    if len(seen) == 2:
        return seen[0], seen[1]
    anchor = seen.get(0, old_relation * seen[1] if 1 in seen else 1)
    return anchor, old_relation * anchor


def describe(cdf: list[F]) -> dict:
    """Report restricted time, final-window events and right censoring separately."""
    assert len(cdf) == len(GRID) and 0 <= cdf[0] <= cdf[-1] <= 1
    assert all(a <= b for a, b in zip(cdf, cdf[1:]))
    t = sum((b - a) * (1 - p) for a, b, p in zip(GRID, GRID[1:], cdf))
    return dict(cdf=cdf, restricted_wait=t, first_at_64=cdf[-1] - cdf[-2],
                censored=1 - cdf[-1])


def masks(order: tuple[int, ...] | F) -> dict[int, dict[int, F]]:
    """Exact visited-role distribution, advancing one deterministic or IID query."""
    state = {0: F(1)}
    out = {0: state}
    for i in range(GRID[-1]):
        choices = ((0, 1 - order), (1, order)) if isinstance(order, F) else ((order[i], F(1)),)
        new = {}
        for mask, mass in state.items():
            for role, prob in choices:
                if prob:
                    nxt = mask | (1 << role)
                    new[nxt] = new.get(nxt, F(0)) + mass * prob
        state = new
        assert sum(state.values()) == 1
        if i + 1 in GRID:
            out[i + 1] = state
    return out


def two_roles(order: tuple[int, ...] | F, r: F) -> dict:
    """Exhaust target, old orientation, source sign and all reachable feedback masks."""
    states = masks(order)
    rules = list(product(SIGNS, repeat=2))
    actual, blind, trusted, hard = [], [], [], []
    for n, distribution in states.items():
        passed = cert = oracle = forced = F(0)
        for target in rules:
            for old_sign, relation in product(SIGNS, repeat=2):
                old = (old_sign, old_sign * relation)
                learned = old[0] * old[1]
                correct = learned == target[0] * target[1]
                mass = (r if correct else 1 - r) / 8
                if not mass:
                    continue
                conditional = failure = F(0)
                for mask, prob in distribution.items():
                    seen = {i: y for i, y in enumerate(target) if mask & (1 << i)}
                    remaining = consistent(rules, seen)
                    pred = published(learned, seen)
                    assert pred in remaining
                    good = qualifies(pred, target)
                    # A correct prediction remains correct after any additional answer.
                    for j in range(2):
                        if good:
                            assert published(learned, {**seen, j: target[j]}) == target
                    conditional += prob * good
                    failure += prob * (not good)
                    cert += mass * prob * certified(remaining, target)
                    forced += mass * prob * qualifies((pred[0], pred[0] * learned), target)
                    if r == 1:
                        restricted = [h for h in remaining if h[0] * h[1] == learned]
                        oracle += mass * prob * certified(restricted, target)
                assert conditional + failure == 1
                passed += mass * conditional
                if isinstance(order, F) and r >= F(1, 2):
                    # Prior P(target | observed old relation). MAP ties use a positive sign.
                    prior = (r if correct else 1 - r) / 2
                    alpha = F(1) if r == 1 else min(order, 1-order)
                    assert failure <= (1/prior - 1) * (1-alpha)**n
        if isinstance(order, F):
            one = order**n + (1-order)**n if n else F(1)
            if n:
                # Three bad candidates have survival probabilities rho^n, (1-rho)^n, 0.
                assert max(order**n, (1-order)**n) <= 1-cert <= one
        else:
            one = F(len(set(order[:n])) < 2)
        assert passed == (1 - (1-r)*one if n else r/2)
        assert cert == 1-one
        if r == 1:
            assert oracle == int(n > 0)
        if r == 0:
            assert forced == 0
        actual.append(passed)
        blind.append(cert)
        trusted.append(oracle)
        hard.append(forced)
    return dict(student=describe(actual), unrestricted_certificate=describe(blind),
                trusted_certificate=describe(trusted) if r == 1 else None,
                hard_reuse_point_accuracy_pass=hard)


def four_roles(blocked: bool) -> dict:
    """All 16 target functions and 24 role permutations, with 0 to 3 trusted edges."""
    rules = list(product(SIGNS, repeat=4))
    orders = list(permutations(range(4)))
    by_edges = {}
    for edges in range(4):
        scores = [0] * len(GRID)
        checks = [0] * len(GRID)
        strict = 0
        for p in orders:
            # Every role appears 16 times, irrespective of the grouping.
            sequence = (tuple(role for role in p for _ in range(16)) if blocked else p * 16)
            assert all(sequence.count(i) == 16 for i in range(4))
            for j, n in enumerate(GRID):
                visited = set(sequence[:n])
                components = [set(range(edges+1))] + [{i} for i in range(edges+1, 4)]
                unseen = sum(c.isdisjoint(visited) for c in components)
                good, certain = 0, 0
                for target in rules:
                    # The first k path edges are paid, reliable historical relations.
                    relations = [target[i]*target[i+1] for i in range(edges)]
                    prior = [h for h in rules if all(h[i]*h[i+1] == x
                                                     for i, x in enumerate(relations))]
                    candidates = consistent(prior, {i: target[i] for i in visited})
                    # Positive value for the lowest-index role of any untouched component.
                    pred = max(candidates)
                    assert len(candidates) == 2**unseen
                    # Later filtering cannot evict an already correct maximal rule.
                    if qualifies(pred, target):
                        assert pred == target
                        for i in set(range(4)) - visited:
                            assert max(consistent(candidates, {i: target[i]})) == target
                    good += qualifies(pred, target)
                    certain += certified(candidates, target)
                    if edges and j < len(GRID)-1:
                        less = [h for h in rules if all(h[i]*h[i+1] == x
                                                       for i, x in enumerate(relations[:-1]))]
                        before = consistent(less, {i: target[i] for i in visited})
                        strict += int(certified(candidates, target) and not certified(before, target))
                assert good == 16 // (2**unseen)
                assert certain == 16 * (unseen == 0)
                scores[j] += good
                checks[j] += certain
        # Aggregate after retaining each permutation as one history, not 64 IID labels.
        total = len(orders) * len(rules)
        row = dict(student=describe([F(x, total) for x in scores]),
                   certificate=describe([F(x, total) for x in checks]))
        if edges:
            previous = by_edges[str(edges-1)]["certificate"]["restricted_wait"]
            assert previous - row["certificate"]["restricted_wait"] == 16 * F(strict, total)
        by_edges[str(edges)] = row
    return by_edges


def bit_bound() -> list[dict]:
    """Enumerate depth 0, 1 and 2 trees, with adaptive choice after the first bit."""
    rules = list(product(SIGNS, repeat=2))
    # The two children may choose the same query or different ones.
    rows = []
    for first, minus, plus in product(range(2), repeat=3):
        traces = [[() for _ in rules]]
        traces.append([(h[first],) for h in rules])
        traces.append([(h[first], h[minus if h[first] < 0 else plus]) for h in rules])
        fixed = []
        for n, paths in enumerate(traces):
            frontier = set(paths)
            winners = 0
            for path in frontier:
                pool = [h for h, observed in zip(rules, paths) if observed == path]
                winners += max(sum(qualifies(pred, h) for h in pool) for pred in rules)
            assert winners == len(frontier) <= 2**n
            fixed.append(F(winners, len(rules)))
        # At n=1, allow an independent publication at the root and each child.
        first_hit = max(sum(qualifies(root, h) or
                            qualifies(neg if h[first] < 0 else pos, h) for h in rules)
                        for root, neg, pos in product(rules, repeat=3))
        assert first_hit == 1 + 2
        rows.append(dict(policy=[first, minus, plus], best_fixed_pass=fixed,
                         best_first_pass_by_one=F(first_hit, len(rules))))
    return rows


def opposite_effects() -> dict:
    """A nested, realizable prior improves certification but delays the first hit."""
    def wrong(*indices: int) -> Rule:
        return tuple(-1 if j in indices else 1 for j in range(10))

    d, g, truth, z = wrong(0), wrong(1, 2, 3), wrong(), wrong(0, 7, 8)
    query = (5,)*16 + (1,)*16 + (6,)*16 + (0,)*16
    out = {}
    for arm, prior in (("control", [d, g, truth, z]), ("experienced", [g, truth])):
        trace = []
        for n in GRID:
            pool = consistent(prior, {i: truth[i] for i in query[:n]})
            trace.append(dict(n=n, remaining=len(pool), passed=qualifies(pool[0], truth),
                              certified=certified(pool, truth)))
        out[arm] = dict(trace=trace, N80=next(t["n"] for t in trace if t["passed"]),
                        tau=next(t["n"] for t in trace if t["certified"]))
    assert out["control"]["N80"] < out["experienced"]["N80"]
    assert out["control"]["tau"] > out["experienced"]["tau"]
    return out


def verify() -> dict:
    """Compute all diagnostics with exact rational arithmetic and finite enumeration."""
    early = (0, 0, 0, 1) * 16
    late = (0,)*48 + (1,)*16
    assert sorted(early) == sorted(late)
    orders = {"early": early, "late": late, "one_only": (0,)*64}
    orders.update({"iid_" + str(p): p for p in (F(0), F(1, 64), F(1, 8),
                                                F(1, 2), F(63, 64), F(1))})
    groups, contrasts = {}, {}
    for name, order in orders.items():
        rows = {str(r): two_roles(order, r) for r in (F(0), F(1, 2), F(3, 4), F(1))}
        e, c = rows["1"], rows["1/2"]
        dt = c["student"]["restricted_wait"] - e["student"]["restricted_wait"]
        if isinstance(order, F):
            assert dt == 4 + 8 * sum(order**n + (1-order)**n for n in GRID[1:-1])
        assert e["unrestricted_certificate"] == c["unrestricted_certificate"]
        dc = c["unrestricted_certificate"]["restricted_wait"] - e["trusted_certificate"]["restricted_wait"]
        contrasts[name] = dict(student_wait_saved=dt, trusted_certificate_wait_saved=dc,
                               common_unrestricted_certificate_wait_saved=F(0))
        groups[name] = rows
    interaction = contrasts["late"]["student_wait_saved"] - contrasts["early"]["student_wait_saved"]
    assert interaction == 24
    return dict(scope="Exact finite mechanism audit, no LLM or network experiment",
                grid=GRID, two_roles=groups, contrasts=contrasts,
                order_history_interaction=interaction, four_roles=dict(
                    balanced=four_roles(False), blocked=four_roles(True)),
                binary_trees=bit_bound(), nested_counterexample=opposite_effects())


if __name__ == "__main__":
    results = verify()
    OUT.write_text(json.dumps(results, indent=2, default=str) + "\n")
    print("Exact mechanism checks passed. Interaction =", results["order_history_interaction"])
