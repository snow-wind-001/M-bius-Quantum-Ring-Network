"""E17: exact fixed-budget calibration and noisy change tests for one frozen key."""
from __future__ import annotations

import json
from fractions import Fraction
from itertools import combinations, product
from math import comb, log
from pathlib import Path

from mqr.go import GoBoard
from mqr.studies.keel_agent import ALL, Delay

P = Fraction(3, 50)
MASKS = (0, 1, 2, 4, 3, 5, 6, 7)
PAIR = (40, 49)
OUT = Path(__file__).resolve().parent / 'results' / 'sail_theory.json'


def opening(mask: int) -> tuple[int, ...]:
    """Eight chronological placements. Bit 2*l+d tests parity(mask & l) xor d."""
    if type(mask) is not int or not 0 <= mask < 8:
        raise ValueError('Expected three-bit row')
    return tuple(10*(lag+1) + (8 if (lag & mask).bit_count() % 2 else 1)
                 for lag in reversed(range(8)))


def probe(mask: int) -> int:
    """Validate a reset 10x10 history, legal action pair and the actual ring features."""
    board, ring = GoBoard(10), Delay(8)
    for point in opening(mask):
        if board.play(point).captures:
            raise AssertionError('Unexpected capture')
        ring.push(point)
    if not all(board.is_legal(a) for a in PAIR):
        raise AssertionError('Both probe actions must be legal')
    seen, picks = ring.features(PAIR)
    formula = sum((d ^ ((lag & mask).bit_count() % 2)) << (2*lag+d)
                  for lag in range(8) for d in (0, 1))
    if seen != ALL or picks != formula:
        raise AssertionError('Lag or direction convention changed')
    return picks


def words(masks: tuple[int, ...]) -> tuple[int, ...]:
    """Return one little-endian action string per hypothesis in ring index order."""
    rows = tuple(probe(mask) for mask in masks)
    return tuple(sum(((row >> h) & 1) << i for i, row in enumerate(rows))
                 for h in range(16))


def ceiling(n: int, count: int, p: Fraction = P) -> Fraction:
    """Uniform prior. At most 2^n winning (hypothesis, noise tape) pairs."""
    if n < 0 or count < 1 or not 0 <= p <= Fraction(1, 2):
        raise ValueError('Bad fixed-budget problem')
    spare, total = 1 << n, Fraction()
    for faults in range(n+1):
        take = min(spare, count*comb(n, faults))
        total += take*p**faults*(1-p)**(n-faults)
        spare -= take
        if not spare:
            break
    return total/count


def calibration(masks: tuple[int, ...], support: tuple[int, ...]) -> dict:
    """Enumerate all target and received word pairs, split nearest-neighbour ties."""
    if len(set(support)) < 2 or len(set(support)) != len(support) or not set(support) <= set(range(16)):
        raise ValueError('Expected at least two distinct hypotheses')
    n = len(masks)
    book = words(masks)
    dist = min((book[h] ^ book[k]).bit_count() for h, k in combinations(support, 2))
    correct = [Fraction() for _ in support]
    by_fault = [Fraction() for _ in range(n+1)]
    for received in range(1 << n):
        errors = [(received ^ book[h]).bit_count() for h in support]
        best = min(errors)
        share = Fraction(1, errors.count(best))
        for i, faults in enumerate(errors):
            if faults == best:
                correct[i] += share*P**faults*(1-P)**(n-faults)
                by_fault[faults] += share
    limit = ceiling(n, len(support))
    if max(correct) != min(correct) or correct[0] != limit:
        raise AssertionError('Declared code did not meet the minimax ceiling')
    return dict(masks=masks, support=support, purchases=n, distance=dist,
                target_tapes=len(support) << n, winners_by_fault=[str(v) for v in by_fault],
                exact_success=str(limit), success=float(limit))


def decode(bits: tuple[int, ...]) -> int | None:
    """Ask the seventh row only if six received bits fail the consistency check."""
    if not 0 <= len(bits) <= 7 or any(v not in (0, 1) for v in bits):
        raise ValueError('Expected a prefix of up to seven binary receipts')
    if len(bits) < 6:
        return None
    received = sum(bit << i for i, bit in enumerate(bits))
    costs = [(received ^ w).bit_count() for w in words(MASKS[:len(bits)])]
    if len(bits) == 6 and min(costs) > 0:
        return None
    return costs.index(min(costs))


def stopping() -> dict:
    """Compare all adaptive decisions with exact nearest words after seven bits."""
    book = words(MASKS[:7])
    mass = [Fraction() for _ in book]
    costs = [Fraction() for _ in book]
    early_correct = [Fraction() for _ in book]
    early = 0
    for received in range(128):
        bits = tuple(received >> i & 1 for i in range(7))
        partial, full = decode(bits[:6]), decode(bits)
        if partial is not None:
            early += 1
            if partial != full:
                raise AssertionError('Early stop altered a decision')
        for i, w in enumerate(book):
            errors = (w ^ received).bit_count()
            prob = P**errors * (1-P)**(7-errors)
            mass[i] += prob*int(full == i)
            early_correct[i] += prob*int(partial == i)
            costs[i] += prob*(7-int(partial is not None))
    if len(set(costs)) != 1 or set(mass) != {ceiling(7, 16)}:
        raise AssertionError('Target asymmetry or suboptimal code')
    if set(early_correct) != {(1-P)**6}:
        raise AssertionError('Early correct completion requires six unflipped bits')
    early_mass = 7-costs[0]
    return dict(early_prefixes=early//2, mean_paid=float(costs[0]), success=float(mass[0]),
                success_at_six=float(early_correct[0]/early_mass),
                success_at_seven=float((mass[0]-early_correct[0])/(1-early_mass)),
                exact_mean_paid=str(costs[0]), stop_at_six=float(7-costs[0]))


def brier_contrast(a: float, b: float, bit: int, p: float) -> float:
    """Estimate clean squared loss of a minus b from one noisy preferred action."""
    if not 0 <= a <= 1 or not 0 <= b <= 1 or bit not in (0, 1) or not 0 <= p < .5:
        raise ValueError('Invalid clean-risk problem')
    return (a-b)*(a+b-2*(bit-p)/(1-2*p))


def route_example() -> dict:
    """Paired predictable forecasts. Noise can reverse the raw Brier ranking."""
    a, b = .94, .99
    p = float(P)
    def expected(assumed: float) -> float:
        return sum(prob*brier_contrast(a, b, z, assumed)
                   for z, prob in ((0, p), (1, 1-p)))
    return dict(a=a, b=b, target=1, raw_gap=expected(0.), clean_gap=(1-a)**2-(1-b)**2,
                corrected_gap=expected(p), corrected_variance=4*(a-b)**2*p*(1-p)/(1-2*p)**2)


def missed(r: int, n: int, p: Fraction = P) -> Fraction:
    """Survival probability of a signed walk starting at zero, stopped at +r."""
    if r < 1 or n < 0 or not 0 <= p <= 1:
        raise ValueError('Bad walk')
    live = {0: Fraction(1)}
    for _ in range(n):
        step = {}
        for old, mass in live.items():
            for value, prob in ((old+1, 1-p), (old-1, p)):
                if value < r:
                    step[value] = step.get(value, Fraction()) + mass*prob
        live = step
    return sum(live.values(), Fraction())


class Alarm:
    """Scan every candidate and start from a fixed reference. No automatic promotion."""

    def __init__(self, old: int, threshold: int):
        if old not in range(16) or type(old) is not int or type(threshold) is not int or threshold < 1:
            raise ValueError('Bad alarm')
        self.old = old
        self.threshold = threshold
        self.votes = [0]*16
        self.payments = 0
        self.fired = False

    def record(self, seen: int, picks: int, action: int, verdict: bool | None) -> bool:
        """One submission. None means no verdict. Abstain on missing endpoints."""
        if not 0 <= seen <= ALL or picks & ~seen or action not in (0, 1):
            raise ValueError('Inconsistent feature')
        if verdict is None:
            return self.fired
        if type(verdict) is not bool:
            raise ValueError('Expected a paid Boolean verdict')
        self.payments += 1
        if seen >> self.old & 1:
            old = self.old
            label = action ^ int(not verdict)
            vote = 1 if label != (picks >> old & 1) else -1
            for k in range(16):
                if seen >> k & 1 and ((picks >> k) ^ (picks >> old)) & 1:
                    self.votes[k] = max(0, self.votes[k]+vote)
                    self.fired |= self.votes[k] >= self.threshold
        return self.fired


def kl(x: float, y: float) -> float:
    """Relative entropy of Bernoulli probabilities in (0,1), in nats."""
    return x*log(x/y)+(1-x)*log((1-x)/(1-y))


def scan_plan() -> dict:
    """One 512-call key. Threshold and first-passage tail use exact rational mass."""
    t, alpha, beta = 512, Fraction(1, 20), Fraction(1, 100)
    ratio = P/(1-P)
    r = 1
    while 15*t*ratio**r > alpha:
        r += 1
    n = r
    while missed(r, n) > beta:
        n += 1
    stable = kl(float(alpha), float(1-beta))/kl(float(P), float(1-P))
    changed = kl(float(1-beta), float(alpha))/kl(float(P), float(1-P))
    return dict(horizon=t, alpha=float(alpha), beta=float(beta), threshold=r,
                family_bound=float(15*t*ratio**r), informative=n,
                joint_miss_by_count={i: float(missed(r, i)) for i in range(n+1)},
                kl_stable=stable, kl_changed=changed, kl_stable_all=2*stable)


def audit_cycle(period: int, target: int) -> dict:
    """Every fourth call is paid. Count worst-case coverage over offsets and pairs."""
    if period not in (7, 8) or target < 1:
        raise ValueError('Unsupported period or coverage')
    rows = MASKS[:period]
    classes, dists = [], []
    for phase in range(4):
        book = words(tuple(rows[i % period] for i in range(phase, 4*period, 4)))
        classes.append(len(set(book)))
        dists.append(min((a ^ b).bit_count() for a, b in combinations(book, 2)))
    answer = dict(period=period, classes_by_phase=classes, min_distance_by_phase=dists)
    if min(dists) == 0:
        return dict(answer, calls_for_coverage=None)
    # A shift in the change start alters both the phase and the cyclic row offset.
    maximum = 0
    for start, phase in product(range(period), range(4)):
        counts = [0]*16
        calls = 0
        while min(counts[1:]) < target:
            if calls % 4 == phase:
                row = probe(rows[(start+calls) % period])
                for k in range(1, 16):
                    # XOR differences range over the same 15 nonzero indices for each old.
                    counts[k] += row >> k & 1
            calls += 1
        maximum = max(maximum, calls)
    return dict(answer, calls_for_coverage=maximum)


def verify_adaptive(steps: int = 10) -> dict:
    """Exhaust one adaptive audit tree. Check both KL identities and likelihood ratios."""
    # The history, choice and gate depend on earlier verdicts. Neither path sees
    # the hidden environment or the next verdict until after purchasing.
    frontier = [(0, 0, Fraction(1), Fraction(1), 0, 0)]
    rows = tuple(probe(mask) for mask in MASKS)
    for t in range(steps):
        updated = []
        for paid, history, left, right, n, signed in frontier:
            row = rows[(t+history) % len(rows)]
            same = (row & 1) == (row >> 6 & 1)
            action = int(signed > 0) ^ (history & 1)
            if t % 4 != 3 and paid and abs(signed) >= 2:
                updated.append((paid, history, left, right, n, signed))
                continue
            for verdict in (False, True):
                label = action ^ int(not verdict)
                p0 = 1-P if label == row & 1 else P
                p1 = 1-P if label == row >> 6 & 1 else P
                updated.append((paid+1, history*2+int(verdict), left*p0, right*p1,
                                n+int(not same), signed+(p1 > p0)-(p1 < p0)))
        frontier = updated
    mass = [Fraction(), Fraction()]
    info, log_votes = [Fraction(), Fraction()], [Fraction(), Fraction()]
    for _, _, left, right, n, signed in frontier:
        if right/left != ((1-P)/P)**signed:
            raise AssertionError('Wrong adaptive transcript likelihood')
        for i, prob in enumerate((left, right)):
            mass[i] += prob
            log_votes[i] += (-1 if i == 0 else 1)*signed*prob
            info[i] += n*prob
    if mass != [1, 1] or log_votes != [(1-2*P)*v for v in info]:
        raise AssertionError('Adaptive chain rule failed')
    return dict(calls=steps, leaves=len(frontier), min_paid=min(r[0] for r in frontier),
                max_paid=max(r[0] for r in frontier), exact_expected_disagreements=list(map(str, info)))


def results() -> dict:
    """Generate the offline appendix. No teacher logs, language model or test labels."""
    plan = scan_plan()
    return dict(p=float(P), pair=PAIR, chronological_openings={m: opening(m) for m in MASKS},
                unknown=[calibration(MASKS[:n], tuple(range(16))) for n in range(9)],
                known_direction=calibration(MASKS[1:7], tuple(range(0, 16, 2))),
                known_lag=calibration((0, 0, 0), (0, 1)),
                early=stopping(), brier=route_example(),
                required_validity=dict(direction=float(ceiling(7, 16)/ceiling(6, 8)),
                                       lag=float(ceiling(7, 16)/ceiling(3, 2))),
                scan=plan, coverage=[audit_cycle(i, plan['informative']) for i in (7, 8)],
                adaptive=verify_adaptive())


if __name__ == '__main__':
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results(), indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(OUT.name)
