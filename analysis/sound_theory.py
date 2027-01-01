"""Fixed-order 10x10 simulation and exact first-crossing diagnostics for E18."""
from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import log2
from pathlib import Path
import random

import numpy as np

from analysis.sail_theory import missed
from experiments.keel_play import closest, menu
from mqr.go import GoBoard
from mqr.studies.keel_agent import ALL, Delay
from mqr.studies.sound_theory import Certificate, family_bound, thresholds

PLAN = Path(__file__).with_name('sound_theory_plan.md')
OUT = PLAN.parent/'results/sound_theory.json'
SEEDS = range(18601, 18729)
MODES = ('cold', 'random', 'right', 'adjacent', 'reverse',
         'prior_right', 'prior_adjacent', 'prior_reverse')
HORIZONS = (8, 16, 32)
FIELDS = ('paid', 'correct_stop', 'wrong_stop', 'open', 'action', 'time', 'live')
P = Fraction(3, 50)


def natural(seed: int) -> tuple[int, ...]:
    """Log 32 passive choices. Environment moves never depend on the learner."""
    rng, board, ring = random.Random(seed), GoBoard(10), Delay(8)
    rows = []
    def play(point: int) -> None:
        board.play(point)
        ring.push(point)
    for _ in range(8):
        play(menu(board, rng, 1)[0])
    for _ in range(32):
        pair = tuple(menu(board, rng, 2))
        seen, row = ring.features(pair)
        raw = sum((closest(board.move_history, pair, k//2) ^ (k % 2)) << k for k in range(16))
        if seen != ALL or raw != row:
            raise AssertionError('The eight history slots must match the physical log')
        rows.append(row)
        play(pair[rng.randrange(2)])
        play(menu(board, rng, 1)[0])
    play(100)
    play(100)
    if not board.game_over or len(board.move_history) != 74:
        raise AssertionError('Expected 74 moves and two passes')
    return tuple(rows)


def full_tape(rows: tuple[int, ...]) -> dict:
    """Exact Bayes ceiling under a uniform rule on an exogenous fixed row sequence."""
    n = len(rows)
    if n > 12:
        raise ValueError('Small exact tapes only')
    words = {sum(((row >> h) & 1) << j for j, row in enumerate(rows)) for h in range(16)}
    mass = 0
    for z in range(1 << n):
        faults = min((w ^ z).bit_count() for w in words)
        mass += 3**faults * 47**(n-faults)
    return dict(classes=len(words), success=str(Fraction(mass, 16*50**n)))


def coverage(rows: tuple[int, ...]) -> list[int]:
    """Nearest competing word distance for each true hypothesis in the free log."""
    words = [sum(((row >> h) & 1) << j for j, row in enumerate(rows)) for h in range(16)]
    return [min((w ^ v).bit_count() for i, v in enumerate(words) if i != h)
            for h, w in enumerate(words)]


def bit_entropy(p: float) -> float:
    """Binary entropy at 0 <= p <= 1, in bits."""
    if not 0 <= p <= 1:
        raise ValueError('Invalid probability')
    return 0. if p in (0, 1) else -p*log2(p)-(1-p)*log2(1-p)


def necessary(error: float, unresolved: float, initial: float = 4.) -> float:
    """Necessary expected paid count from unconditional error and unresolved mass."""
    if not 0 <= unresolved <= 1 or not 0 <= error <= 1-unresolved or not 0 <= initial <= 4:
        raise ValueError('Invalid risk or uncertainty')
    if unresolved == 1:
        return 0.
    residual = (4*unresolved + (1-unresolved)*bit_entropy(error/(1-unresolved))
                + error*log2(15))
    return max(0., (initial-residual)/(1-bit_entropy(float(P))))


class PriorStop:
    """Uncertified baseline with a 98% hint and minimum one receipt."""

    def __init__(self, hint: int):
        self.weights = [.02/15]*16
        self.weights[hint] = .98
        self.answer = self.stopped_at = None
        self.paid = 0
        self.live = tuple(range(16))

    def offer(self, features: tuple[int, int]) -> tuple[int, bool]:
        self.row = features[1]
        leader = max(self.live, key=self.weights.__getitem__)
        self.action = self.row >> leader & 1
        return self.action, self.answer is None

    def settle(self, correct: bool | None) -> None:
        if self.answer is not None:
            if correct is not None:
                raise AssertionError('Unexpected receipt')
            return
        if type(correct) is not bool:
            raise AssertionError('Expected Boolean')
        self.paid += 1
        label = self.action ^ int(not correct)
        for h in self.live:
            self.weights[h] *= .94 if (self.row >> h & 1) == label else .06
        leader = max(self.live, key=self.weights.__getitem__)
        if self.weights[leader] >= .92*sum(self.weights):
            self.answer = leader
            self.live = (leader,)
            self.stopped_at = self.paid


def score(auditor: Certificate | PriorStop, rows: tuple[int, ...], truth: int,
          faults: tuple[bool, ...]) -> list:
    """One rollout. Only the evaluator accesses truth and the hidden noise tape."""
    out, correct = [], 0
    for step, (row, flip) in enumerate(zip(rows, faults, strict=True), 1):
        action, buy = auditor.offer((ALL, row))
        hit = action == ((row >> truth) & 1)
        correct += hit
        auditor.settle(hit ^ flip if buy else None)
        if step in HORIZONS:
            solved = auditor.answer
            out.append([auditor.paid, int(solved == truth), int(solved not in (None, truth)),
                        int(solved is None), correct/step, auditor.stopped_at or step+1, len(auditor.live)])
    return out


def game(seed: int) -> tuple:
    """A single independent log is the unit of resampling, averaged over all rules."""
    rows = natural(seed)
    rng = random.Random(220000+seed)
    items = []
    for truth in range(16):
        rand = rng.randrange(16)
        faults = tuple(rng.randrange(50) < 3 for _ in rows)
        agents = (Certificate(), Certificate(rand), Certificate(truth), Certificate(truth ^ 2),
                  Certificate(truth ^ 1), PriorStop(truth), PriorStop(truth ^ 2), PriorStop(truth ^ 1))
        items.append([score(a, rows, truth, faults) for a in agents])
    panel = full_tape(rows[:8])
    panel['min_distances'] = coverage(rows)
    return np.mean(items, axis=0), panel


def exact_tree(rows: tuple[int, ...], truth: int, hint: int | None) -> dict:
    """Exact prefix tree, sampling noise only on purchased rows."""
    from copy import deepcopy

    stack = [(Certificate(hint), Fraction(1), False)]
    for row in rows:
        future = []
        for agent, mass, lost in stack:
            action, buy = agent.offer((ALL, row))
            hit = action == (row >> truth & 1)
            for bad, p in (((False, 1-P), (True, P)) if buy else ((False, Fraction(1)),)):
                updated = deepcopy(agent)
                updated.settle(hit ^ bad if buy else None)
                future.append((updated, mass*p, lost or truth not in updated.live))
        stack = future
    if sum(p for _, p, _ in stack) != 1:
        raise AssertionError('Lost probability')
    error = sum((p for _, p, removed in stack if removed), Fraction())
    wrong = sum((p for a, p, _ in stack if a.answer not in (None, truth)), Fraction())
    if not wrong <= error <= family_bound(thresholds(hint)):
        raise AssertionError('Confidence sequence failed')
    return dict(leaves=len(stack), lost=str(error), wrong=str(wrong))


def report() -> dict:
    """Paired student costs, conditional contrasts and small exact checks."""
    pairs = [game(seed) for seed in SEEDS]
    games = np.stack([v for v, _ in pairs])
    panels = [v for _, v in pairs]
    ceiling = np.array([float(Fraction(v['success'])) for v in panels])
    classes = np.array([v['classes'] for v in panels])
    draws = np.random.default_rng(180419).integers(0, len(games), (10000, len(games)))
    contrasts = {}
    for i, j in ((2, 1), (2, 0), (3, 1), (4, 1), (3, 6), (4, 7)):
        d = games[:, i, -1]-games[:, j, -1]
        low, high = np.quantile(d[draws].mean(1), [.025, .975], axis=0)
        contrasts[MODES[i]+'-'+MODES[j]] = dict(mean=d.mean(0).tolist(), lower=low.tolist(),
                                               upper=high.tolist())
    distances = np.array([v['min_distances'] for v in panels])
    time_check = {str(n): dict(covered=float((distances >= n).mean()),
                               tail2=str(missed(2, n, P)), tail3=str(missed(3, n, P)))
                  for n in (8, 9, 10, 11, 12)}
    tape = natural(SEEDS.start)[:8]
    tree = [dict(truth=h, hint=k, **exact_tree(tape, h, k))
            for h, k in product(range(16), (None, 0))]
    return dict(plan=sha256(PLAN.read_bytes()).hexdigest(), seeds=[SEEDS.start, SEEDS.stop-1],
                fields=FIELDS, horizons=HORIZONS, modes=MODES,
                threshold_bound={str(k): str(family_bound(thresholds(k))) for k in (None, 0)},
                no_abstention_cost=necessary(.01, 0.), exact_tree=tree, deadline=time_check,
                first_eight=dict(mean_clean=float(classes.mean()/16), distinguishable=int((classes == 16).sum()),
                                 mean_noisy=float(ceiling.mean()), min_noisy=float(ceiling.min()),
                                 max_noisy=float(ceiling.max())),
                means={mode: games[:, i].mean(0).tolist() for i, mode in enumerate(MODES)},
                contrasts=contrasts, games=games.tolist(), panels=panels)


if __name__ == '__main__':
    output = report()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(output, separators=(',', ':'), allow_nan=False)+'\n')
    print(output['first_eight'])
    for mode, rows in output['means'].items():
        print(mode, np.round(rows[-1], 5))
    print(output['contrasts']['right-random'])
