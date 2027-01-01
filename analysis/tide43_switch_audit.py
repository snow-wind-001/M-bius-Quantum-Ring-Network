"""E43B. Independent direct-memory replay using one posterior and backward likelihoods."""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random

import numpy as np
import torch

from analysis.crossing42_audit import (
    DATA, GoBoard, L, R, TIMES, canonical, check, choose, curriculum, digest, fill, menu,
)

GAMES = DATA/'tide43_switch_games'
OUT = DATA/'tide43_switch_audit.json'
BRANCHES = ('stable', 'latest', 'fixed', 'bank', 'no_old')
MODES = (*BRANCHES, 'A_bank', 'solo')
NAMES = ('青', '橙', '紫')
UNIFORM = np.full(3, 1./3)
PATHS = np.array(list(product(range(3), repeat=9)))
SWITCHES = (PATHS[:, 1:] != PATHS[:, :-1]).sum(1)
STAGES = ('early', 'middle', 'late')
SIGNS = np.array(list(product((-1., 1.), repeat=3)))
BUDGET = ('purchased', 'capped', 'posterior_limit', 'menu_limit', 'after_confident')


def near(actual, expected, message: str, tol: float = 1.e-9) -> float:
    err = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
    check(err < tol, message)
    return err


def provenance() -> tuple:
    """Check member identities without instantiating a prediction model."""
    root = DATA.parents[1]
    keys = json.loads((GAMES/'43101_stable.json').read_bytes())['inputs']
    extra = ('analysis/tide43_switch_plan.md', 'experiments/tide43_switch.py',
             'mqr/studies/tide43_mixture.py')
    needed = ('mqr/studies/crossing42_student.py', 'mqr/studies/crossing42_compact.py',
              'analysis/results/berth_text.json', 'analysis/results/crossing42_fit_more.json',
              'experiments/crossing42_predict.py', 'experiments/crossing42_run.py',
              'experiments/tide43_run.py', 'engine', 'weights')
    check(set((*extra, *needed)) <= keys.keys(), 'incomplete provenance')
    for key, fingerprint in keys.items():
        if key not in ('engine', 'weights'):
            path = root/key if '/' in key else DATA/key
            check(digest(path) == fingerprint, 'source changed '+key)
    panels = set()
    for name in ('tide43_exam', 'tide43_online'):
        z = json.loads((DATA/(name+'.json')).read_bytes())
        for k in ('engine', 'weights'):
            check(z['inputs'][k] == keys[k], 'different teacher')
        for row in z['panels']:
            b = GoBoard(10)
            for n, move in enumerate(row['history'], 1):
                b.play(move)
                if n == 8 or len(row['history'])-n in (0, 4, 8):
                    panels.add(canonical(b))
    report = json.loads((DATA/'crossing42_fit_more.json').read_bytes())
    check(report['mode'] == 'more' and all(keys[k] == v for k, v in report['inputs'].items()),
          'model family')
    signatures = {}
    for seed in ('4101', '4102'):
        checkpoint = Path.home()/'.cache/mqr-crossing42'/f'more_{seed}.pt'
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        h = sha256()
        for k, v in sorted(state.items()):
            h.update(k.encode())
            h.update(v.numpy().tobytes())
        signatures[seed] = h.hexdigest()
        check(signatures[seed] == report['models'][seed]['final'], 'parameter identity')
    return keys, {k: v for k, v in keys.items() if k not in extra}, signatures, panels


def backward(signed_cards: list) -> np.ndarray:
    """Return six likelihoods of a fixed ordered sequence for the six pure starts."""
    v = np.ones(6)
    for z in reversed(signed_cards):
        q = .5+.47*np.tanh(6*z)
        v = np.concatenate((q, 1.-q))*(.997*v+.0005*v.sum())
    return v


def path_audit(rows: list, fixed: bool) -> dict:
    """Sum the probability of all 3**9 source paths, without optimizing any routing."""
    expert = np.array([r['expert'] for r in rows])
    loss = sum(r['loss'] for r in rows)
    log_pr = (np.full(len(PATHS), -9*np.log(3.)) if fixed else
              -np.log(3.)+SWITCHES*np.log(.05)+(8-SWITCHES)*np.log(.9))
    near(np.exp(log_pr).sum(), 1., 'prior mass')
    path_loss = expert[np.arange(9), PATHS].sum(1)
    penalty = path_loss-log_pr
    total = float(-np.log(np.exp(-penalty).sum()))
    difference = near(total, loss, 'path identity')
    slack = float(penalty.min()-loss)
    check(slack >= -1.e-10, 'path bound')
    best_constant = float(path_loss[SWITCHES == 0].min())
    return dict(loss=loss, best_constant=best_constant, excess=loss-best_constant,
                constant_penalty=float(-log_pr[0]), min_slack=slack, error=difference)


def board(seed: int, number: int, g: dict, held: set, cache: dict) -> None:
    """Reconstruct each distinct game, verifying public candidates and their legality."""
    history = g['history']
    check(len(g['events']) == 8 and 48 < len(history) < 425 and history[-2:] == [100, 100],
          'unfinished game')
    key = (number, g['style'], tuple(history))
    if key not in cache:
        start = random.Random(330000000+100*(20000000+seed)+number)
        rng = random.Random(420010000+seed*100+number)
        b, visits, choices = GoBoard(10), [0]*100, []
        for depth, move in enumerate(history):
            if depth in TIMES:
                k = TIMES.index(depth)
                pts = menu(b, random.Random(421100000+seed*1000+number*10+k), 16)
                choices.append(pts)
                check(move in pts, 'invalid chosen point')
            else:
                expected = menu(b, start, 1)[0] if depth < 8 else fill(b, g['style'], rng, visits)
                check(expected == move, 'opening or continuation')
            b.play(move)
            if depth < 48 and depth >= 7 and depth%4 == 3:
                check(canonical(b) not in held, 'classroom/exam overlap')
        check(b.game_over, 'missing terminal')
        cache[key] = choices
    check(cache[key] == [e['points'] for e in g['events']], 'inconsistent menu')


class Ledger:
    """One six-way posterior for the current lesson. All older rows are direct records."""

    def __init__(self, mode: str):
        self.mode = mode
        self.dynamic = mode in ('stable', 'bank', 'fixed', 'no_old')
        self.names = []
        self.table = []
        self.credit = UNIFORM.copy()
        self.peak = 0
        self.peak_back = 0
        self.checked = self.clips = self.reversed = 0
        self.minimum = 1.
        self.clipped = set()
        self.flipped = set()
        self.max_backward = 0.
        self.max_credit_first = 0.
        self.max_step_error = 0.

    def begin(self, key: str) -> None:
        self.key = key
        self.cards = []
        self.loss = 0.
        saved = [self.table[i] for i, x in enumerate(self.names) if x == key]
        recent = saved[-1][0].sum(0) if saved and self.mode != 'solo' else UNIFORM
        earlier = (saved[0][0].sum(0) if len(saved) == 2 and self.mode != 'no_old' else UNIFORM)
        check(len(saved) == len(self.names)//3, 'name schedule')
        self.options = np.stack((recent, earlier, UNIFORM))
        self.credit = UNIFORM if self.mode == 'fixed' else .85*self.credit+.05
        prior = self.credit @ self.options if self.dynamic else recent
        self.post = np.stack([prior/2, prior/2])
        self.scan()

    def recall(self, j: int) -> tuple:
        post, normal, margin = self.table[j]
        name = self.names[j]
        last = next(i for i in reversed(range(len(self.names))) if self.names[i] == name)
        q = (self.post if name == self.key else self.table[last][0]).sum(0)
        frozen = post[0]-post[1]
        full = q*frozen/post.sum(0)
        h = float(normal@full)
        share = .5
        if self.mode == 'solo':
            share = 0.
        elif margin > 0 and h < margin/2:
            share = margin/(4*(margin-h))
        out = (1.-share)*frozen+share*full
        return out, (frozen+full)/2, frozen, share

    def scan(self) -> None:
        for j, (_, normal, margin) in enumerate(self.table):
            if margin <= 0:
                continue
            actual, half, _, share = self.recall(j)
            value = float(actual@normal)/margin
            check(value >= .75-1.e-7, 'retained margin')
            self.minimum = min(self.minimum, value)
            self.checked += 1
            if self.mode != 'solo' and share < .5-1.e-9:
                near(value, .75, 'nonmaximal sharing', 1.e-7)
                self.clipped.add(j)
                self.clips += 1
            if float(half@normal) < -1.e-10:
                self.flipped.add(j)
                self.reversed += 1
        common = 384*((len(self.table)+5)//6)+48+24*len(self.cards)
        self.peak = max(self.peak, common+192*int(self.dynamic))
        self.peak_back = max(self.peak_back, common+24*int(self.dynamic))

    def update(self, z: np.ndarray, log: list) -> float:
        q = .5+.47*np.tanh(6*z)
        before = self.post
        weighted = before*np.stack((q, 1.-q))
        probability = float(weighted.sum())
        self.loss -= float(np.log(probability))
        self.post = weighted/probability*.997+.0005
        step = float(np.linalg.norm(self.post-before))
        self.max_step_error = max(self.max_step_error, near(log, [step, 1., 0], 'online step'))
        self.cards.append(z)
        if self.dynamic:
            # Ex post check at each prefix. Never used to choose the next question.
            likelihood = self.options @ backward(self.cards).reshape(2, 3).mean(0)
            loss = -np.log(self.credit@likelihood)
            err = near(loss, self.loss, 'backward vs forward')
            self.max_backward = max(self.max_backward, err)
            if len(self.cards) == 1:
                credit = self.credit*likelihood/(self.credit@likelihood)
                movement = near(credit, self.credit, 'first answer changed source credibility')
                self.max_credit_first = max(self.max_credit_first, movement)
        if len(self.cards) == 1:
            near(self.post.sum(0), .997*before.sum(0)+.001, 'first answer changed name')
        self.scan()
        return step

    def split_gain(self, x: np.ndarray, pair: int, gain: float, row: dict) -> None:
        """Post hoc information decomposition, after committing but before reading a reply."""
        if not self.dynamic:
            return
        # Replay all previous evidence here solely to label a purchase for the auditor.
        joint = np.tile(self.options, (1, 2)) * self.credit[:, None]/2.
        for z in self.cards:
            q = .5+.47*np.tanh(6*z)
            joint *= np.r_[q, 1.-q]
            joint = (.997*joint+.0005*joint.sum(1, keepdims=True))/joint.sum()
        near(joint.sum(0), self.post.ravel(), 'prefix source marginal')
        p = joint.sum(1)
        q = .5+.47*np.tanh(6*(x[R]-x[L]))
        q = np.hstack((q, 1.-q))
        by_source = q @ (joint/p[:, None]).T

        def entropy(r):
            return -r*np.log(r)-(1.-r)*np.log1p(-r)

        conditional = entropy(by_source)-entropy(q) @ (joint/p[:, None]).T
        within = conditional @ p
        between = entropy(by_source @ p)-entropy(by_source) @ p
        near(within[pair]+between[pair], gain, 'information chain rule')
        check(between.min() > -1.e-11 and within.min() > -1.e-11, 'information negativity')
        if not self.cards:
            near(between, 0., 'initial source evidence')
            return
        check(abs(float(within.max())-.065) > 1.e-11, 'ambiguous information threshold')
        row['within_nats'] += float(within[pair])
        row['between_nats'] += max(0., float(between[pair]))
        row['required'] += int(within.max() < .065)
        row['required_selected'] += int(within[pair] < .065)
        row['recent_low'] += int(conditional[:, 0].max() < .065)

    def seal(self, row: dict, log: dict) -> None:
        v = self.post[0]-self.post[1]
        good = [z for z in self.cards if z@v > 2.e-9]
        anchor = min(good, key=lambda z: round(float(z@v), 10), default=np.zeros(3))
        margin = float(anchor@v)
        check(1 <= len(self.cards) == log['paid'] <= 8, 'lesson payment')
        near(self.post.ravel(), log['post'], 'final posterior')
        near(v, log['weights'], 'sealed scores')
        near(margin, log['margin'], 'sealed margin')
        row.update(paid=len(self.cards), anchor=int(margin > 0.), loss=self.loss)
        if self.dynamic:
            likelihood = self.options @ backward(self.cards).reshape(2, 3).mean(0)
            end_credit = self.credit*likelihood/(self.credit@likelihood)
            row.update(start=self.credit.tolist(), end=end_credit.tolist(),
                       movement=float(abs(end_credit-self.credit).sum()/2),
                       expert=(-np.log(likelihood)).tolist())
            near(row['start'], log['start'], 'opened credit')
            near(row['expert'], log['experts'], 'source likelihoods')
            near(row['loss'], log['loss'], 'online loss')
            near(row['end'], log['end'], 'credit after backward pass')
            if len(self.names) < 6 or self.mode == 'no_old':
                near(end_credit[1], end_credit[2], 'indistinguishable sources')
            if len(self.names) < 3:
                near(end_credit, UNIFORM, 'first visits')
            self.credit = end_credit
        self.names.append(self.key)
        self.table.append((self.post, anchor, margin))
        self.scan()

    def finish(self, log: dict) -> dict:
        guard = log['guard']
        check((guard['checks'], guard['clips']) == (self.checked, self.clips), 'guard count')
        near(self.minimum, guard['ratio'], 'lowest ratio', 1.e-7)
        if self.mode != 'solo':
            check(self.reversed == guard['reversed'], 'reversed count')
        check(log['peak'] == self.peak and log['end'] == 768+48*int(self.dynamic), 'array bytes')
        return dict(checks=self.checked, clips=self.clips, reversed=self.reversed,
                    touched=len(self.clipped), flipped=len(self.flipped), minimum=self.minimum,
                    peak=self.peak, end=log['end'], backward_peak=self.peak_back,
                    step_error=self.max_step_error, identity_error=self.max_backward,
                    first_credit_error=self.max_credit_first)


def action(gap: float, first: int, second: int) -> int:
    return int(gap > 1.e-12 or (abs(gap) <= 1.e-12 and second < first))


def budget(student: Ledger, buy: bool, gain: float, row: dict) -> None:
    """Count reasons at noninitial opportunities using a source-independent information cap."""
    def entropy(x):
        return -x*np.log(x)-(1.-x)*np.log1p(-x)

    distance = np.abs(SIGNS @ (student.post[0]-student.post[1])).min()
    upper = entropy(.5+.47*distance)-entropy(.03)
    check(gain < upper+1.e-10, 'exceeds symmetric channel capacity')
    m = student.post.max()
    if m > .5:
        check(upper <= entropy(.03+.94*(1.-m))-entropy(.03)+1.e-10, 'confidence bound')
    if buy:
        row['purchased'] += 1
        row['after_confident'] += int(m >= .8 and len(student.cards) >= 2)
    elif gain >= .065:
        check(len(student.cards) == 8, 'uncapped high-information purchase skipped')
        row['capped'] += 1
    elif upper < .065:
        row['posterior_limit'] += 1
    else:
        row['menu_limit'] += 1


def audit_record(seed: int, mode: str, record: dict, tasks: list, held: set, seen: tuple) -> dict:
    student = Ledger(mode)
    games = record['games']
    check(len(games) == 21 and len(record['lessons']) == 9, 'length')
    gen = random.Random(f'stream42/{seed}')
    layouts, fingerprints, replies = seen
    n = 0
    rows = []
    for i, (target, key, axis, _, sign) in enumerate(tasks):
        guard_start = student.checked, student.clips, student.reversed
        student.begin(key)
        which = divmod(target, 3)[axis]
        row = dict(initial=float(student.post[:, which].sum()), steps=[], correct=0,
                   teaching_calls=0, review=0, review_calls=0, review_ok=0, half_ok=0,
                   fixed_ok=0, half_different=0, fixed_different=0, moves=0, ns=[],
                   within_nats=0., between_nats=0., required=0, required_selected=0, recent_low=0)
        row.update(dict.fromkeys(BUDGET, 0))
        schedule = [(i, s, False) for s in gen.sample(range(3), 2)]
        if i%3 == 2:
            schedule.append((i//3, gen.randrange(3), True))
        for index, (lesson, style, review) in enumerate(schedule):
            g = games[n]
            check((g['idx'], g['style'], g['review']) == (lesson, style, review), 'class schedule')
            board(seed, n, g, held, layouts)
            row['moves'] += len(g['history'])
            for k, event in enumerate(g['events']):
                depth = TIMES[k]
                x = np.asarray(event['x'])
                check(x.shape == (16, 3) and np.isfinite(x).all(), 'bad scores')
                pts = event['points']
                prefix = n, tuple(g['history'][:depth])
                signature = sha256(x.tobytes()).hexdigest()
                check(fingerprints.setdefault(prefix, signature) == signature, 'model mismatch')
                if review:
                    pair, buy, gain = 0, False, 0.
                    weights, half, fixed, _ = student.recall(lesson)
                else:
                    pair, buy, gain = choose(x, student.post, 'bank', 8*index+k, len(student.cards))
                    weights = student.post[0]-student.post[1]
                a, b = int(L[pair]), int(R[pair])
                delta = x[b]-x[a]
                response = action(float(weights@delta), pts[a], pts[b])
                check(event['ij'] == [a, b] and event['buy'] == buy and event['act'] == response
                      and g['history'][depth] == pts[(a, b)[response]], 'decision before label')
                near(event['gain'], gain, 'menu information')
                if not review and index*8+k > 0:
                    budget(student, buy, gain, row)
                if buy:
                    student.split_gain(x, pair, gain, row)
                # Only after checking the commitments may a stored answer enter the update.
                charge = int(review or buy)*(1+int(tasks[lesson][0] >= 3))
                ns = event['ns']
                check(event['calls'] == charge and (event['change'] is not None) == buy
                      and 0 < event['field_ns'] <= ns[0] and (ns[1] > 0) == bool(charge)
                      and (ns[2] > 0) == buy and min(ns) >= 0, 'bill or timing')
                row['ns'].append([*ns, event['field_ns']])
                y = event['bit']
                if not charge:
                    check(y is None, 'unpaid label')
                    continue
                check(type(y) is int and y in (0, 1), 'invalid receipt')
                check(replies.setdefault((prefix, a, b), y) == y, 'inconsistent answer')
                if review:
                    alt = action(float(half@delta), pts[a], pts[b])
                    locked = action(float(fixed@delta), pts[a], pts[b])
                    row['review'] += 1
                    row['review_calls'] += charge
                    row['review_ok'] += int(y == response)
                    row['half_ok'] += int(y == alt)
                    row['fixed_ok'] += int(y == locked)
                    row['half_different'] += int(response != alt)
                    row['fixed_different'] += int(response != locked)
                else:
                    row['correct'] += int(y == response)
                    row['teaching_calls'] += charge
                    row['steps'].append(student.update((2*y-1)*delta, event['change']))
            n += 1
            if index == 1:
                row['final'] = float(student.post[:, which].sum())
                for name, distribution, index in [('identified', student.post.sum(0), which),
                                                   ('sign', student.post.sum(1), int(sign < 0))]:
                    unique = np.sum(np.abs(distribution-distribution.max()) < 1.e-10) == 1
                    row[name] = int(unique and np.argmax(distribution) == index)
                student.seal(row, record['lessons'][i])
        check(row['purchased'] == row['paid']-1 and sum(row[k] for k in BUDGET[:4]) == 15,
              'opportunity partition')
        row['checks'] = student.checked-guard_start[0]
        row['clips'] = student.clips-guard_start[1]
        row['reversed'] = student.reversed-guard_start[2]
        rows.append(row)
    result = dict(lesson=rows, guard=student.finish(record))
    if student.dynamic:
        result['bound'] = path_audit(rows, mode == 'fixed')
    return result


def match(a: dict, b: dict, length: int) -> None:
    """The same prefix must reproduce all actions, menus and purchases, excluding timing."""
    for first, second in zip(a['games'][:length], b['games'][:length], strict=True):
        check(first['history'] == second['history'], 'different shared history')
        for x, y in zip(first['events'], second['events'], strict=True):
            for key in ('points', 'ij', 'x', 'act', 'buy', 'calls', 'bit'):
                check(x[key] == y[key], 'different common prefix')


def one(seed: int, keys: dict, base: dict, held: set, files: dict) -> dict:
    def read(path):
        binary = path.read_bytes()
        files[str(path.relative_to(DATA))] = sha256(binary).hexdigest()
        return json.loads(binary)

    original = read(DATA/'tide43_games'/f'{seed}.json')
    check(original['inputs'] == base and original['seed'] == seed, 'A log')
    records = dict(A_bank=original['arms']['bank'], solo=original['arms']['solo'])
    for mode in BRANCHES:
        raw = read(GAMES/f'{seed}_{mode}.json')
        check(raw['seed'] == seed and raw['mode'] == mode and raw['inputs'] == keys, 'B log')
        records[mode] = raw['record']
    signs = random.Random(f'side42/{seed}')
    change = random.Random(f'tide43/{seed}').choice((-1, 1))
    tasks = [(*v, signs.choice((1, -1))) for v in curriculum(seed)]
    other = [(t, NAMES[(NAMES.index(k)+change)%3] if 3 <= i < 6 else k, a, c, s)
             for i, (t, k, a, c, s) in enumerate(tasks)]
    for alias in NAMES:
        classes = [divmod(t, 3)[a] for t, k, a, c, s in other if k == alias]
        check(len(classes) == 3 and classes[0] == classes[2] != classes[1], 'remapping')
    seen = {}, {}, {}
    out = {}
    for mode in MODES:
        lessons = tasks if mode in ('stable', 'A_bank') else other
        out[mode] = audit_record(seed, mode, records[mode], lessons, held, seen)
        match(records['bank'], records[mode], 7)
    match(records['bank'], records['no_old'], 14)
    match(records['bank'], records['fixed'], 9)
    out['unique'] = dict(games=len(seen[0]), menus=len(seen[1]), replies=len(seen[2]))
    return out


def summarize(records: list) -> dict:
    out = {}
    selections = {k: slice(3*j, 3*j+3) for j, k in enumerate(STAGES)}
    for stage, selected in {**selections, 'all': slice(None)}.items():
        rows = [r for record in records for r in record['lesson'][selected]]
        totals = ('paid', 'correct', 'teaching_calls', 'review', 'review_calls', 'review_ok',
                  'half_ok', 'fixed_ok', 'half_different', 'fixed_different', 'moves',
                  'anchor', 'identified', 'sign', 'checks', 'clips', 'reversed')
        result = {k: sum(r[k] for r in rows) for k in totals}
        values = np.array([v for r in rows for v in r['steps']])
        ns = np.array([t for r in rows for t in r['ns']])
        result.update(actions=len(ns), nonzero=int((values > 1.e-12).sum()),
                      mean_step=float(values.mean()),
                      latency_ns={k: np.quantile(t[t > 0], [.5, .95]).tolist()
                                  for k, t in zip(('decide', 'answer', 'update', 'field'), ns.T,
                                                  strict=True)})
        for k in ('initial', 'final', 'loss', 'expert', 'start', 'end', 'movement'):
            if k in rows[0]:
                result[k] = np.mean([r[k] for r in rows], axis=0).tolist()
        result['budget'] = {k: sum(r[k] for r in rows) for k in BUDGET}
        if 'expert' in rows[0]:
            info = ('required', 'required_selected', 'recent_low', 'within_nats', 'between_nats')
            result['information'] = {k: sum(r[k] for r in rows) for k in info}
            result['information']['n'] = result['paid']-len(rows)
        out[stage] = result
    guards = [r['guard'] for r in records]
    out['guard'] = {k: op(r[k] for r in guards) for ks, op in [
        (('minimum',), min),
        (('checks', 'clips', 'reversed', 'touched', 'flipped'), sum),
        (('peak', 'end', 'backward_peak', 'identity_error', 'step_error', 'first_credit_error'), max),
    ] for k in ks}
    if 'bound' in records[0]:
        bounds = [r['bound'] for r in records]
        out['bound'] = {k: float(np.mean([r[k] for r in bounds]))
                        for k in ('loss', 'best_constant', 'excess', 'constant_penalty')}
        out['bound'].update(min_slack=min(r['min_slack'] for r in bounds),
                            worst_excess=max(r['excess'] for r in bounds),
                            max_error=max(r['error'] for r in bounds))
    return out


def audit(seeds: Iterable[int]) -> None:
    """Read fully published students in order. Only save after the complete series passes."""
    torch.set_num_threads(1)
    keys, base, params, held = provenance()
    source = digest(Path(__file__))
    files, students = {}, {}
    for seed in seeds:
        check(seed == 43101+len(students) and seed <= 43118, 'seed sequence')
        students[str(seed)] = one(seed, keys, base, held, files)
        print(seed, students[str(seed)]['unique'], flush=True)
    report = {m: summarize([s[m] for s in students.values()]) for m in MODES}
    for mode, stats in report.items():
        print(mode, stats['all']['paid'], stats['guard'], stats.get('bound'))
    if len(students) == 1:
        return
    check(len(students) == 18 and len(files) == 108, 'incomplete release')
    check(source == digest(Path(__file__)), 'checker changed')
    check(provenance() == (keys, base, params, held), 'source drift')
    for s in students.values():
        for m in MODES:
            for r in s[m]['lesson']:
                del r['ns']
    for name, expected in files.items():
        check(digest(DATA/name) == expected, 'log changed')
    deps = [Path(__file__), DATA.parent/'crossing42_audit.py', DATA.parent/'strait41_audit.py',
            DATA.parent/'strait41_alias_audit.py', DATA.parent/'inlet40_audit.py',
            DATA/'tide43_online.json', DATA/'tide43_exam.json']
    result = dict(logs=files, inputs=keys, parameters=params, sources={p.name: digest(p) for p in deps},
                  comparison=report, students=students, paths=len(PATHS))
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'changed result')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, indent=1, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--first', action='store_true')
    audit(range(43101, 43102 if parser.parse_args().first else 43119))
