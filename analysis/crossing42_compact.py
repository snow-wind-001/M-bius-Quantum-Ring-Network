"""Replay E42B bank on its purchased trajectory only. No exam, model checkpoints or teacher."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import numpy as np

from mqr.studies.arc_engine import L, R
from mqr.studies.crossing42_compact import Compact
from mqr.studies.crossing42_student import Student, require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'analysis/results'
OUT = DATA/'crossing42_compact.json'
SEEDS = tuple(range(42101, 42119))
TOL = 1.e-9


def names(seed: int) -> list[str]:
    """Recover only same-name equivalence from E37 rotations, ignoring all hidden meanings."""
    rng = random.Random(f'pair37:{seed}')
    for _ in range(8):  # two permutations and six wording shuffles
        rng.sample(range(3), 3)
    return [str((i + (seed % 2)*k) % 3)
            for k in rng.sample(range(3), 3) for i in rng.sample(range(3), 3)]


def state_bytes(student: Student) -> dict:
    """Comparable live numeric arrays and Python metadata on this interpreter."""
    index = student.latest if isinstance(student, Compact) else student.shared
    arrays = student.blocks.copy()
    if not isinstance(student, Compact):
        arrays += list(index.values())
    extra = sys.getsizeof(index) + sys.getsizeof(student.aliases) + sys.getsizeof(student.blocks)
    if isinstance(student, Compact):
        extra += sum(sys.getsizeof(v) for v in index.values())
    extra += sum(sys.getsizeof(a)-a.nbytes for a in arrays)
    return dict(peak=student.peak, final=student.memory(), metadata=extra,
                total=student.memory()+extra, index=len(index), blocks=len(student.blocks))


def errors() -> dict:
    return dict(max_abs={}, disagreements=Counter(), checks=Counter(), minimum=1.)


def compare(report: dict, key: str, actual, expected, tol: float = TOL) -> None:
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, key+' shape')
    gap = float(np.max(np.abs(a-b)))
    require(np.isfinite(gap), key+' nonfinite')
    report['checks'][key] += 1
    report['max_abs'][key] = max(report['max_abs'].get(key, 0.), gap)
    report['disagreements'][key] += int(gap > tol)


def review(report: dict, student: Student, old: Student) -> None:
    """Compare every old readout and check anchored behavior against original margins."""
    for j in range(len(old.aliases)):
        row = old.read(j)
        w = student.recall(j)
        compare(report, 'packet', student.read(j), row)
        compare(report, 'recall', w, old.recall(j))
        if row[9] > 1.e-9:
            ratio = float(w @ row[6:9] / row[9])
            report['minimum'] = min(report['minimum'], ratio)
            report['checks']['original_guard'] += 1
            report['disagreements']['original_guard'] += int(ratio < .75-1.e-7)


def hit(w: np.ndarray, delta: np.ndarray, tie) -> np.ndarray:
    gap = delta @ w
    return np.where(np.abs(gap) <= 1.e-12, tie, gap > 0.)


def timings() -> dict:
    return {k: defaultdict(list) for k in ('stored', 'ring', 'table')}


def replay(seed: int, arm: dict, times: dict) -> dict:
    """Restore student, compact ring and table. Intervention always sees the same purchases."""
    actors = dict(stored=Student(), ring=Compact(), table=Compact(direct=True))
    bank = actors['stored']
    cut = Compact(inherit=False)
    report = {k: errors() for k in actors}
    keys = names(seed)
    bill = Counter()
    receipts = []
    require(len(arm['lessons']) == 9 and len(arm['games']) == 21, 'course count')
    games = iter(arm['games'])

    turns = Counter()

    def step(method, *args):
        out = {}
        order = list(actors.items())
        start = turns[method] % len(order)
        turns[method] += 1
        for name, actor in order[start:]+order[:start]:
            func = getattr(actor, method)
            t = perf_counter_ns()
            out[name] = func(*args)
            times[name][method].append(perf_counter_ns()-t)
        return out

    def check_state(phase):
        for name, actor in actors.items():
            if phase != 'close':
                compare(report[name], phase, actor.post, bank.post)
                if phase == 'prior':
                    compare(report[name], 'name_prior', actor.post[:3]+actor.post[3:],
                            bank.shared[bank.active])
            review(report[name], actor, bank)

    def play(index: int, audit: bool, diagnostic: dict) -> None:
        game = next(games)
        require(game['idx'] == index and game['review'] == audit and len(game['events']) == 8,
                'game order')
        bill['games'] += 1
        for event in game['events']:
            x = np.asarray(event['x'], float)
            pts = event['points']
            choices = step('choose', x, pts, index if audit else None)
            for k, (ij, act, buy, info) in choices.items():
                compare(report[k], 'pair', ij, event['ij'], 0.)
                compare(report[k], 'review_action' if audit else 'action', act, event['act'], 0.)
                compare(report[k], 'purchase', int(buy), int(event['buy']), 0.)
                compare(report[k], 'information', info, event['gain'])
            a, b = event['ij']
            delta = x[b]-x[a]
            if not audit and bank.count == 2:
                require(len(cut.cards) == len(bank.cards) == 1, 'first purchase')
                gaps = x[R]-x[L]
                tie = np.asarray(pts)[R] < np.asarray(pts)[L]
                aa = hit(actors['ring'].p, gaps, tie)
                bb = hit(cut.p, gaps, tie)
                diagnostic['changed_pairs_after_first'] = int(np.count_nonzero(aa != bb))
            bit = event['bit']
            bill['actions'] += 1
            require(not (audit and event['buy']), 'paid review')
            if audit or event['buy']:
                require(type(bit) is int and bit in (0, 1) and event['calls'] in (1, 2), 'answer')
                bill['review' if audit else 'teaching'] += 1
                bill['calls'] += event['calls']
            else:
                require(bit is None and not event['calls'], 'unpaid answer')
            if not event['buy']:
                require(event['change'] is None, 'unpaid update')
                continue
            first = not bank.cards
            if first:
                previous = actors['ring'].post.copy()
                reset = cut.post.copy()
            else:
                tie = pts[b] < pts[a]
                diagnostic['later_paid'] += 1
                diagnostic['ring_correct'] += int(hit(actors['ring'].p, delta, tie) == bit)
                diagnostic['cut_correct'] += int(hit(cut.p, delta, tie) == bit)
            updates = step('update', delta, bit)
            cut.update(delta, bit)
            if first:
                ring = actors['ring'].post
                change = (ring-previous) - (cut.post-reset)
                diagnostic.update(prior_l1=float(np.abs(previous-reset).sum()),
                                  posterior_l1=float(np.abs(ring-cut.post).sum()),
                                  update_l2=float(np.linalg.norm(change)))
            for name, update in updates.items():
                compare(report[name], 'update', update, event['change'])
            check_state('post')

    for j, (alias, row) in enumerate(zip(keys, arm['lessons'], strict=True)):
        step('begin', alias)
        cut.begin(alias)
        check_state('prior')
        diagnostic = dict(later_paid=0, ring_correct=0, cut_correct=0)
        for _ in range(2):
            play(j, False, diagnostic)
        receipts.append(diagnostic)
        for name, student in actors.items():
            compare(report[name], 'billed', len(student.cards), row['paid'], 0.)
            compare(report[name], 'end_post', student.post, row['post'])
        step('seal')
        cut.seal()
        for name, student in actors.items():
            compare(report[name], 'end_weights', student.recall(j), row['weights'])
            compare(report[name], 'end_margin', student.read(j)[9], row['margin'])
        check_state('close')
        if j % 3 == 2:
            play(j//3, True, diagnostic)
    require(bank.memory() == arm['end'] and bank.peak == arm['peak'], 'old memory')
    for name, student in actors.items():
        guard = [student.checked, student.clips, student.reversed, student.minimum]
        logged = [arm['guard'][k] for k in ('checks', 'clips', 'reversed', 'ratio')]
        compare(report[name], 'guard_totals', guard, logged, 1.e-7)
    return dict(checks=report, billed=bill, memory={k: state_bytes(s) for k, s in actors.items()},
                cut=receipts, clips=bank.clips, reversals=bank.reversed)


def stress(length: int = 120) -> dict:
    """Repeated alternating evidence for three names. Observe finite precision and cost."""
    rng = np.random.default_rng(420042)
    reference = Student()
    students = {'ring': Compact(), 'table': Compact(direct=True)}
    results = {k: errors() for k in students}
    for j in range(length):
        alias = str(j % 3)
        signed = rng.uniform(-1., 1., (2, 3))
        reference.begin(alias)
        for k, learner in students.items():
            learner.begin(alias)
            compare(results[k], 'prior', learner.post, reference.post)
        for i, d in enumerate(signed):
            answer = (i+j) % 2
            reference.update(d, answer)
            for k, learner in students.items():
                learner.update(d, answer)
                compare(results[k], 'post', learner.post, reference.post)
        reference.seal()
        for k, learner in students.items():
            learner.seal()
            review(results[k], learner, reference)
    all_states = dict(stored=reference, **students)
    return dict(length=length, comparisons=results,
                memory={k: state_bytes(s) for k, s in all_states.items()},
                guard_counts={k: [s.checked, s.clips, s.minimum] for k, s in all_states.items()})


def combine(details: list) -> dict:
    checks = {}
    for k in details[0]['checks']:
        rows = [r['checks'][k] for r in details]
        checks[k] = dict(minimum=min(r['minimum'] for r in rows),
                         max_abs={s:max(r['max_abs'][s] for r in rows) for s in rows[0]['max_abs']},
                         checks=sum((r['checks'] for r in rows), Counter()),
                         differences=sum((r['disagreements'] for r in rows), Counter()),
                         peak=max(r['memory'][k]['peak'] for r in details))
    cut = []
    for first in (True, False):
        cases = [x for r in details for j, x in enumerate(r['cut']) if (j < 3) == first]
        f = lambda key: [c[key] for c in cases]
        cut.append(dict(lessons=len(cases), changed=sum(x > TOL for x in f('update_l2')),
                        changed_after_first=sum(x > 0 for x in f('changed_pairs_after_first')),
                        comparisons=120*len(cases),
                        **{key:sum(f(key)) for key in ('later_paid','ring_correct','cut_correct',
                                                       'changed_pairs_after_first')},
                        **{key:float(np.mean(f(key))) for key in ('prior_l1','posterior_l1','update_l2')}))
    # Resample independent students. Later cards are weighted by their actual count.
    stats = np.asarray([[sum(v[key] for v in r['cut'][3:]) for key in
                         ('later_paid', 'ring_correct', 'cut_correct',
                          'changed_pairs_after_first')] for r in details])
    n = len(details)
    group = np.vstack((np.ones(n), np.random.default_rng(424208).multinomial(
        n, np.full(n, 1./n), 2500)))
    counts, ring, fresh, changed = (group @ stats).T
    require(counts.min() > 0, 'missing later comparisons')
    def interval(x):
        return [float(x[0]), *np.quantile(x[1:], [.025, .975]).tolist()]
    cut[1]['accuracy_delta'] = interval((ring-fresh)/counts)
    cut[1]['changed_fraction'] = interval(changed/(120*6*n))
    return dict(checks=checks, billed=sum((r['billed'] for r in details), Counter()),
                clips=sum(r['clips'] for r in details), reversals=sum(r['reversals'] for r in details),
                cut=dict(first=cut[0], repeated=cut[1]))


def main() -> None:
    source = {}
    records = []
    times = timings()
    for seed in SEEDS:
        path = DATA/'crossing42_games'/f'{seed}.json'
        raw = path.read_bytes()
        source[path.name] = sha256(raw).hexdigest()
        log = json.loads(raw)
        require(seed == log['seed'], 'seed')
        for filename in ('mqr/studies/crossing42_student.py', 'mqr/studies/cove_student.py',
                         'experiments/berth_board.py', 'experiments/crossing42_run.py',
                         'experiments/strait41_alias.py'):
            require(log['inputs'][filename] == sha256((ROOT/filename).read_bytes()).hexdigest(),
                    'source mismatch')
        records.append(replay(seed, log['arms']['bank'], times))
    data = dict(seeds=SEEDS, hashes=source, tolerance=TOL, summary=combine(records), details=records,
                stress=stress())
    elapsed = {k: {a: [int(np.median(c)), int(np.quantile(c, .95))]
                   for a, c in t.items()} for k, t in times.items()}
    if OUT.exists():
        prior = json.loads(OUT.read_bytes())
        del prior['latency_ns']
        current = json.loads(json.dumps(data))
        for record in (current, prior):
            for row in [*record['details'], record['stress']]:
                for entry in row['memory'].values():
                    del entry['metadata'], entry['total']
        require(current == prior, 'changed compact replay')
    else:
        with OUT.open('x') as f:
            json.dump(dict(data, latency_ns=elapsed), f, ensure_ascii=False, indent=1, allow_nan=False)
    print(data['summary'])
    print(elapsed)


if __name__ == '__main__':
    main()
