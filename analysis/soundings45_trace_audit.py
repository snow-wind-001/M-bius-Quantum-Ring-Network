"""Replay the E45 receipts in a direct table, without executing a network or a teacher."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np

from analysis import quay44_cycle_audit as old
from analysis import soundings45_panel_audit as panels
from analysis.strait41_alias_audit import curriculum
from analysis.strait41_audit import GoBoard, L, R, TIMES, canonical, check, menu, replay
from analysis.quay44_audit import information
from analysis.crossing42_audit import fill


DATA = Path(__file__).resolve().parent / 'results'
DIR = DATA / 'soundings45_games'
OUT = DATA / 'soundings45_trace_audit.json'
SEEDS = tuple(range(45101, 45119))
ARMS = ('more_memory', 'more_fresh', 'pair_memory', 'pair_fresh', 'pair_joint', 'pair_reset')
REVIEW = (0, 1, 2, 3, 6, 9)
NAMES = ('青', '橙', '紫')


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def script(seed: int) -> list:
    """Rebuild 18 targets and frozen explicit-cue predictions for scoring only."""
    courses = curriculum(seed)
    rng = random.Random(f'soundings45/{seed}')
    step = rng.choice((-1, 1))
    tasks = []
    for start, shift in ((0, 0), (3, step), (0, 0), (3, -step), (0, 0), (6, 0)):
        selected = rng.sample(courses[start:start + 3], 3)
        for target, alias, axis, cue in selected:
            name = NAMES[(NAMES.index(alias) + shift) % 3]
            tasks.append((target, name, axis, cue, rng.choice((-1, 1))))
    groups = []
    for i in range(0, 18, 3):
        group = tasks[i:i + 3]
        groups.append({item[0] for item in group})
        check({item[1] for item in group} == set(NAMES), 'missing name')
        for axis in range(2):
            check({divmod(q[0], 3)[axis] for q in group} == set(range(3)), 'incomplete triples')
    check(groups[0] == groups[2] == groups[4] and groups[1] == groups[3]
          and len(set.union(*groups)) == 9, 'invalid first exposure')
    return tasks


def exam_boards() -> set:
    """Block all D4-equivalent held-out openings and labeled positions."""
    panels.check_inputs()
    result = set()
    for name, indices in panels.INDICES.items():
        first, labeled, _ = replay(panels.panel.load(name), indices)
        check(result.isdisjoint(first | labeled), 'panel overlap')
        result |= first | labeled
    return result


def other_mean(matrix: np.ndarray) -> np.ndarray:
    """Leave out comparison i when summarizing row i of a square matrix."""
    return (matrix.sum(1) - matrix.diagonal()) / (len(matrix) - 1)


def forecast(delta: np.ndarray, prior: np.ndarray, tie: np.ndarray) -> dict:
    """Rebuild every question via conditional moments and decision regret.

    Inputs are pair contrasts [m,3], probabilities [6] and right-on-tie flags [m].
    All outputs are vectors of length m computed before the student sees any reply.
    """
    n = len(delta)
    check(n >= 2 and delta.shape == (n, 3) and prior.shape == (6,) and tie.shape == (n,)
          and np.isfinite(delta).all() and np.min(prior) >= 0. and abs(prior.sum()-1.) < 1.e-10,
          'invalid menu')
    # Signed conditional expected answer C=2q-1 and raw score by hypothesis.
    raw = np.column_stack((delta, -delta))
    c = .94*np.tanh(6.*raw)
    mean = c @ prior
    moment = (c*prior) @ c.T
    info = information(prior.reshape(2, 3), ((1.+c)/2).reshape(n, 2, 3))
    initial = raw @ prior
    old_action = np.where(np.abs(initial) <= 1.e-12, tie, initial > 0.)
    old_regret = np.maximum(0., np.where(old_action, -mean, mean))
    bayes = .5*np.maximum(np.abs(moment)-np.abs(mean), 0.)
    new_regret = np.zeros_like(moment)
    for y in (-1., 1.):
        # Uniform smoothing cancels in the signed readout, but scales the tie band.
        conditional = ((1.+y*c)*prior)/(1.+y*mean[:, None])
        gap = .997*(conditional @ raw.T)
        actions = np.where(np.abs(gap) <= 1.e-12, tie, gap > 0.)
        signed_mass = .5*(mean + y*moment)
        new_regret += np.maximum(0., np.where(actions, -signed_mass, signed_mass))
    potential = other_mean(bayes)
    before = (old_regret.sum()-old_regret)/(n-1)
    after = other_mean(new_regret)
    gain = potential + before - after
    return dict(info=info, action=gain, total=gain+.02*info,
                potential=potential, before=before, after=after)


def diagnostic(pred: dict) -> dict:
    """Describe both policies on an identical question menu and identical paid prefix."""
    i = int(pred['info'].round(10).argmax())
    a = int(pred['total'].round(10).argmax())
    pure = int(pred['action'].round(10).argmax())
    loss = float(pred['info'][i] - pred['info'][a])
    uplift = float(pred['action'][a] - pred['action'][i])
    potential = float(pred['potential'][a] - pred['potential'][i])
    before = float(pred['before'][a] - pred['before'][i])
    after = float(pred['after'][a] - pred['after'][i])
    check(abs(potential + before - after - uplift) < 1.e-12, 'regret decomposition')
    check(loss >= -1.01e-10 and uplift >= .02*loss-1.01e-10, 'wrong question ranking')
    return dict(first=i, selected=a, pure=pure, changed=int(a != i), adjusted=int(a != pure),
                info_loss=loss, uplift=uplift, potential=potential, before=before, after=after,
                selected_gain=float(pred['action'][a]), joint_gain=float(pred['action'][i]),
                negative=int(pred['action'][a] < -1.e-10),
                negative_joint=int(pred['action'][i] < -1.e-10))


class Clerk(old.Table):
    """Direct course archive, forward six-state kernel and three separate experts."""

    def __init__(self, arm: str, tasks: list):
        self.arm = arm
        self.method = arm.split('_')[1]
        self.action_aware = self.method in ('fresh', 'memory')
        self.queries = []
        super().__init__('target' if self.method in ('memory', 'joint') else 'solo', tasks)

    def begin(self, name: str) -> None:
        super().begin(name)
        if self.policy == 'target':
            self.experts = np.tile(self.options, (1, 2)) * .5
            self.mass = self.credit.copy()
            self.match('ensemble_start', self.mass @ self.experts, self.initial.ravel())

    def update(self, signed: np.ndarray, change: list) -> None:
        super().update(signed, change)
        if self.policy == 'target':
            # Run the three learners explicitly instead of deferring credit until closure.
            z = np.r_[signed, -signed]
            likelihood = .5 + .47*np.tanh(6.*z)
            components = self.experts * likelihood
            evidence = components.sum(1)
            self.mass *= evidence
            self.mass /= self.mass.sum()
            self.experts = .997*components/evidence[:, None]+.0005
            self.match('ensemble_step', self.mass @ self.experts, self.trace[-1].ravel())
            self.counts['credit_prefix'] += 1
            if len(self.cards) == 1:
                self.match('first_credit', self.mass, self.credit)
        if len(self.cards) == 1:
            self.match('first_side', self.trace[0][0], self.trace[0][1])

    def seal(self, row: dict) -> None:
        super().seal(row)
        if self.policy == 'target':
            self.match('ensemble_credit', self.mass, self.credit)
            self.match('credit', self.credit, row['credit'])
        else:
            check('credit' not in row, 'unexpected inherited credit')
        for k, restored in enumerate(self.readouts[-1]):
            check(np.array_equal(restored, self.readouts[k][k]), 'old response drift')
            self.counts['readouts'] += 1

    def choose(self, x: np.ndarray, points: list, index: int, review: bool) -> tuple:
        """Return a payment commitment and point indices before reading the logged answer."""
        k, utility, buy = 0, 0., False
        note = None
        if review:
            weights = self.recall(index)[0]
        else:
            p = self.trace[-1]
            weights = p[0] - p[1]
            n = len(self.cards)
            buy = n < 2 or (n < 4 and round(float(p.max()), 12) < .8)
            delta = x[R] - x[L]
            if buy:
                pts = np.asarray(points)
                prediction = forecast(delta, p.ravel(), pts[R] < pts[L])
                note = diagnostic(prediction)
                if n == 0:
                    check(np.max(abs(prediction['before'])) < 1.e-12, 'first regret')
                k = note['selected' if self.action_aware else 'first']
                utility = float(prediction['total' if self.action_aware else 'info'][k])
            else:
                q = .5 + .47*np.tanh(6.*delta)
                info = information(p, np.stack((q, 1.-q), axis=1))
                utility = float(info[info.round(10).argmax()])
        a, b = int(L[k]), int(R[k])
        gap = float(weights @ (x[b] - x[a]))
        act = int(points[b] < points[a]) if abs(gap) <= 1.e-12 else int(gap > 0.)
        return [a, b], act, buy, utility, note


def replay_game(seed: int, clerk: Clerk, game: dict, index: int, review: bool, style: int,
                exams: set, checked: set) -> None:
    """Verify legal history, public points, trajectory and receipts in chronological order."""
    number = clerk.counts['games']
    history = game['history']
    check(game['style'] == style and game['review'] is review and game['idx'] == index
          and len(game['events']) == 8 and history[-2:] == [100, 100] and 48 < len(history) < 425,
          'wrong game')
    opening = random.Random(330000000+100*(20000000+seed)+number)
    continuation = random.Random(420010000+seed*100+number)
    signature = (seed, number, style, tuple(history))
    board, visits = GoBoard(10), [0]*100
    for depth, move in enumerate(history):
        if depth % 4 == 0 and 8 <= depth <= 48:
            check(canonical(board) not in exams, 'held-out board')
        if depth not in TIMES:
            if signature not in checked:
                point = menu(board, opening, 1)[0] if depth < 8 else fill(board, style, continuation, visits)
                check(move == point, 'continuation')
            board.play(move)
            continue
        t = TIMES.index(depth)
        event = game['events'][t]
        pts = menu(board, random.Random(421100000+seed*1000+number*10+t), 16)
        x = np.asarray(event['x'], float)
        check(x.shape == (16, 3) and np.isfinite(x).all(), 'invalid menu')
        pair, act, buy, utility, note = clerk.choose(x, pts, index, review)
        check(event['points'] == pts and event['ij'] == pair and event['buy'] is buy
              and type(event['act']) is int and event['act'] == act and pts[pair[act]] == move,
              'pre-answer commitment')
        clerk.match('utility', utility, event['gain'])
        if buy:
            check(t == len(clerk.cards), 'payment after stopping')
        board.play(move)
        clerk.counts['actions'] += 1
        receipt = buy or review
        calls = (1+int(clerk.tasks[index][0] >= 3))*int(receipt)
        costs = event['ns']
        check(0 < event['field_ns'] <= costs[0] and (costs[1] > 0) == receipt
              and (costs[2] > 0) == buy, 'timing or billing')
        check(event['calls'] == calls and (event['change'] is not None) == buy, 'payment')
        if not receipt:
            check(event['bit'] is None, 'unpaid answer')
            continue
        bit = event['bit']
        check(type(bit) is int and bit in (0, 1), 'invalid answer')
        group = 'review' if review else 'teaching'
        clerk.counts[group] += 1
        clerk.counts[group + '_calls'] += calls
        clerk.counts[group + '_correct'] += int(act == bit)
        if buy:
            if not t:
                clerk.counts['first_paid'] += 1
                clerk.counts['first_correct'] += int(act == bit)
            clerk.update((2*bit-1)*(x[pair[1]]-x[pair[0]]), event['change'])
            clerk.queries.append(dict(lesson=index, number=t+1, correct=int(act==bit), **note))
    checked.add(signature)
    check(board.game_over, 'not terminal')
    clerk.counts['moves'] += len(history)
    clerk.counts['games'] += 1


def audit_student(seed: int, obj: dict, tasks: list, exams: set, checked: set) -> Clerk:
    """Replay one arm, including the six read-only visits to previous tasks."""
    student = Clerk(obj['arm'], tasks)
    styles = random.Random(f'soundings45/style/{seed}')
    record = obj['record']
    check(len(record['games']) == 24 and len(record['lessons']) == 18, 'incomplete stream')

    def play(index: int, review: bool) -> None:
        raw = record['games'][student.counts['games']]
        replay_game(seed, student, raw, index, review, styles.randrange(3), exams, checked)

    for i, (_, name, _, _, _) in enumerate(tasks):
        student.begin(name)
        play(i, False)
        student.seal(record['lessons'][i])
        if i % 3 == 2:
            play(REVIEW[i//3], True)
    student.inspect(obj)
    return student


def validate_sources(keys: dict, model: str) -> None:
    """Compare the immutable study and teacher fingerprints without executing the learner."""
    needed = {'experiments/soundings45_run.py', 'mqr/studies/soundings45_student.py',
              'analysis/soundings45_plan.md', 'experiments/quay44_cycle.py'}
    if model == 'pair':
        needed.update(('mqr/studies/soundings45_readout.py', 'analysis/results/soundings45_fit.json',
                       'experiments/soundings45_fit.py', 'analysis/soundings45_readout.md'))
        needed.update(f'analysis/results/soundings45_maps/{s}.json' for s in range(11000, 12080, 40))
        check(all(keys[k] == v for k, v in json.loads((DATA/'soundings45_fit.json').read_bytes())
                  ['inputs'].items()), 'different residual fit')
    check(needed <= keys.keys(), 'missing study dependency')
    old.common.inputs(keys, json.loads(panels.panel.PATHS['online'].read_bytes())['inputs'])


def signatures(games: list) -> tuple:
    """Time-free trace digest and independent first-query commitments for each lesson."""
    initial = []
    rows = []
    for game in games:
        events = game['events']
        if not game['review']:
            first = events[0]
            start = [game['history'][:16], first['points'], first['x']]
            first_hash = sha256(json.dumps(start, separators=(',', ':')).encode()).hexdigest()
            a, b = first['ij']
            initial.append((first_hash, (a, b), first['points'][(a,b)[first['act']]], first['bit']))
        if len(rows) < 4:
            rows.append((game['history'], [[e[k] for k in ('points','ij','act','buy','bit','x')]
                                          for e in events]))
    return sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest(), initial


def read_streams(arms: tuple, seeds: tuple, deadline: float) -> tuple:
    """Process completed receipts as they appear, retaining no partial result file."""
    exams = exam_boards()
    waiting = {(seed, arm) for seed in seeds for arm in arms}
    histories = {seed: set() for seed in seeds}
    tasks = {seed: script(seed) for seed in seeds}
    students, sources, logs, starts = {}, {}, {}, {}
    while waiting:
        completed = []
        for seed, arm in sorted(waiting):
            path = DIR / f'{seed}_{arm}.json'
            if not path.exists():
                continue
            payload = path.read_bytes()
            logs[str(path.relative_to(DATA.parents[1]))] = sha256(payload).hexdigest()
            obj = json.loads(payload)
            model = arm.split('_')[0]
            if model not in sources:
                validate_sources(obj['inputs'], model)
                sources[model] = obj['inputs']
            check(obj['arm'] == arm and obj['seed'] == seed and obj['inputs'] == sources[model],
                  'wrong study or receipt identity')
            students[seed, arm] = audit_student(seed, obj, tasks[seed], exams, histories[seed])
            starts[seed, arm] = signatures(obj['record']['games'])
            completed.append((seed, arm))
            print(seed, arm, flush=True)
        waiting.difference_update(completed)
        if waiting and not completed:
            if time.monotonic() >= deadline:
                raise FileNotFoundError(f'missing {len(waiting)} receipts, first {min(waiting)}')
            time.sleep(3)
    for model, keys in sources.items():
        validate_sources(keys, model)
    for seed in seeds:
        for model in ('more', 'pair'):
            for m, f in (('memory', 'fresh'), ('joint', 'reset')):
                a, b = f'{model}_{m}', f'{model}_{f}'
                if a not in arms:
                    continue
                check(starts[seed, a][0] == starts[seed, b][0], 'different initial histories')
        if 'pair_fresh' in arms:
            for x, y in zip(starts[seed, 'pair_fresh'][1], starts[seed, 'pair_reset'][1], strict=True):
                check(x[0] == y[0], 'different first menu')
                if x[1] == y[1]:
                    check(x == y, 'same first pair, different receipt')
    return students, starts, dict(sorted(logs.items()))


def summarize_query(items: list) -> dict:
    """Compare expected action values at identical, actually observed pre-answer states."""
    if not items:
        return dict(n=0)
    totals = {k: sum(x[k] for x in items)
              for k in ('changed','adjusted','negative','negative_joint','correct')}
    averages = {k: float(np.mean([x[k] for x in items]))
                for k in ('info_loss','uplift','potential','before','after','selected_gain','joint_gain')}
    return dict(n=len(items), **totals, **averages)


def summarize(students: dict, arms: tuple, seeds: tuple) -> dict:
    totals = {}
    for arm in arms:
        group = [students[seed, arm] for seed in seeds]
        ledger = Counter()
        for student in group:
            ledger.update(student.counts)
        queries = [row for student in group for row in student.queries]
        checks = {k: max(s.errors[k] for s in group) for k in group[0].errors}
        report = dict(all=summarize_query(queries))
        for n in range(1, 5):
            report[f'query{n}'] = summarize_query([q for q in queries if q['number'] == n])
        for i in range(6):
            report[f'period{i+1}'] = summarize_query([q for q in queries if q['lesson']//3 == i])
        totals[arm] = dict(events=dict(ledger), questions=report, errors=checks)
        for code, direct in (('retained', False), ('control', True)):
            totals[arm][code] = {k: max(s.storage(direct)[k] for s in group) for k in ('peak','end')}
    return totals


MAPS = DATA/'soundings45_score.npz'


def grading_cases() -> dict:
    """Recompute point-difference operators, signed labels and exact ties independently."""
    sources = json.loads(MAPS.with_suffix('.json').read_bytes())['sources']
    for f in (MAPS, *panels.panel.PATHS.values(), DATA/'soundings45_fit.json', DATA/'soundings45_extra_audit.json'):
        check(digest(f) == sources[f.name], 'changed grading asset '+f.name)
    rows = panels.panel.load('online')
    points = np.array([r['points'] for r in rows])
    labels = np.array([r['ownership'] for r in rows])
    truths = {}
    for sign in (1, -1):
        target, _, ties = old.common.decisions(sign * labels, points, True)
        truths[sign] = target.reshape(9, -1)
    check(np.array_equal(ties.reshape(9, -1), truths[1] == truths[-1]), 'teacher sign')
    check(ties.sum((1, 2)).tolist() == json.loads(panels.OUT.read_bytes())['data']['online']['ties_by_task'],
          'different teacher ties')
    tie = (points[:, R] < points[:, L]).ravel()
    cases = {}
    with np.load(MAPS, allow_pickle=False) as data:
        for model in ('more', 'pair'):
            fields = data[f'online_{model}_scores']
            for sign in (1, -1):
                key = model if sign > 0 else model + '_white'
                answers = old.common.decisions(sign * fields, points, False)[0]
                ok = answers.reshape(9, -1) == truths[sign]
                np.testing.assert_array_equal(ok.reshape(9,120,360).sum(2), data[f'online_{key}_correct'])
            slope = {}
            for axis in (0, 1):
                for cue in range(3):
                    x = old.common.base.estimates(fields, points, axis, cue)
                    slope[axis, cue] = (x[:, R] - x[:, L]).reshape(-1, 3)
            cases[model] = truths, tie, slope
    return cases


def interval(values: np.ndarray) -> list:
    """First value is the observed estimate. Remaining values are paired resamples."""
    return [float(values[0]), *np.percentile(values[1:], (2.5, 97.5)).tolist()]


def first_question(students: dict, starts: dict, bank: dict) -> dict:
    """Both fresh arms begin every lesson at exactly the same menu and posterior.

    On that prefix both paid replies are known. This identifies the one-answer
    effect on the held-out exam without imputing an unpurchased label.
    """
    first, second = 'pair_fresh', 'pair_reset'
    same_move = []
    gains = []
    changes = []
    action = bank[first]['hits'].astype(np.int64)
    joint = bank[second]['hits'].astype(np.int64)
    np.testing.assert_array_equal(action[:, :, 0], joint[:, :, 0])
    for seed in SEEDS:
        left = students[seed, first]
        right = students[seed, second]
        alt = [q for q in right.queries if q['number'] == 1]
        choices = [q for q in left.queries if q['number'] == 1]
        start = starts[seed, first][1]
        other = starts[seed, second][1]
        same_move.append([int(x[2] == y[2]) for x,y in zip(start, other, strict=True)])
        for j, (x, y) in enumerate(zip(choices, alt, strict=True)):
            for k in x:
                if k != 'correct':
                    check(x[k] == y[k], 'different fresh opportunities')
            check((start[j][1] != other[j][1]) == x['changed'], 'inconsistent pair switch')
            check(np.array_equal(left.posts[j][0], right.posts[j][0])
                  and np.max(abs(left.posts[j][0] - 1./6)) < 1.e-12, 'different start')
        gains.append([x['uplift'] for x in choices])
        changes.append([x['changed'] for x in choices])
    delta = action[:, :, 1] - joint[:, :, 1]
    different = np.asarray(changes, bool)
    check(not delta[~different].any(), 'different result on identical pair')
    values = np.asarray(gains)
    avg = np.asarray(same_move)
    rng = np.random.default_rng(380013)

    def weights(n):
        return np.vstack((np.ones(n, dtype=np.int64),
                          rng.multinomial(n, np.full(n, 1./n), size=2500)))

    people, boards = weights(18), weights(120)
    out = {}
    for name, subset in (('all', slice(None)), ('unseen', slice(15, 18))):
        count = int(values[:, subset].size)
        empirical = delta[:, subset].sum(1)
        fees = different[:, subset]
        paired = ((people @ empirical)*boards).sum(1)
        out[name] = dict(n=count, changed=int(fees.sum()), different_moves=int((1-avg[:, subset]).sum()),
                         expected=interval(people @ values[:, subset].sum(1)/count),
                         observed=interval(paired/(count*43200)),
                         improved=int((delta[:, subset].sum(2) > 0).sum()),
                         worsened=int((delta[:, subset].sum(2) < 0).sum()))
    return out


def cue_diagnosis(cases: dict, members: list) -> dict:
    """Static intervention on the public cue, keeping hidden meaning and sign correct.

    The true meaning is used for grading only. No student receives this information.
    """
    result = {}
    for model, (truth, tie, slopes) in cases.items():
        details = []
        for member in members:
            for j, course in enumerate(member['arms'][f'{model}_memory']['courses']):
                target, sign = course['task'], course['sign']
                axis = int(member['seed'] % 2)
                expected = divmod(target, 3)[1-axis]
                cue = course['cue']
                if expected == cue:
                    continue
                correct = []
                for k in (cue, expected):
                    gap = sign*slopes[axis, k][:, course['truth']]
                    guess = np.where(np.abs(gap) <= 1.e-12, tie, gap > 0.)
                    correct.append(int((guess == truth[sign][target]).sum()))
                observed = {name: arm['courses'][j]['correct'][-1] for name, arm in member['arms'].items()
                            if name.startswith(model+'_')}
                details.append(dict(seed=member['seed'], lesson=j+1, target=target, expected=expected,
                                    cue=cue, static=correct, observed=observed))
        if not details:
            result[model] = dict(n=0)
            continue
        matrix = np.asarray([d['static'] for d in details])
        result[model] = dict(n=len(details), details=details, passes=(matrix >= 34560).sum(0).tolist(),
                             means=(matrix.mean(0)/43200.).tolist(),
                             actual_passed={k: sum(int(d['observed'][k]>=34560) for d in details)
                                            for k in details[0]['observed']})
    return result


def grade(students: dict, starts: dict, logs: dict, totals: dict) -> dict:
    cases = grading_cases()
    members = [dict(seed=s, arms={}) for s in SEEDS]
    arrays = {}
    bank = {}
    for arm in ARMS:
        case = cases[arm.split('_')[0]]
        grouped = []
        for i, seed in enumerate(SEEDS):
            student = students[seed, arm]
            courses, values = old.grade(student, case)
            members[i]['arms'][arm] = dict(courses=courses, ledger=student.counts,
                                           errors=student.errors, queries=student.queries)
            grouped.append(values)
        bank[arm] = {k: np.stack([entry[k] for entry in grouped]) for k in ('paid', 'hits', 'old')}
        for k, arr in bank[arm].items():
            arrays[f'{arm}_{k}'] = old.fingerprint(arr)
        trace = np.asarray([[v['checks'] for v in person['arms'][arm]['courses']] for person in members])
        arrays['trace_' + arm] = old.fingerprint(trace)
    controlled = first_question(students, starts, bank)
    return dict(logs=logs, arrays=arrays, members=members, totals=totals, first_question=controlled,
                explicit=cue_diagnosis(cases, members))


def ensure_signatures(files: dict) -> None:
    for path, fingerprint in files.items():
        check(digest(DATA.parents[1] / path) == fingerprint, 'changed source '+path)


def compare(path: Path) -> None:
    """Match every integer and all available charges against the primary calculations."""
    result = json.loads(OUT.read_bytes())
    ensure_signatures({**result['logs'], **result['sources']})
    count = 0
    with np.load(path, allow_pickle=False) as data:
        for key, expected in result['arrays'].items():
            x = data[key]
            check(old.fingerprint(x) == expected, 'different tally '+key)
            count += x.size
    print('matched arrays and integers', len(result['arrays']), count)
    summary = json.loads(path.with_suffix('.json').read_bytes())
    check(summary['arrays'] == digest(path), 'changed primary scores')
    for raw, value in result['logs'].items():
        registered = summary['sources']
        name = raw if raw in registered else str((DATA.parents[1]/raw).resolve())
        check(value == registered[name], 'different primary trajectory')
    for arm, report in result['totals'].items():
        costs = summary['ledger'][arm]
        events = Counter(report['events'])
        check(costs['paid'] == [events['teaching_correct'], events['teaching']]
              and costs['review'] == [events['review_correct'], events['review']]
              and costs['calls'] == events['teaching_calls'] + events['review_calls'],
              'different costs ' + arm)
        check(costs['control_peak'] == report['control']['peak']
              and costs['control_end'] == report['control']['end'], 'different table sizes')
        check(costs['guard'] == dict(checks=events['checks'], clips=0, reversed=events['reversed'])
              and costs['rejected'] == costs['adjusted'] == 0 and abs(costs['min_ratio']-1.) < 1.e-8,
              'different anchor checks')
        for key in ('actions', 'games', 'nonzero', 'moves', 'anchors', 'first_correct'):
            check(costs[key] == events[key], 'wrong '+key)
        check(costs['peak'] == report['retained']['peak']
              and costs['last'] == report['retained']['end'], 'wrong resident space')
    for period, label in (('all', 'all'), ('unseen', 'novel')):
        aim = summary['difference']['fresh_acquisition'][label]['first']
        np.testing.assert_allclose(result['first_question'][period]['observed'], aim, atol=1.e-12, rtol=0.)
    print('matched histories, first-answer intervals, billing and retained arrays', len(result['totals']))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', type=int, default=0, help='maximum run time to await missing records')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--model', choices=('more', 'pair'), help='read-only preview, skips exam scoring')
    mode.add_argument('--compare', type=Path, help='compare completed audit to the primary metrics')
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
        return
    deadline = time.monotonic() + args.wait
    arms = tuple(a for a in ARMS if not args.model or a.startswith(args.model+'_'))
    sources = [Path(__file__), Path(old.__file__), Path(old.common.__file__),
               Path(old.common.base.__file__), Path(old.common.base.prior.__file__),
               Path(panels.__file__), panels.OUT, *panels.panel.PATHS.values(),
               DATA.parent/'strait41_audit.py', DATA.parent/'strait41_alias_audit.py']
    locked = {str(p.resolve().relative_to(DATA.parents[1])): digest(p) for p in sources}
    students, starts, logs = read_streams(arms, SEEDS, deadline)
    totals = summarize(students, arms, SEEDS)
    for arm in arms:
        print(arm, totals[arm]['events'], totals[arm]['questions']['all'], flush=True)
    if args.model:
        ensure_signatures({**locked, **logs})
        return
    while not MAPS.with_suffix('.json').exists():
        if time.monotonic() >= deadline:
            raise FileNotFoundError(MAPS)
        time.sleep(3)
    for path in (MAPS, MAPS.with_suffix('.json')):
        locked[str(path.relative_to(DATA.parents[1]))] = digest(path)
    report = grade(students, starts, logs, totals)
    ensure_signatures({**locked, **logs})
    report['sources'] = locked
    old.common.save(OUT, report)
    print(report['first_question'])


if __name__ == '__main__':
    main()
