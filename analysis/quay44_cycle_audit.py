"""E44B. Independent CPU replay using a three-index table and forward filtering."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np

from analysis import quay44_audit as common
from analysis.strait41_audit import check
from analysis.strait41_alias_audit import curriculum


DATA = Path(__file__).resolve().parent/'results'
DIR = DATA/'quay44_cycle_games'
OUT = DATA/'quay44_cycle_audit.json'
SEEDS = tuple(range(44201, 44219))
POLICIES = ('linked', 'free', 'target', 'solo')
REVIEW = (0, 1, 2, 3, 6, 9)
LIMIT = 34560
LEVELS = np.indices((3, 3, 3))
BIJECTIVE = (LEVELS[0] != LEVELS[1]) & (LEVELS[1] != LEVELS[2]) & (LEVELS[0] != LEVELS[2])
TRANSITION = .997*np.eye(6) + .0005


def tasks(seed: int) -> tuple:
    """Rebuild the hidden 18-lesson script from two language curricula, for scoring only."""
    labels = random.Random(f'alias/{seed}').sample(('青', '橙', '紫'), 3)
    rng = random.Random(f'quay44/cycle/{seed}')
    schedule = ['change', 'base', 'conflict']
    schedule.insert(rng.randrange(4), 'base')
    schedule = ['base', *schedule, 'base']
    shift = rng.choice((-1, 1))
    patterns = LEVELS[:, ~BIJECTIVE].T
    conflict = rng.choice(patterns.tolist())
    stream = []
    for key in (seed, seed+1000):
        sides = random.Random(f'side42/{key}')
        for target, _, axis, explicit in curriculum(key):
            which = divmod(target, 3)[axis]
            role = schedule[len(stream)//3]
            if role == 'change':
                which = (which+shift) % 3
            elif role == 'conflict':
                which = conflict[which]
            stream.append((target, labels[which], axis, explicit, sides.choice((1, -1))))
    check(sum(x != y for x, y in zip(schedule, schedule[1:])) == 4, 'switches')
    for start in (0, 9):
        check(sorted(q[0] for q in stream[start:start+9]) == list(range(9)), 'coverage')
    for j, role in enumerate(schedule):
        lesson = stream[3*j:3*j+3]
        check(len(set(divmod(q[0], 3)[q[2]] for q in lesson)) == 3, 'missing meaning')
        check((len(set(q[1] for q in lesson)) < 3) == (role == 'conflict'), 'conflict')
    return stream, schedule, conflict


def winner(p: np.ndarray) -> int:
    """Return the unique largest coordinate, or −1 within the tie window."""
    return int(p.argmax()) if (p.max()-p <= 1.e-10).sum() == 1 else -1


def propagate(kernel: np.ndarray, signed: np.ndarray) -> np.ndarray:
    """Forward [6,6] masses indexed by initial and current signs and meanings."""
    likelihood = .03+.94/(1.+np.exp(-12*np.concatenate((signed, -signed))))
    return (kernel*likelihood) @ TRANSITION


class Table:
    """Reconstruct decisions without consulting the learner, reverse adjoint or ring state."""

    mode = 'target'  # The four variants share the same E44A question rule.

    def __init__(self, policy: str, stream: list):
        self.policy = policy
        self.tasks = stream
        self.names = []
        self.posterior = None
        self.mean = np.zeros((3, 3, 3))
        self.anchor = []
        self.posts = []
        self.evidence = []
        self.readouts = []
        self.last = {}
        self.credit = np.full(3, 1/3.)
        self.counts = Counter()
        self.errors = {}
        self.base = np.full((3, 3, 3), 1/27.)
        if policy == 'linked':
            self.base = (self.base + BIJECTIVE/6.)/2

    def match(self, key: str, x, y) -> None:
        gap = float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
        check(gap < 1.e-9, f'{key} mismatch {gap}')
        self.errors[key] = max(self.errors.get(key, 0.), gap)

    def begin(self, name: str) -> None:
        self.active = name
        self.cards = []
        self.kernel = np.eye(6)
        start = np.full(3, 1/3.)
        if self.policy in ('linked', 'free'):
            if name not in self.names:
                self.names.append(name)
            self.axis = self.names.index(name)
            self.prior = self.base
            if self.posterior is not None:
                self.prior = .15*self.base + .05*self.mean + .80*self.posterior
            start = self.prior.sum(axis=tuple(j for j in range(3) if j != self.axis))
            if len(self.posts) == 1:
                check(len(self.names) == 2, 'expected a distinct second name')
                coefficient = .85/4 if self.policy == 'linked' else 0.
                self.match('second_name', start, 1/3.-coefficient*(self.evidence[0]-1/3.))
        elif self.policy == 'target':
            histories = [p[-1].sum(0) for k, p in enumerate(self.posts) if self.tasks[k][1] == name]
            recent = histories[-1] if histories else start
            early = np.mean(histories[:-1], axis=0) if len(histories) >= 2 else start
            self.credit = .85*self.credit+.05
            self.options = np.stack((recent, early, start))
            start = self.credit @ self.options
        else:
            check(self.policy == 'solo', 'unknown policy')
        self.initial = np.stack((start, start))*.5
        self.trace = [self.initial]
        self.last[name] = start
        self.guard()

    def recall(self, index: int) -> tuple:
        post = self.posts[index][-1]
        return (post[0]-post[1],)

    def guard(self) -> None:
        for i, (normal, margin) in enumerate(self.anchor):
            if margin <= 1.e-9:
                continue
            q = self.last[self.tasks[i][1]]
            weight = self.recall(i)[0]
            self.match('margin_ratio', weight@normal/margin, 1.)
            marginal = self.posts[i][-1].sum(0)
            half = .5*weight*(1.+q/marginal)
            self.counts['checks'] += 1
            self.counts['reversed'] += int(half@normal < -1.e-10)
            self.counts['below_75'] += int(half@normal < .75*margin-1.e-10)

    def update(self, signed: np.ndarray, change: list | None) -> None:
        """Consume a signed receipt only after all protected choices have matched."""
        self.kernel = propagate(self.kernel, signed)
        raw = (self.initial.ravel() @ self.kernel).reshape(2, 3)
        p = raw/raw.sum()
        if not self.cards:
            self.match('first_meaning', p.sum(0), .997*self.initial.sum(0)+.001)
        step = float(np.linalg.norm(p-self.trace[-1]))
        if change is not None:
            self.match('step', change, [step, 1., 0.])
        self.counts['nonzero'] += int(step > 1.e-12)
        self.cards.append(signed)
        self.trace.append(p)
        self.last[self.active] = p.sum(0)
        self.guard()

    def seal(self, row: dict | None) -> None:
        """Update a three-index probability table from the forward kernel row sums."""
        evidence = self.kernel.sum(1).reshape(2, 3).sum(0)
        likelihood = evidence/evidence.sum()
        self.evidence.append(likelihood)
        if self.policy in ('linked', 'free'):
            shape = [1, 1, 1]
            shape[self.axis] = 3
            updated = self.prior*likelihood.reshape(shape)
            self.posterior = updated/updated.sum()
            self.mean += (self.posterior-self.mean)/(1+len(self.posts))
        elif self.policy == 'target':
            mass = self.credit*(self.options @ likelihood)
            self.credit = mass/mass.sum()
        self.posts.append(np.stack(self.trace))
        self.readouts.append(np.stack([self.recall(i)[0] for i in range(len(self.posts))]))
        signed = self.readouts[-1][-1]
        candidates = [z for z in self.cards if z@signed > 2.e-9]
        normal = min(candidates, key=lambda z: round(float(z@signed), 10), default=np.zeros(3))
        margin = float(normal@signed)
        self.anchor.append((normal, margin))
        self.counts['anchors'] += int(margin > 1.e-9)
        self.guard()
        if row is not None:
            check(2 <= len(self.cards) == row['paid'] <= 4, 'paid labels')
            self.match('prior', self.initial.ravel(), row['start'])
            self.match('posterior', self.trace[-1].ravel(), row['post'])
            self.match('signed', signed, row['weights'])
            self.match('margin', margin, row['margin'])

    def storage(self, direct: bool) -> dict:
        """Peak retained arrays during closure and after 18 lessons. Exclude temporaries."""
        def amount(n, active):
            blocks = (n+5)//6
            retained = 384*blocks
            if self.policy in ('linked', 'free'):
                retained += 432 if direct else 96*blocks
            elif self.policy == 'target':
                retained += (48 + 144*active) if direct else 24
            if active:
                retained += 48 + 24*(len(self.posts[n-1])-1)
            return retained
        return dict(peak=max(amount(n, True) for n in range(1, 19)), end=amount(18, False))

    def inspect(self, obj: dict) -> None:
        record = obj['record']
        check(record['guard']['clips'] == 0 and abs(record['guard']['ratio']-1.) < 1.e-8, 'guard')
        for k in ('checks', 'reversed'):
            check(record['guard'][k] == self.counts[k], 'guard '+k)
        check(obj['control'] == self.storage(True), 'ordinary table storage')
        check(self.storage(False) == {k: record[k] for k in ('peak', 'end')}, 'ring storage')
        check(self.counts['games'] == 24 and self.counts['actions'] == 192
              and self.counts['review'] == 48 and self.counts['first_paid'] == 18
              and self.counts['teaching'] == sum(len(p)-1 for p in self.posts), 'trajectory')


def replay(seed: int, obj: dict, stream: list, exams: set, checked: set) -> tuple:
    """Recompute the choices before reading receipts. Shadows see only those exact receipts."""
    policy = obj['mode']
    actual = Table(policy, stream)
    same = None
    if policy in ('linked', 'free'):
        same = Table('free' if policy == 'linked' else 'linked', stream)
    draws = random.Random(f'quay44/style/{seed}')
    record = obj['record']
    check(len(record['games']) == 24 and len(record['lessons']) == 18, 'wrong record length')

    def game(idx, review):
        raw = record['games'][actual.counts['games']]
        common.game(seed, actual, raw, idx, draws.randrange(3), review, 0, exams, checked)

    for j, (_, name, _, _, _) in enumerate(stream):
        actual.begin(name)
        game(j, False)
        actual.seal(record['lessons'][j])
        if same is not None:
            same.begin(name)
            for row in actual.cards:
                same.update(row, None)
            same.seal(None)
            actual.match('same_likelihood', actual.evidence[-1], same.evidence[-1])
        if j % 3 == 2:
            game(REVIEW[j//3], True)
    actual.inspect(obj)
    return actual, same


def grade(student: Table, cases: tuple) -> tuple:
    """Evaluate all paid prefixes and reconstruct each subsequent sealed readout."""
    truth, low_index, slope = cases
    hits = np.zeros((18, 5, 120), np.uint16)
    old = np.zeros((18, 18, 120), np.uint16)
    details = []
    for i, (target, name, axis, cue, sign) in enumerate(student.tasks):
        p = student.posts[i]
        n = len(p)
        weight = p[:, 0]-p[:, 1]
        current = np.stack([stored[i] for stored in student.readouts[i:]])
        check(np.all(current == weight[-1]), 'changed old weights')
        score = np.vstack((weight, current)) @ slope[axis, cue].T
        guess = np.where(np.abs(score) <= 1.e-12, low_index, score > 0.)
        count = (guess == truth[sign][target]).reshape(len(score), 120, 360).sum(-1)
        hits[i, :n] = count[:n]
        hits[i, n:] = count[n-1]
        old[i:, i] = count[n:]
        check(np.all(old[i:, i] == hits[i, -1]), 'changed independent old performance')
        hidden = divmod(target, 3)[axis]
        marginal = p.sum(axis=1)
        second = winner(marginal[2])
        checks = [[winner(now.sum(0)), winner(now), hidden, hidden+3*int(sign < 0)]
                  for now in (p[1], p[2], p[-1])]
        details.append(dict(task=int(target), alias=name, cue=int(cue), sign=sign, truth=hidden,
                            checks=checks,
                            paid=n-1, opening_prior=marginal[0].tolist(),
                            likelihood=student.evidence[i].tolist(), second=second,
                            final=winner(marginal[-1]), correct=count[:n].sum(1).tolist()))
    arrays = dict(hits=hits, old=old, paid=np.array([s['paid'] for s in details]))
    return details, arrays


def role_masks(members: list) -> dict:
    """Mark disjoint schedule roles, period number and repeated curricula."""
    labels = []
    for row in members:
        seq = row['schedule']
        labels.append(['return' if value == 'base' and j and seq[j-1] != 'base' else value
                       for j, value in enumerate(seq)])
    roles = np.repeat(np.asarray(labels), 3, axis=1)
    positions = np.broadcast_to(np.arange(18), roles.shape)
    masks = dict(all=positions >= 0, first_nine=positions < 9, last_nine=positions >= 9,
                 initial=positions < 3, stable=(roles == 'base') & (positions >= 3),
                 recovery=roles == 'return', change=roles == 'change', conflict=roles == 'conflict')
    masks.update({f'period{j+1}': positions//3 == j for j in range(6)})
    masks['second_name'] = positions == 1
    check(all(len(set(mask.sum(1))) == 1 and mask.any() for mask in masks.values()), 'phase counts')
    return masks


def metric(scores: np.ndarray) -> dict:
    """Integer correct counts [..., checks] to full outcomes including all failures."""
    over = scores >= LIMIT
    passed = over[..., -1]
    first = np.where(over, np.arange(5), 5).min(-1)
    lasting = np.where(over, 0, np.arange(1, 6)).max(-1)
    return dict(first=scores[..., 1], second=scores[..., 2], end=scores[..., -1],
                n80=first, stable=lasting, passed=passed.astype(np.int64))


def point_summary(data: dict, members: list, masks: dict) -> dict:
    """Include mean time, feedback, accuracy and hidden-meaning accuracy by schedule."""
    out = {}
    for k, row in data.items():
        values = metric(row['hits'].sum(-1))
        values['paid'] = row['paid']
        tracks = [m['arms'][k]['courses'] for m in members]
        for which in ('second', 'final'):
            values['meaning_'+which] = np.array([[s[which] == s['truth'] for s in x] for x in tracks])
        out[k] = {}
        for stage, mask in masks.items():
            cell = {'n': int(mask.sum())}
            for label, counts in values.items():
                cell[label] = int(counts[mask].sum())
            out[k][stage] = cell
    return out


def interval(x: np.ndarray, n: int) -> list:
    """Point and ordinary linear percentiles, retaining all paired clusters."""
    check(x.shape == (2501,), 'draw count')
    return [float(x[0])/n, *np.percentile(x[1:]/n, (2.5, 97.5)).tolist()]


def crossed(arrays: dict, masks: dict) -> dict:
    """Pool integer scores by opening before recomputing the crossing for each draw."""
    rng = np.random.default_rng(380013)
    def weights(n):
        return np.vstack([np.ones(n, int), rng.multinomial(n, np.full(n, 1./n), 2500)])
    people = weights(18)
    boards = weights(120).astype(float)
    formed = {}
    for method, row in arrays.items():
        paid = row['paid']
        hits = row['hits'].reshape(-1, 120).astype(float)
        columns = ['first', 'second', 'end', 'n80', 'stable', 'passed', 'paid']
        store = {k: np.empty((2501, len(columns)), np.int64) for k in masks}
        for i in range(0, 2501, 64):
            index = slice(i, i+64)
            w = people[index]
            z = boards[index] @ hits.T
            check(np.array_equal(z, np.rint(z)), 'noninteger pooled successes')
            counts = z.astype(np.int64).reshape(len(w), 18, 18, 5)
            values = metric(counts)
            values['paid'] = np.broadcast_to(paid, counts.shape[:-1])
            # Sum per learner before taking the outer product with student weights.
            by_learner = np.stack([values[k] for k in columns], axis=-1)
            for stage, mask in masks.items():
                subtotal = (by_learner*mask[None, :, :, None]).sum(2)
                store[stage][index] = (subtotal*w[..., None]).sum(1)
        formed[method] = store
    scales = {k: 43200 if k in ('first', 'second', 'end') else 1 for k in columns}
    def report(x, stage, factor=1):
        n = int(masks[stage].sum())*factor
        return {k: interval(x[:, j], scales[k]*n) for j, k in enumerate(columns)}
    estimates, gaps, effects = {}, {}, {}
    for k in POLICIES:
        estimates[k] = {s: report(x, s) for s, x in formed[k].items()}
        gaps[k] = {s: report(formed['linked'][s]-x, s) for s, x in formed[k].items()}
    for s in masks:
        a = formed['linked'][s]
        c = formed['free_on_linked'][s]
        b = formed['linked_on_free'][s]
        d = formed['free'][s]
        check(np.array_equal(a[:, -1], c[:, -1]) and np.array_equal(b[:, -1], d[:, -1]),
              'same receipts not preserved')
        same = a-c+b-d
        path = a-b+c-d
        check(np.array_equal(same+path, 2*(a-d)), 'decomposition failed')
        effects[s] = dict(use=report(same, s, 2), path=report(path, s, 2),
                          on_linked=report(a-c, s), on_free=report(b-d, s))
    return dict(estimate=estimates, difference=gaps, effects=effects)


def fingerprint(array: np.ndarray) -> dict:
    values = np.ascontiguousarray(array, dtype='<i8')
    check(np.array_equal(array, values), 'noninteger result')
    return dict(shape=list(values.shape), sha256=sha256(values.tobytes()).hexdigest())


def audit(wait: int) -> dict:
    """Use the registered boards, predictions and source logs. Never import a study learner."""
    deadline = time.monotonic()+wait
    cases, exams, panel, _ = common.prepare()
    files = [Path(__file__), Path(common.__file__), Path(common.base.__file__),
             Path(common.base.prior.__file__), Path('analysis/strait41_audit.py'),
             Path('analysis/strait41_alias_audit.py'), common.PANEL, common.SPACE, common.MAPS,
             common.MAPS.with_suffix('.json')]
    source = {str(p.resolve().relative_to(DATA.parents[1])): common.base.digest(p) for p in files}
    manifests = {}
    keys = None
    members = []
    array_bank = {}
    for seed in SEEDS:
        stream, schedule, conflict = tasks(seed)
        member = dict(seed=seed, schedule=schedule, conflict=conflict, arms={})
        checked = set()
        first = None
        for policy in POLICIES:
            path = DIR/f'{seed}_{policy}.json'
            while not path.is_file():
                if time.monotonic() >= deadline:
                    raise FileNotFoundError(path)
                time.sleep(3)
            raw = path.read_bytes()
            manifests[str(path.relative_to(DATA.parents[1]))] = sha256(raw).hexdigest()
            obj = json.loads(raw)
            if keys is None:
                keys = obj['inputs']
                check({'analysis/quay44_cycle_plan.md', 'mqr/studies/quay44_memory.py',
                       'experiments/quay44_cycle.py'}.issubset(keys), 'missing cycle source')
                common.inputs(keys, panel)
            check(obj['seed'] == seed and obj['mode'] == policy and obj['inputs'] == keys, 'identity')
            actual, same = replay(seed, obj, stream, exams, checked)
            opening = obj['record']['games'][0]['history']
            if first is None:
                first = opening
            check(first == opening, 'different first game')
            entries = [(policy, actual)]
            if same is not None:
                entries.append((same.policy+'_on_'+policy, same))
            for key, student in entries:
                summary, values = grade(student, cases)
                array_bank.setdefault(key, []).append(values)
                item = dict(courses=summary, errors=student.errors)
                if key == policy:
                    item.update(events=dict(actual.counts), retained=actual.storage(False),
                                control=actual.storage(True))
                member['arms'][key] = item
        members.append(member)
        print(seed, flush=True)
    common.inputs(keys, panel)
    arrays = {key: {field: np.stack([r[field] for r in rows]) for field in ('paid', 'hits', 'old')}
              for key, rows in array_bank.items()}
    masks = role_masks(members)
    stats = crossed(arrays, masks)
    fingerprints = {}
    totals = {}
    for policy in POLICIES:
        for name, array in arrays[policy].items():
            fingerprints[policy+'_'+name] = fingerprint(array)
        seq = [r['arms'][policy] for r in members]
        trace = np.array([[x['checks'] for x in r['courses']] for r in seq])
        fingerprints['trace_'+policy] = fingerprint(trace)
        ledger = Counter()
        for entry in seq:
            ledger.update(entry['events'])
        totals[policy] = dict(events=dict(ledger), errors={k: max(s['errors'][k] for s in seq)
                              for k in seq[0]['errors']})
        for label in ('retained', 'control'):
            totals[policy][label] = {k: max(s[label][k] for s in seq) for k in ('peak', 'end')}
    for f, digest in {**manifests, **source}.items():
        check(common.base.digest(Path(f)) == digest, 'changed during replay '+f)
    return dict(sources=source, logs=manifests, arrays=fingerprints, members=members, totals=totals,
                counts=point_summary(arrays, members, masks), **stats)


def compare(path: Path) -> None:
    """Verify primary tables, all paired intervals, ledger entries and course signatures."""
    result = json.loads(OUT.read_bytes())
    formal = json.loads(path.with_suffix('.json').read_bytes())
    check(formal['arrays'] == common.base.digest(path), 'unverified primary scores')
    check(formal['schedules'] == [r['schedule'] for r in result['members']], 'course roles')
    for name, value in result['logs'].items():
        registered = formal['sources']
        key = name if name in registered else str(Path(name).resolve())
        check(registered[key] == value == common.base.digest(Path(name)), 'different record')
    for name, value in result['sources'].items():
        check(value == common.base.digest(Path(name)), 'different audit dependency')
    n = 0
    with np.load(path, allow_pickle=False) as archive:
        check(set(archive.files) == set(result['arrays']), 'different primary arrays')
        for key, expected in result['arrays'].items():
            x = archive[key]
            check(fingerprint(x) == expected, 'changed numerical array '+key)
            n += x.size
    print('matched integer entries', n)
    aliases = {'paid': 'cost', 'passed': 'held'}
    count = 0
    for method in POLICIES:
        actual = result['totals'][method]
        events = Counter(actual['events'])
        ledger = formal['ledger'][method]
        check(ledger['review'] == [events['review_correct'], events['review']]
              and ledger['paid'] == [events['teaching_correct'], events['teaching']]
              and ledger['calls'] == events['teaching_calls']+events['review_calls']
              and ledger['guard'] == dict(checks=events['checks'], clips=0, reversed=events['reversed'])
              and ledger['adjusted'] == ledger['rejected'] == 0 and abs(ledger['min_ratio']-1.) < 1.e-8,
              'incorrect costs or checks')
        for k in ('actions', 'games', 'nonzero', 'anchors'):
            check(ledger[k] == events[k], 'incorrect '+k)
        for k, column in (('retained', ('peak', 'last')), ('control', ('control_peak', 'control_end'))):
            check(actual[k] == dict(peak=ledger[column[0]], end=ledger[column[1]]), 'array use')
        for key in ('estimate', 'difference'):
            for stage, metrics in formal[key][method].items():
                values = result[key][method][stage]
                for k, data in values.items():
                    np.testing.assert_allclose(data, metrics[aliases.get(k, k)], atol=1.e-12, rtol=0.)
                    count += 1
                nobs = result['counts'][method][stage]['n']
                np.testing.assert_allclose(np.asarray(values['paid'])*(nobs/18),
                                           metrics['per_user'], atol=1.e-12, rtol=0.)
                check(round(values['passed'][0]*nobs) == metrics['passed']
                      and round(values['paid'][0]*nobs) == metrics['tuition'], 'point totals')
                if key == 'estimate':
                    row = result['counts'][method][stage]
                    check(row['n'] == metrics['count'] and
                          metrics['meaning'][1:] == [row['meaning_second'], row['meaning_final']],
                          'incorrect meaning decisions')
        if method != 'linked':
            gap = result['difference'][method]['all']
            check(formal['benefit'][method] ==
                  dict(bill=gap['paid'][2] < 0., speed=gap['stable'][2] < 0.,
                       score=gap['end'][1] > -.01, held=gap['passed'][1] >= -.05, invariant=True),
                  'benefit decision')
    print('matched intervals', count, 'including all disjoint and repeated periods')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', type=int, default=0, help='seconds for arriving complete records')
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        result = audit(args.wait)
        common.save(OUT, result)
        print(result['totals'])
