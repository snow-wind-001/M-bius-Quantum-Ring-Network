"""E41D direct-table audit of spontaneous label changes and protected recall."""
from __future__ import annotations

from hashlib import sha256
import json
import random

import numpy as np

from analysis import strait41_alias_audit as previous
from analysis.strait41_alias_audit import UNIFORM, DATA, check, replay, isolation, SPLITS

EXAM = DATA/'strait41_return_exam.json'
GAMES = DATA/'strait41_return_games'
OUT = DATA/'strait41_return_audit.json'
SEEDS = tuple(range(41201, 41219))
MODES = ('bank', 'solo', 'hard', 'open', 'fade')


def splits() -> tuple:
    """Check all five independent datasets including D4-equivalent boards."""
    from experiments.strait41_data import load
    from experiments.strait41_panel import load as alias_panel
    from experiments.strait41_return_panel import load as return_panel

    partitions = {k: replay(load(k), indices)[:2] for k, indices in SPLITS.items()}
    partitions['alias'] = replay(alias_panel(), range(3840, 3960))[:2]
    rows = return_panel()
    starts, boards, maps = replay(rows, range(4080, 4200), prior=True)
    partitions['return'] = starts, boards
    return isolation(partitions), starts | boards, rows, maps


def tasks(seed: int) -> list:
    """Only the schedule generator reassigns the nickname, never the learner."""
    shift = random.Random(f'reassign/{seed}').choice([-1, 1])
    names = '青橙紫'
    items = previous.curriculum(seed)
    out = []
    for i, (q, key, axis, explicit) in enumerate(items):
        label = names[(names.index(key)+shift) % 3] if 3 <= i < 6 else key
        out.append((q, label, axis, explicit))
    return out


def blend(record: tuple, current: np.ndarray, mode: str) -> tuple:
    """Largest feasible coefficient for protected recall along the specified segment."""
    original, row, margin = record
    if mode == 'solo':
        return original, 0.
    share = .5
    if mode != 'hard' and margin > 0.:
        loss = margin - row @ current
        if .5*loss > .25*margin:
            share = (.25*margin)/loss
    v = (1.-share)*original + share*current
    check(0. <= share <= .5 and np.min(v) >= 0 and abs(v.sum()-1.) < 1.e-9, 'invalid recall')
    check(row@v >= .75*margin - 1.e-9, 'unsafe deployed margin')
    if share < .5 - 1.e-9:
        check(abs(row@v - .75*margin) <= 1.e-9, 'excessive clipping')
    return v, share


def ledger(seed: int, mode: str, log: dict, course: list, exam: set) -> tuple:
    """Rebuild probability updates, all historical checks and frozen/bare readouts."""
    rng = random.Random(f'return41/{seed}')
    check(len(log['games']) == 21 and len(log['lessons']) == 9, 'class length')
    shared, memory, paths, archive, half = {}, [], [], [], []
    counts = dict.fromkeys(('actions', 'games', 'teaching', 'teaching_calls', 'teaching_correct',
                            'review', 'review_calls', 'review_correct', 'projected',
                            'nonzero', 'anchor_checks', 'clips', 'checks', 'unsafe_half',
                            'wrong_half', 'anchors'), 0)
    ratio = 1.
    details = []

    def recall(j: int) -> tuple:
        return blend(memory[j], shared[course[j][1]], mode)

    def validate() -> None:
        nonlocal ratio
        for j, (_, row, margin) in enumerate(memory):
            if not margin:
                continue
            v, share = recall(j)
            response = float(row@v)/margin
            check(response >= .75-1.e-8, 'broken old response')
            ratio = min(ratio, response)
            counts['checks'] += 1
            counts['clips'] += int(mode not in ('hard', 'solo') and share < .5-1.e-9)
            raw = .5*(row @ shared[course[j][1]] + margin)
            counts['unsafe_half'] += int(raw < .75*margin-1.e-9)
            counts['wrong_half'] += int(raw < -1.e-9)

    for i, task in enumerate(course):
        key = task[1]
        before = counts.copy()
        prior = [old for j, old in enumerate(memory) if course[j][1] == key]
        start = UNIFORM
        if mode != 'solo' and prior:
            start = shared[key]
            if mode == 'bank':
                start = .55*start + .25*UNIFORM + .2*sum(a[0] for a in prior)/len(prior)
            if mode == 'fade':
                start = .55*start + .45*UNIFORM
        constraints = [(z, .5*m) for _, z, m in prior if m > 0.] if mode == 'hard' else []
        path, cards = [start], []
        for k, style in enumerate(rng.sample(range(3), 2)):
            n = counts['games']
            previous.play(seed, n, i, style, task, log['games'][n], mode, 8*k, path,
                          cards, constraints, exam, counts)
        for v in path:
            shared[key] = v
            validate()
        close = path[-1]
        entry = log['lessons'][i]
        check(len(cards) == entry['paid'] and 1 <= len(cards) <= 8, 'payments')
        np.testing.assert_allclose(entry['weights'], close, rtol=0., atol=1.e-9)
        valid = [d for d in cards if d@close > 2.e-9]
        row = min(valid, key=lambda d: round(float(d@close), 10), default=np.zeros(3))
        margin = float(row @ close)
        check(abs(entry['margin'] - margin/2) < 1.e-9, 'wrong stored margin')
        memory.append((close, row, margin))
        counts['anchors'] += int(margin > 0)
        validate()
        paths.append(path)
        archive.append([recall(j)[0] for j in range(i+1)])
        half.append([.5*(a+shared[course[j][1]]) for j, (a, _, _) in enumerate(memory)])
        if i % 3 == 2:
            n, j = counts['games'], i//3
            previous.play(seed, n, j, rng.randrange(3), course[j], log['games'][n], 'review', 0,
                          [recall(j)[0]], [], [], exam, counts)
        details.append({k:counts[k]-before[k] for k in counts})
    check(counts['clips'] == log['guard']['clips'] and counts['checks'] == log['guard']['checks']
          and abs(ratio-log['guard']['ratio']) < 1.e-7, 'guard count/ratio')
    return paths, archive, half, counts, ratio, details


def repeated(items: list) -> dict:
    """Count previous matches of alias and other axis, apart from phrasing."""
    out = {'target': [], 'predicted': []}
    actual, predicted = {}, {}
    for task, key, axis, explicit in items:
        other = task%3 if axis == 0 else task//3
        hidden = task//3 if axis == 0 else task%3
        out['target'].append(int((key, other) in actual))
        out['predicted'].append(int((key, explicit) in predicted))
        if (key, other) in actual:
            check(hidden != actual[key, other], 'duplicate task')
        actual[key, other] = hidden
        predicted[key, explicit] = hidden
    return out


def old_only(tasks_: list, archive: list, cases: tuple) -> list:
    """Evaluate old exams for a bare half mix without changing learning trajectories."""
    truth, tie, slopes = cases
    rows = []
    for i, (target, _, axis, explicit) in enumerate(tasks_):
        weights = np.stack([a[i] for a in archive[i:]])
        score = weights @ slopes[axis, explicit].T
        response = np.where(abs(score) <= 1.e-12, tie, score > 0)
        counts = (response == truth[target]).sum(-1)
        rows.append([int(v) for v in counts])
    return rows


def verify_initial(logs: dict) -> None:
    for mode in MODES[1:]:
        for a, b in zip(logs['bank']['games'][:6], logs[mode]['games'][:6], strict=True):
            check(a['history'] == b['history'], 'first encounters')
            for x, y in zip(a['events'], b['events'], strict=True):
                check(all(x[k] == y[k] for k in ('points', 'ij', 'act', 'buy', 'bit')),
                      'first actions unequal')


def read_log(seed: int) -> tuple:
    """Verify the input manifest and seed, without calling the judge."""
    blob = (GAMES/f'{seed}.json').read_bytes()
    record = json.loads(blob)
    check(seed == record['seed'] and set(record['arms']) == set(MODES), 'seed or arms')
    verify_initial(record['arms'])
    return record, sha256(blob).hexdigest()


def prepare_exam() -> tuple:
    """Read and independently grade classifier-free features for the 120 held-out openings."""
    from experiments.strait41_return_panel import load
    rows = load()
    starts, boards, maps = replay(rows, range(4080, 4200), prior=True)
    return starts | boards, previous.prepare(rows, maps)


def batch(seeds: list) -> list:
    """Validate one batch independently, recording all controls at the real payment times."""
    exam, cases = prepare_exam()
    out = []
    for seed in seeds:
        record, digest = read_log(seed)
        items = tasks(seed)
        results = {}
        for mode in MODES:
            paths, saved, half, summary, ratio, details = ledger(
                seed, mode, record['arms'][mode], items, exam)
            scored = previous.mark(items, paths, saved, cases)
            plain = old_only(items, half, cases)
            for j, row in enumerate(scored):
                check(plain[j][0] == row['correct'], 'different closure')
                row['half_drop'] = plain[j][0]-min(plain[j])
                row['half_last'] = plain[j][-1]
                row['last'] = row['old'][-1]
                row['length'] = float(np.linalg.norm(np.diff(paths[j], axis=0), axis=1).sum())
                row['zero_steps'] = row['paid'] - details[j]['nonzero']
                row['checks'] = details[j]['checks']
                row['clips'] = details[j]['clips']
                row['adjusted'] = details[j]['projected']
            results[mode] = dict(score=scored, events=summary, minimum=ratio)
        out.append(dict(seed=seed, digest=digest, arms=results, repeated=repeated(items)))
    return out


def stage(rows: list) -> dict:
    """All lessons in a phase, excluding lesson nine only from forgetting calculations."""
    n = len(rows)
    old = [r for r in rows if len(r['old']) > 1]
    paid = sum(a['paid'] for a in rows)
    return dict(n=n, paid=paid, passed=sum(a['passed'] for a in rows),
                learned=sum(a['new'] for a in rows), lost=sum(a['lost'] for a in rows),
                unique=sum(a['unique'] for a in rows), prior_only=sum(a['prior_only'] for a in rows),
                meaning=sum(a['meaning'] for a in rows),
                start=sum(a['start'] for a in rows)/(43200*n),
                end=sum(a['correct'] for a in rows)/(43200*n),
                stable=sum(a['stable'] for a in rows)/n, n80=sum(a['n80'] for a in rows)/n,
                step=sum(a['length'] for a in rows)/paid,
                zero_steps=sum(a['zero_steps'] for a in rows),
                projected=sum(a['adjusted'] for a in rows),
                worst=sum(a['drop'] for a in old)/(43200*len(old)),
                unprotected_half_worst=sum(a['half_drop'] for a in old)/(43200*len(old)))


def audit() -> dict:
    """Cross-check the five arms over complete trajectories and report exact point estimates."""
    from concurrent.futures import ProcessPoolExecutor

    check({p.stem for p in GAMES.glob('*.json')} == {str(s) for s in SEEDS}, 'missing records')
    reference = read_log(SEEDS[0])[0]['inputs']
    for name, digest in reference.items():
        if name in ('engine', 'weights'):
            check(json.loads(EXAM.read_bytes())['inputs'][name] == digest, 'engine')
        else:
            check(sha256((DATA.parent.parent/name).read_bytes()).hexdigest() == digest,
                  'different input: '+name)
    for seed in SEEDS:
        check(reference == read_log(seed)[0]['inputs'], 'manifest')
    with ProcessPoolExecutor(3) as pool:
        workers = [pool.submit(batch, list(SEEDS[i:i+6])) for i in (0, 6, 12)]
        counts = splits()[0]
        records = [row for block in workers for row in block.result()]
    check([row['seed'] for row in records] == list(SEEDS), 'seed alignment')
    arms = {}
    for mode in MODES:
        rows = [r['arms'][mode] for r in records]
        scores = [r['score'] for r in rows]
        result = previous.summarize([r['events'] for r in rows], scores)
        result['minimum'] = min(r['minimum'] for r in rows)
        result['stages'] = {name:stage([r for items in scores for r in items[i:i+3]])
                            for name, i in (('first', 0), ('changed', 3), ('returned', 6))}
        result['unprotected_half_worst'] = result['totals']['half_drop']/(144*43200)
        arms[mode] = result
    repeated_counts = {key:np.sum([r['repeated'][key] for r in records], axis=0).tolist()
                       for key in ('target', 'predicted')}
    return dict(splits=counts, exam=sha256(EXAM.read_bytes()).hexdigest(), arms=arms,
                cases={str(r['seed']):r['digest'] for r in records}, repeated=repeated_counts)


if __name__ == '__main__':
    result = audit()
    if OUT.exists():
        check(json.loads(OUT.read_bytes()) == result, 'audit differs')
    else:
        with OUT.open('x') as out:
            json.dump(result, out, indent=1, allow_nan=False)
    print(result['repeated'])
    for name, arm in result['arms'].items():
        print(name, arm['events'], arm['totals']['passed'], arm['accuracy'], arm['worst'],
              arm['unprotected_half_worst'], arm['minimum'])
        print(arm['stages'])
