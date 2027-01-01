"""Independent, NumPy-only checks for the 126-parameter transfer experiment."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'analysis/results'
TRAIN = DATA/'strait46_shared_train.json'
EXAM = DATA/'strait46_shared.json'
OUT = DATA/'strait46_shared_audit.json'
SEEDS = range(46101, 46119)
MODES = ('plain', 'replay', 'preserve')
ARMS = tuple(f'{view}_{mode}' for view in ('id', 'public') for mode in MODES)
NAMES = ('青', '橙', '紫')
TICK = (16, 20, 24, 28, 32, 36, 40, 48)
LIMIT = 34560
L, R = np.array(list(combinations(range(16), 2))).T
SAMPLE = np.arange(0, 120, 10)


def check(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError(label)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def close(left, right, label: str, tolerance: float = 1.e-9) -> float:
    a, b = np.asarray(left), np.asarray(right)
    check(a.shape == b.shape, label+' shape')
    error = float(np.max(np.abs(a-b), initial=0.))
    check(error < tolerance, f'{label}: {error}')
    return error


def literal(path: Path, name: str):
    values = [ast.literal_eval(node.value) for node in ast.parse(path.read_text()).body
              if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == name]
    check(len(values) == 1, 'missing input literal')
    return values[0]


def schedule(seed: int) -> list:
    """Generate hidden requirements and public queries separately from saved scores."""
    words = literal(ROOT/'experiments/berth_text.py', 'SPACE')
    last = literal(ROOT/'experiments/strait46_words.py', 'PHRASES')
    scores = {}
    for filename in ('berth_text.json', 'strait46_words.json'):
        scores.update(json.loads((DATA/filename).read_bytes())['scores'])

    def gap(text):
        p = np.sort(scores[text])
        return p[2]-p[1]

    seen = [sorted(group, key=gap)[seed % 2] for group in words]
    names = random.Random(f'alias/{seed}').sample(NAMES, 3)
    rng = random.Random(f'pair37:{seed}')
    clock, zone = (rng.sample(range(3), 3) for _ in range(2))
    for _ in range(6):
        rng.sample(range(3), 3)
    base = [[(clock[j], zone[(j+offset) % 3]) for j in rng.sample(range(3), 3)]
            for offset in rng.sample(range(3), 3)]
    rng = random.Random(f'strait46/{seed}')
    shift = rng.choice((-1, 1))
    courses = []
    for stage, group in enumerate((0, 0, 1, 0, 1, 1, 0, 2, 2)):
        for t, s in rng.sample(base[group], 3):
            alias = (NAMES.index(names[t])+{3: shift, 5: -shift}.get(stage, 0)) % 3
            text = seen[s] if stage < 8 else last[(seed-46101) % 6][s]
            courses.append((alias, text, np.array(scores[text]), 3*t+s, rng.choice((-1, 1))))
    check(len({q[3] for q in courses[:21]}) == 6 and len({q[3] for q in courses[:24]}) == 9,
          'held-out combinations')
    return courses


def key(alias: int, region: int, identifier: int | None) -> np.ndarray:
    """[14] harmonic address. Public inputs deliberately discard the original string."""
    c = identifier if identifier is not None else 1+3*alias+region
    w = np.exp(2j*np.pi*c*np.arange(1, 5)/29)
    v = np.r_[np.eye(3)[alias], np.eye(3)[region], .5*w.real, .5*w.imag]
    return v/np.sqrt(3.)


def posterior(history: list, latest: np.ndarray | None, scores: np.ndarray,
              cards: list) -> tuple[np.ndarray, np.ndarray]:
    """Joint [3 sources,2 signs,3 times,3 regions] via log likelihood accumulation."""
    region = np.exp(scores-np.max(scores))
    region /= region.sum()
    if latest is not None:
        region = .95*latest+.05*region
    clocks = np.full((3, 3), 1./3)
    if history:
        clocks[0] = .95*history[-1]+.05/3
    if len(history) > 1:
        clocks[1] = .95*np.mean(history[:-1], axis=0)+.05/3
    ll = np.zeros((2, 3, 3))
    for z in cards:
        ll += np.log(.03+.94/(1.+np.exp(-12*np.stack((z, -z)).reshape(2, 3, 3))))
    mass = clocks[:, None, :, None]*region*np.exp(ll)*.5
    evidence = mass.sum((1, 2, 3))
    credit = np.array([.6, .25, .15])*evidence**2
    credit /= credit.sum()
    normalized = mass/evidence[:, None, None, None]
    return np.tensordot(credit, normalized, axes=1), credit


def action(value: float, tie: bool) -> int:
    return int(tie if abs(value) <= 1.e-12 else value > 0.)


def teaching(seed: int, raw: dict) -> tuple[list, dict]:
    """Replay all upstream actions, including skipped comparisons and read-only reviews."""
    tasks = schedule(seed)
    times, areas, samples, weights = defaultdict(list), {}, [], []
    counters = dict(actions=0, paid=0, review=0, skipped=0, calls=0)
    check(len(raw['games']) == 36 and len(raw['lessons']) == 27, 'game count')
    tours = iter(raw['games'])

    def visible(game: dict, i: int, review: bool):
        check(game['idx'] == i and game['review'] is review and len(game['events']) == 8 and
              game['history'][-2:] == [100, 100], 'game order or incomplete game')
        for depth, event in zip(TICK, game['events'], strict=True):
            a, b = event['ij']
            points = event['points']
            check(0 <= a < b < 16 and len(set(points)) == 16, 'menu')
            check(game['history'][depth] == points[(a, b)[event['act']]], 'uncommitted action')
            counters['actions'] += 1
            charge = int(event['buy'] or review)*(1+int(tasks[i][3] >= 3))
            check(event['calls'] == charge, 'wrong cost')
            counters['calls'] += charge
            yield event, np.subtract(event['x'][b], event['x'][a]), points[b] < points[a]

    for i, (alias, text, logits, query, sign) in enumerate(tasks):
        cards, lesson = [], []
        report = raw['lessons'][i]
        p, credit = posterior(times[alias], areas.get(text), logits, cards)
        close(p.ravel(), report['start'], 'upstream initial distribution')
        close(credit, report['routes'][0], 'upstream initial credit')
        for event, delta, tie in visible(next(tours), i, False):
            buy = (len(cards) < 2 or (len(cards) < 4 and round(float(p.max()), 12) < .8))
            check(event['buy'] is buy, 'upstream stopping')
            score = (p[0]-p[1]).ravel()
            check(action(delta@score, tie) == event['act'], 'upstream choice')
            if not buy:
                check(event['bit'] is None, 'unpaid answer')
                counters['skipped'] += 1
                continue
            y = event['bit']
            check(y in (0, 1), 'missing answer')
            counters['paid'] += 1
            cards.append(delta*(2*y-1))
            p, credit = posterior(times[alias], areas.get(text), logits, cards)
            close(credit, report['routes'][len(cards)], 'upstream route')
            lesson.append((delta, tie, y, (p[0]-p[1]).ravel()))
        check(report['paid'] == len(lesson) and 2 <= len(lesson) <= 4, 'lesson budget')
        close(p.ravel(), report['post'], 'upstream closing distribution')
        weights.append(lesson[-1][-1])
        close(weights[-1], report['weights'], 'upstream final map')
        times[alias].append(p.sum((0, 2)))
        areas[text] = p.sum((0, 1))
        samples.append((alias, int(np.argmax(logits)), lesson, query, sign))
        if i % 3 == 2:
            j = (0, 1, 2, 3, 6, 9, 12, 15, 18)[i//3]
            for event, delta, tie in visible(next(tours), j, True):
                check(not event['buy'] and event['bit'] in (0, 1), 'review update')
                check(action(delta@weights[j], tie) == event['act'], 'review action')
                counters['review'] += 1
    return samples, counters


def correction(keys: np.ndarray, normals: np.ndarray, gap: np.ndarray) -> tuple:
    """Small dual Hessian as a product of key and signed-direction Gram matrices."""
    gram = (keys@keys.T)*(normals@normals.T)
    diag = gram.diagonal()
    lam = np.zeros(len(gap))
    if np.all(gap >= 0.):
        return np.zeros((9, 14)), True, 0
    keep = np.where(diag >= 1.e-14)[0]
    if np.any((diag < 1.e-14) & (gap < -1.e-10)):
        return np.zeros((9, 14)), False, 0
    for count in range(1, 129):
        for j in keep:
            lam[j] = max(0., lam[j]-(gap[j]+gram[j]@lam)/diag[j])
        g = gram@lam+gap
        if np.all(np.where(lam > 0., abs(g), np.maximum(-g, 0.)) <= 1.e-10):
            return (normals.T*lam)@keys, True, count
    return (normals.T*lam)@keys, False, count


def calculate(mode: str, matrix: np.ndarray, x: np.ndarray, target: np.ndarray,
              archive: np.ndarray) -> tuple:
    """Independent [9,14] update. No learner, ring, Kronecker matrix or solver import."""
    residual = target-matrix@x
    radius = np.linalg.norm(residual)
    u = np.outer(residual, x)
    z = np.rint(archive*2.**43)/2.**43
    active = z[z[:, -1] > 0]
    keys, normals, margin = active[:, :14], active[:, 14:-1], active[:, -1]

    def values(w):
        return ((normals@w)*keys).sum(1)

    gap = values(matrix+u)-.75*margin
    fallback, rounds = 0, 0
    if mode == 'plain':
        d = u
    elif mode == 'replay':
        w = matrix+u
        for a, b, c in zip(keys, normals, margin, strict=True):
            w += (c-b@w@a)*np.outer(b, a)
        d = w-matrix
    elif mode == 'preserve':
        v, ok, rounds = correction(keys-np.outer(keys@x, x), normals, gap)
        if not ok:
            v, _, more = correction(keys, normals, gap)
            fallback, rounds = 1, rounds+more
        d = u+v
    else:
        raise ValueError(mode)
    if np.linalg.norm(d) > radius:
        d = d*(radius/np.linalg.norm(d))
    if mode == 'preserve':
        for attempt in range(33):
            if np.all(values(matrix+d) >= .75*margin-1.e-10):
                break
            d = d/2 if attempt < 32 else d*0.
    y = d@x
    if np.linalg.norm(y-residual) > radius and y@y > 0.:
        d *= np.clip(y@residual/(y@y), 0., 1.)
    if np.linalg.norm(d) <= 1.e-10:
        d[:] = 0.
    return matrix+d, fallback, rounds


def validate_path(arm: str, rows: list, values: dict, i: int) -> dict:
    access, mode = arm.split('_')
    theta = values['theta'][i].reshape(109, 9, 14)
    metrics = values['steps'][i]
    n = count = failed = fallback = 0
    largest, minimum, error = 0., 0., 0.
    check(not np.any(theta[0]), 'nonzero initialization')
    originals = []
    for j, (alias, region, samples, _, _) in enumerate(rows):
        x = key(alias, region, j+1 if access == 'id' else None)
        close(x, values['keys'][i, j], 'wrong key')
        check(values['paid'][i, j] == len(samples), 'training cost')
        old = np.array(originals).reshape(-1, 24)
        valid = old[old[:, -1] > 0.]
        for delta, tie, answer, target in samples:
            prev, now = theta[n:n+2]
            choice = action(delta@prev@x, tie)
            check(values['correct'][i, n] == (choice == answer), 'prequential mismatch')
            expected, backup, sweeps = calculate(mode, prev, x, target, old)
            error = max(error, close(now, expected, 'wrong theta '+arm+f' {i} {n}', 1.e-7))
            radius = np.linalg.norm(target-prev@x)
            size = np.linalg.norm(now-prev)
            fit = np.linalg.norm(target-now@x)
            check(fit <= radius+1.e-9 and size <= radius+1.e-9, 'unsafe fit')
            close(metrics[n, [0, 1, 4, 5, 6, 9]],
                  [size, radius, backup, sweeps, fit, len(valid)], 'misreported step')
            if len(valid):
                raw = ((valid[:, 14:-1]@now)*valid[:, :14]).sum(1)
                reduced = raw-.75*valid[:, -1]
                count += len(valid)
                failed += int(np.sum((reduced < -1.e-9) | (raw <= 0.)))
                minimum = min(minimum, float(reduced.min()))
                check(bool(metrics[n, 3]) == bool(np.any((reduced < -1.e-9) | (raw <= 0.))),
                      'wrong failed indicator')
                if mode == 'preserve':
                    check(failed == 0, 'unrounded old margin failure')
            n += 1
            fallback += backup
        supported = []
        w = theta[n]@x
        for d, _, y, _ in samples:
            if np.linalg.norm(d) > 1.e-10:
                a = (2*y-1)*d/np.linalg.norm(d)
                if a@w > 1.e-7:
                    supported.append(a)
        z = min(supported, key=lambda a: round(float(a@w), 10)) if supported else np.zeros(9)
        item = np.r_[x, z, z@w]
        largest = max(largest, close(values['anchors'][i, j], item, 'wrong unrounded anchor'))
        originals.append(item)
    check(not np.any(theta[n+1:]) and not np.any(metrics[n:]), 'nonempty tail')
    return dict(updates=n, comparisons=count, raw_violations=failed, min_slack=minimum,
                max_anchor_error=largest, max_step_error=error, fallback=fallback)


def panel() -> tuple:
    """Rebuild integer signed answers and real point utilities without importing the scorer."""
    meta = json.loads((DATA/'strait46_panel_score.json').read_bytes())
    path = DATA/'strait46_panel.json'
    archive = path.with_suffix('.npz')
    check(meta['sources'][path.name] == digest(path) and meta['arrays'] == digest(archive),
          'changed panel')
    records = json.loads(path.read_bytes())['panels']
    p = np.array([r['points'] for r in records])
    offsets = (((0, 0),), ((0, -1), (0, 1), (1, 0), (-1, 0)),
               ((1, 1), (1, -1), (-1, 1), (-1, -1)))
    norm = np.zeros((3, 100, 100), dtype=np.int64)
    for i in range(100):
        x, y = divmod(i, 10)
        for j, d in enumerate(offsets):
            selected = [10*(x+u)+y+v for u, v in d if 0 <= x+u < 10 and 0 <= y+v < 10]
            norm[j, i, selected] = 12//len(selected)

    def layers(maps: np.ndarray) -> np.ndarray:
        scores = np.stack([maps[:, 0], maps[:, 0]-maps[:, 1], maps[:, 0]-maps[:, 2]], 1)
        values = np.einsum('bti,hji->bthj', scores, norm).reshape(360, 9, 100)
        return np.take_along_axis(values, p[:, None, :], axis=2).transpose(1, 0, 2)

    raw = layers(np.array([r['ownership'] for r in records], dtype=np.int64))
    with np.load(archive, allow_pickle=False) as z:
        scores = layers(z['online_more_scores'])/12.
        close(scores, z['x'], 'panel utility', 1.e-12)
    delta = raw[:, :, R]-raw[:, :, L]
    check(np.all(delta != 0), 'panel tie assumption')
    return scores, p[:, R] < p[:, L], {1: delta > 0, -1: delta < 0}


def validate_scores(theta: np.ndarray, rows: list, keys: np.ndarray, paid: np.ndarray,
                    observed: np.ndarray, exam: tuple) -> int:
    """All 120 current openings and a systematic sample of 12 on every later snapshot."""
    scores, tie, answers = exam
    used = int(paid.sum())
    weights = theta[:used+1].reshape(-1, 9, 14)
    count = start = 0
    for i, (_, _, _, task, sign) in enumerate(rows):
        x = keys[i]
        end = start+paid[i]
        check(not np.any(observed[i, :start]) and not np.any(observed[i, used+1:]), 'padding')
        for indices, times in ((np.arange(120), slice(start, end+1)), (SAMPLE, slice(end+1, used+1))):
            coefs = weights[times]@x
            if len(coefs) == 0:
                continue
            b = (3*indices[:, None]+np.arange(3)).ravel()
            field = (coefs@scores[:, b].reshape(9, -1)).reshape(len(coefs), len(b), 16)
            gap = field[:, :, R]-field[:, :, L]
            predicted = (gap > 1.e-12) | ((np.abs(gap) <= 1.e-12) & tie[b])
            correct = predicted == answers[sign][task, b]
            hits = correct.reshape(len(coefs), len(indices), 360).sum(2)
            check(np.array_equal(hits, observed[i, times][:, indices]), 'incorrect exam counts')
            count += hits.size
        start = end
    return count


def deadlines(path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A missed final threshold costs 5, including courses that once passed."""
    passed = path >= LIMIT
    return ((~np.logical_or.accumulate(passed, axis=-1)).sum(-1),
            5-np.logical_and.accumulate(passed[..., ::-1], axis=-1).sum(-1))


def scalar(data: np.ndarray) -> list:
    return [float(data[0]), *np.percentile(data[1:], [2.5, 97.5]).tolist()]


def intervals(hits: np.ndarray, fees: np.ndarray) -> tuple:
    """Pool complete trajectories one person at a time, including the final old scores."""
    rng = np.random.default_rng(380013)

    def weights(n: int):
        return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1./n), 2500)])

    people, starts = weights(18), weights(120)
    total = defaultdict(lambda: np.zeros(len(people)))
    losses = []
    for i in range(18):
        user = np.zeros((len(people), 21))
        start = 0
        stop = int(fees[i].sum())
        # Exercise all post-closure times with identical opening weights for every arm.
        for j, n in enumerate(fees[i]):
            w = people[:, i]
            values = starts@hits[i, j, start:stop+1].astype(float).T
            if j < 21:
                old = values[:, n:]
                worst = old.min(1)
                user[:, j] = old[:, 0]-worst
                total['minimum'] += w*worst
                total['secure'] += w*(worst >= LIMIT)
                total['initial'] += w*old[:, 0]
                total['end_old'] += w*old[:, -1]
            else:
                group = 'novel' if j < 24 else 'wording'
                now = values[:, np.minimum(n, np.arange(5))]
                first, last = deadlines(now)
                total[group+'_time'] += w*last
                total[group+'_n80'] += w*first
                total[group+'_score'] += w*now[:, -1]
                total[group+'_pass'] += w*(now[:, -1] >= LIMIT)
            start += n
        losses.append(float(user[0].max()/43200))
        total['drop'] += people[:, i]*user.sum(1)
        total['max_loss'] += people[:, i]*user.max(1)
    denom = dict(drop=378*43200, minimum=378*43200, initial=378*43200, secure=378,
                 end_old=378*43200, max_loss=18*43200)
    return {k: v/denom.get(k, 54*43200 if k.endswith('_score') else 54)
            for k, v in total.items()}, losses


def check_ledger(expected: dict, fee: np.ndarray, raw: dict, mode: str, tasks: list) -> dict:
    mask = np.arange(108) < fee.sum(1)[:, None]
    stats = raw['steps'][mask]
    keys = raw['keys']
    collisions, matched = [], []
    for person, items in enumerate(tasks):
        pairs, busy = [], set()
        for j, course in enumerate(items):
            for k, earlier in enumerate(items[:j]):
                if (course[3] == earlier[3] and course[4] == -earlier[4] and
                        np.array_equal(keys[person, j], keys[person, k])):
                    pairs.append([k, j])
                    if k not in busy and j not in busy:
                        busy.update([j, k])
        matched.append(len(busy)//2)
        collisions.append(pairs)
    check(collisions == expected['collisions'], mode+' conflicts')
    check(mode.startswith('public') or sum(matched) == 0, 'ID alias')
    actual = dict(n=int(fee.sum()), nonzero=int((stats[:, 0] > 1.e-10).sum()),
                  conflicts=int(stats[:, 2].sum()), failures=int(stats[:, 3].sum()),
                  fallback=int(stats[:, 4].sum()), prequential=int(raw['correct'][mask].sum()),
                  anchors=int((raw['anchors'][:, :, -1] > 0.).sum()),
                  steps=float(stats[:, 0].sum()), ratio=float(stats[:, 0].sum()/stats[:, 1].sum()),
                  mean_error=float(stats[:, 6].mean()), floor=float(stats[:, 7].min()),
                  slack=float(stats[:, 8].min()))
    for k, value in actual.items():
        close(value, expected[k], 'ledger '+k)
    return dict(pairs=sum(map(len, collisions)), disjoint=sum(matched),
                people=int(np.count_nonzero(matched)), empty_anchors=486-actual['anchors'])


def read_when_ready(path: Path, deadline: float) -> dict:
    while True:
        try:
            return json.loads(path.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(2.)


def verify_sources(report: dict, path: Path) -> None:
    check(report['arrays'] == digest(path.with_suffix('.npz')), 'array integrity')
    for name, hash_value in report['sources'].items():
        if name in ('engine', 'weights'):
            continue
        file = (ROOT if '/' in name else DATA)/name
        check(hash_value == digest(file), 'changed '+name)


def verify_gates(diff: dict, account: dict) -> dict:
    return dict(forgetting=diff['drop'][2] < 0., minimum=diff['minimum'][1] > 0.,
                speed=diff['novel_time'][2] <= .25, score=diff['novel_score'][1] > -.01,
                passed=diff['novel_pass'][1] >= -.05, steps=account['nonzero'] >= .95*account['n'],
                length=account['ratio'] >= .75,
                verified=account['failures'] == 0 and account['slack'] >= -1.e-9)


def audit(wait: int) -> dict:
    deadline = time.monotonic()+wait
    files = [Path(__file__), ROOT/'experiments/strait46_words.py', ROOT/'experiments/berth_text.py',
             DATA/'berth_text.json', DATA/'strait46_words.json', DATA/'strait46_panel.npz',
             DATA/'strait46_panel_score.json', DATA/'strait46_panel.json']
    sources = {str(f.relative_to(ROOT)): digest(f) for f in files}
    traces, upstream = [], defaultdict(int)
    for seed in SEEDS:
        path = DATA/'strait46_games'/f'{seed}_switch.json'
        doc = read_when_ready(path, deadline)
        sources[str(path.relative_to(ROOT))] = digest(path)
        check(doc['seed'] == seed and doc['mode'] == 'switch', 'wrong seed')
        lessons, count = teaching(seed, doc['record'])
        traces.append(lessons)
        for k, n in count.items():
            upstream[k] += n
        print('receipt', seed, flush=True)
    train = read_when_ready(TRAIN, deadline)
    verify_sources(train, TRAIN)
    check(train['seeds'] == list(SEEDS), 'training students')
    for seed in SEEDS:
        f = DATA/'strait46_games'/f'{seed}_switch.json'
        check(train['sources'][str(f)] == sources[str(f.relative_to(ROOT))], 'receipt replaced')
    result = {}
    with np.load(TRAIN.with_suffix('.npz'), allow_pickle=False) as z:
        for name in ARMS:
            raw = {k: z[name+'_'+k] for k in ('theta', 'anchors', 'steps', 'paid', 'keys', 'correct')}
            items = [validate_path(name, data, raw, j) for j, data in enumerate(traces)]
            result[name] = {k: op(row[k] for row in items) for k, op in (
                ('updates', sum), ('comparisons', sum), ('raw_violations', sum), ('min_slack', min),
                ('max_anchor_error', max), ('max_step_error', max), ('fallback', sum))}
            print(name, result[name], flush=True)
    report = read_when_ready(EXAM, deadline)
    verify_sources(report, EXAM)
    check(report['seed'] == 380013 and report['draws'] == 2500, 'bootstrap parameters')
    draws, old = {}, {}
    exam = panel()
    with (np.load(TRAIN.with_suffix('.npz'), allow_pickle=False) as train_data,
          np.load(EXAM.with_suffix('.npz'), allow_pickle=False) as test_data):
        for name in ARMS:
            raw = {k: train_data[name+'_'+k] for k in ('steps', 'paid', 'keys', 'correct', 'anchors')}
            estimates = report['estimates'][name]
            ledger = report['ledger'][name]
            result[name].update(check_ledger(ledger, raw['paid'], raw, name, traces))
            weights = train_data[name+'_theta']
            observations = test_data[name+'_hits']
            result[name]['opening_counts'] = sum(
                validate_scores(weights[i], rows, raw['keys'][i], raw['paid'][i], observations[i], exam)
                for i, rows in enumerate(traces))
            draws[name], losses = intervals(observations, raw['paid'])
            close(losses, ledger['worst'], 'student extremes')
            for key_name, values in estimates.items():
                close(scalar(draws[name][key_name]), values, 'estimate '+key_name)
            for key_name, field, size in (('secure', 'secure', 378), ('initial', 'closed', 378),
                                          ('novel_pass', 'novel', 54), ('wording_pass', 'wording', 54)):
                value = draws[name][key_name][0]
                near = estimates.get(key_name, [value])[0]
                if key_name == 'initial':
                    ends = raw['paid'].cumsum(1)
                    n, j = np.indices(ends.shape)
                    value = (observations[n, j, ends][:, :21].sum(-1) >= LIMIT).mean()
                else:
                    close(value, near, key_name)
                check(int(round(value*size)) == ledger[field], 'ledger score '+field)
            result[name]['old_final'] = scalar(draws[name]['end_old'])
            print('exam', name, result[name]['opening_counts'], flush=True)
    for control in ('id_plain', 'id_replay', 'public_plain', 'public_replay'):
        primary = control.split('_')[0]+'_preserve'
        delta = {k: scalar(draws[primary][k]-draws[control][k]) for k in draws[primary]}
        for label, item in report['difference'][control].items():
            close(delta[label], item, 'paired '+label)
        check(verify_gates(delta, report['ledger'][primary]) == report['gates'][control], 'gates')
        old[control] = delta['end_old']
    for f in (TRAIN, TRAIN.with_suffix('.npz'), EXAM, EXAM.with_suffix('.npz')):
        sources[str(f.relative_to(ROOT))] = digest(f)
    check(all(digest(ROOT/f) == h for f, h in sources.items()), 'source changed during audit')
    return dict(sources=sources, upstream=dict(upstream), arms=result, old_final_delta=old)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument('--wait', type=int, default=0)
    result = audit(cli.parse_args().wait)
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'audit changed')
    else:
        with OUT.open('x') as out:
            json.dump(result, out, indent=1, allow_nan=False)
    print(result['old_final_delta'])


if __name__ == '__main__':
    main()
