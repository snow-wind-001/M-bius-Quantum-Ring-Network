"""Independent E41B audit of paid interactions, final exams and retained behaviors."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from analysis.strait41_audit import (
    L, R, OPS, SPLITS, TIMES, canonical, check, decisions, features, isolation, menu, replay,
)
from mqr.go import GoBoard

DATA = Path(__file__).resolve().parent / 'results'
EXAM = DATA / 'strait41_alias_exam.json'
GAMES = DATA / 'strait41_alias_games'
OUT = DATA / 'strait41_alias_audit.json'
MODES = ('bank', 'solo', 'five')
SEEDS = tuple(range(41101, 41119))
UNIFORM = np.full(3, 1./3)


def splits() -> tuple:
    """Replay E41A's train/dev/exam and E41B's new exam, excluding symmetry overlaps."""
    from experiments.strait41_data import load
    from experiments.strait41_panel import load as panel

    partitions = {key: replay(load(key), indices)[:2] for key, indices in SPLITS.items()}
    rows = panel()
    starts, positions, prior = replay(rows, range(3840, 3960), prior=True)
    partitions['alias'] = starts, positions
    return isolation(partitions), starts | positions, rows, prior


def curriculum(seed: int) -> list:
    """Resolve the nine tasks and Qwen predictions from the seed and frozen cue scores."""
    from experiments.berth_text import CUES

    cache = json.loads((DATA / 'berth_text.json').read_bytes())['scores']
    j = seed % 2
    labels = random.Random(f'alias/{seed}').sample(('青', '橙', '紫'), 3)
    r = random.Random(f'pair37:{seed}')
    perm = [r.sample(range(3), 3) for _ in range(2)]
    words = [[r.sample(group[:3], 3) for group in axis] for axis in CUES]
    rows = []
    for shift in r.sample(range(3), 3):
        for i in r.sample(range(3), 3):
            t, s = perm[0][i], perm[1][(i+shift) % 3]
            target = (t, s)
            phrase = words[1-j][target[1-j]].pop()
            explicit = int(np.argmax(cache[phrase]))
            rows.append((3*t+s, labels[target[j]], j, explicit))
    return rows


def estimates(fields: np.ndarray, points: list, axis: int, explicit: int) -> np.ndarray:
    """Return [menus,16,3] predicted scores of all candidate nickname meanings."""
    values = fields.copy()
    values[:, 1:] = fields[:, :1] - fields[:, 1:]
    measured = np.einsum('btp,sqp->btsq', values, OPS) / 12.
    allowed = measured[:, :, explicit] if axis == 0 else measured[:, explicit]
    return allowed.transpose(0, 2, 1)[np.arange(len(values))[:, None], points]


def choose(x: np.ndarray, p: np.ndarray, policy: str, k: int, paid: int) -> tuple:
    """Evaluate information by expected posterior KL, without reading any answers."""
    if policy == 'review':
        return 0, False, 0.
    q = .5 + .46*np.tanh(3*(x[R]-x[L]))
    prob = q @ p
    kl = q*np.log(q/prob[:, None]) + (1-q)*np.log((1-q)/(1-prob[:, None]))
    utility = np.maximum(0., kl @ p)
    pick = int(np.argmax(utility.round(10)))
    gain = float(utility[pick])
    buy = k < 5 if policy == 'five' else (k == 0 or (gain >= .035 and paid < 8))
    return pick if buy else 0, buy, gain


def revise(p: np.ndarray, signed: np.ndarray, rows: list) -> tuple:
    """Reconstruct an admissible step from old signed half-margins on the unit simplex."""
    post = p*(.5+.46*np.tanh(3*signed))
    target = .997*post/post.sum()+.001
    alpha = 1.
    for z, floor in rows:
        current = z@p
        check(current >= floor-1.e-9, 'infeasible before step')
        if z@target < floor-1.e-12 and z@target < current:
            alpha = min(alpha, max(0., current-floor)/(current-z@target))
    new = (1.-alpha)*p + alpha*target
    check(new.min() >= 0 and abs(new.sum()-1.) < 1.e-10, 'posterior')
    check(all(z@new >= floor-1.e-9 for z, floor in rows), 'old margin')
    return new, [float(np.linalg.norm(new-p)), float(alpha), int(alpha < 1.)]


def play(seed: int, n: int, index: int, style: int, task: tuple, game: dict, mode: str,
         k: int, path: list, cards: list, constraints: list, exam: set, counts: dict) -> None:
    """Replay all legal moves and check each prequential choice against the signed records."""
    target, _, axis, explicit = task
    review = mode == 'review'
    check(game['idx'] == index and game['style'] == style and game['review'] is review,
          'incorrect schedule')
    history = game['history']
    check(len(game['events']) == 8 and 48 < len(history) < 425 and history[-2:] == [100,100],
          'expected full game')
    b, states = GoBoard(10), []
    opening = random.Random(330000000 + 100*(19000000+seed) + n)
    for depth, move in enumerate(history):
        if depth < 8:
            check(move == menu(b, opening, 1)[0], 'opening')
        if 8 <= depth <= 48 and not depth % 4:
            check(canonical(b) not in exam, 'exam position used in classroom')
            states.append(features(b, list(range(100)), 0)[:, 2:].mean(1)/.9)
        if depth not in TIMES:
            b.play(move)
            continue
        t = TIMES.index(depth)
        event = game['events'][t]
        pts = menu(b, random.Random(911000000+1000*seed+10*n+t), 16)
        x = estimates(np.array([states[-3:][::-1]]), [pts], axis, explicit)[0]
        p = path[-1]
        pick, buy, gain = choose(x, p, mode, k+t, len(cards))
        i, j = int(L[pick]), int(R[pick])
        d = x[j]-x[i]
        gap = d@p
        action = int(gap > 1.e-12 or (abs(gap) <= 1.e-12 and pts[j] < pts[i]))
        check(event['points'] == pts and event['ij'] == [i, j] and event['act'] == action
              and event['buy'] is buy and abs(gain-event['gain']) < 1.e-8
              and move == pts[(i, j)[action]], 'choice before label')
        b.play(move)
        receipt = buy or review
        calls = int(receipt) * (1 + int(target >= 3))
        bit = event['bit']
        check(event['calls'] == calls and ((type(bit) is int and bit in (0, 1))
              if receipt else bit is None), 'receipt')
        ns = event['ns']
        check(ns[0] > 0 and (ns[1] > 0) == receipt and (ns[2] > 0) == buy
              and (event['change'] is not None) == buy, 'billing or timing')
        counts['actions'] += 1
        if receipt:
            name = 'review' if review else 'teaching'
            counts[name] += 1
            counts[name+'_correct'] += int(bit == action)
            counts[name+'_calls'] += calls
        if buy:
            z = (2*bit-1)*d
            new, step = revise(p, z, constraints)
            np.testing.assert_allclose(step, event['change'], atol=1.e-8, rtol=0.)
            path.append(new)
            cards.append(z)
            counts['projected'] += step[2]
            counts['anchor_checks'] += len(constraints)
            counts['nonzero'] += int(step[0] > 1.e-12)
    check(b.game_over, 'incomplete')
    counts['games'] += 1


def ledger(seed: int, mode: str, log: dict, tasks: list, exam: set) -> tuple:
    """Use a plain dictionary and frozen per-lesson snapshots in place of ring storage."""
    rng = random.Random(f'class41/{seed}')
    check(len(log['games']) == 21 and len(log['lessons']) == 9, 'class length')
    shared, saved, guard, paths, archives = {}, [], {}, [], []
    counts = dict.fromkeys(('actions', 'games', 'teaching', 'teaching_calls', 'teaching_correct',
                            'review', 'review_calls', 'review_correct', 'projected',
                            'nonzero', 'anchor_checks'), 0)

    def recall(j: int) -> np.ndarray:
        return saved[j] if mode == 'solo' else .5*(saved[j]+shared[tasks[j][1]])

    for i, task in enumerate(tasks):
        key = task[1]
        history = [] if mode == 'solo' else guard.get(key, [])
        path = [UNIFORM if mode == 'solo' else shared.get(key, UNIFORM)]
        cards = []
        for k, style in enumerate(rng.sample(range(3), 2)):
            n = counts['games']
            play(seed, n, i, style, task, log['games'][n], mode, k*8, path, cards,
                 history, exam, counts)
        row = log['lessons'][i]
        check(len(cards) == row['paid'] and (len(cards) == 5 if mode == 'five'
              else 1 <= len(cards) <= 8), 'course payments')
        w = path[-1]
        np.testing.assert_allclose(row['weights'], w, atol=1.e-9, rtol=0.)
        ok = [d for d in cards if d@w > 2.e-9]
        z = min(ok, key=lambda d: round(float(d@w), 10), default=np.zeros(3))
        m = float(z@w)/2
        check(abs(m-row['margin']) <= 1.e-9, 'anchor mismatch')
        paths.append(path)
        shared[key] = w
        saved.append(w)
        if m > 1.e-9:
            guard.setdefault(key, []).append((z, m))
        archives.append([recall(j) for j in range(i+1)])
        if i % 3 == 2:
            n, j = counts['games'], i//3
            play(seed, n, j, rng.randrange(3), tasks[j], log['games'][n], 'review', 0,
                 [recall(j)], [], [], exam, counts)
    return paths, archives, counts


def prepare(rows: list, maps: np.ndarray) -> tuple:
    """Construct the full held-out [9,360,120] target and six public feature dictionaries."""
    points = np.array([row['points'] for row in rows])
    exact = np.array([row['ownership'] for row in rows])
    truth = decisions(exact, points, True)[0].reshape(9, -1)
    tie = (points[:, R] < points[:, L]).ravel()
    cases = {}
    for axis in (0, 1):
        for explicit in range(3):
            x = estimates(maps, points, axis, explicit)
            cases[axis, explicit] = (x[:, R]-x[:, L]).reshape(-1, 3)
    return truth, tie, cases


def mark(tasks: list, path: list, archive: list, cases: tuple) -> list:
    """Grade all real prefixes plus earlier lessons at each later closure."""
    truth, tie, slopes = cases
    out = []
    for k, (task, _, axis, explicit) in enumerate(tasks):
        hidden = task%3 if axis else task//3
        index = int(np.argmax(path[k][-1]))
        paid = len(path[k])-1
        weights = np.stack([UNIFORM, np.eye(3)[hidden], *path[k], *[r[k] for r in archive[k:]]])
        difference = weights @ slopes[axis, explicit].T
        choice = np.where(np.abs(difference) <= 1.e-12, tie, difference > 0)
        matches = (choice == truth[task]).sum(-1)
        before, after = choice[2], choice[2+paid]
        fixed = int(((before != after) & (after == truth[task])).sum())
        spoiled = int(((before != after) & (before == truth[task])).sum())
        trace = matches[2:3+paid].tolist()
        old = matches[3+paid:].tolist()
        check(trace[-1] == old[0] and trace[-1] == trace[0]+fixed-spoiled, 'closure')
        first = next((j for j, v in enumerate(trace) if v >= 34560), 17)
        held = trace[-1] >= 34560
        stable = max((j+1 for j, v in enumerate(trace) if v < 34560), default=0) if held else 17
        out.append(dict(task=task, paid=paid, correct=trace[-1], start=trace[0], prior=int(matches[0]),
                        given=int(matches[1]), passed=int(held), new=int(held and trace[0] < 34560),
                        lost=int(not held and trace[0] >= 34560), unique=int(held and matches[0] < 34560),
                        prior_only=int(not held and matches[0] >= 34560), fixed=fixed, spoiled=spoiled,
                        meaning=int(index == hidden), n80=first, stable=stable,
                        drop=old[0]-min(old), trace=trace, old=old))
    return out


def summarize(ledgers: list, lessons: list) -> dict:
    """Sum counts by lesson and retain the student, payment and closure trajectories."""
    totals = {key:sum(d[key] for d in ledgers) for key in ledgers[0]}
    fields = [key for key in lessons[0][0] if key not in ('trace','old','task')]
    courses = [{key:sum(subject[i][key] for subject in lessons) for key in fields}
               for i in range(9)]
    all_rows = {key:sum(c[key] for c in courses) for key in fields}
    check(all_rows['paid'] == totals['teaching'] and totals['review'] == 432
          and totals['games'] == 378 and totals['actions'] == 3024, 'group totals')
    return dict(events=totals, courses=courses, totals=all_rows, students=lessons,
                accuracy=all_rows['correct']/(162*43200), worst=all_rows['drop']/(144*43200))


def audit() -> dict:
    """Recompute all live-arm predictions without classifier, run or score imports."""
    check({p.stem for p in GAMES.glob('*.json')} == {str(s) for s in SEEDS}, 'missing logs')
    counts, exam, rows, prior = splits()
    cases = prepare(rows, prior)
    log_hashes = {}
    results = {k:[] for k in MODES}
    totals = {k:[] for k in MODES}
    sources = None
    for seed in SEEDS:
        blob = (GAMES/f'{seed}.json').read_bytes()
        log_hashes[str(seed)] = sha256(blob).hexdigest()
        record = json.loads(blob)
        if sources is None:
            sources = record['inputs']
            for path, digest in sources.items():
                if path not in ('engine', 'weights'):
                    check(sha256((DATA.parent.parent/path).read_bytes()).hexdigest() == digest,
                          f'different input {path}')
                else:
                    check(json.loads(EXAM.read_bytes())['inputs'][path] == digest, 'engine provenance')
        check(seed == record['seed'] and set(record['arms']) == set(MODES)
              and record['inputs'] == sources, 'sources')
        tasks = curriculum(seed)
        for mode in MODES:
            path, archive, stats = ledger(seed, mode, record['arms'][mode], tasks, exam)
            results[mode].append(mark(tasks, path, archive, cases))
            totals[mode].append(stats)
        for a, b in zip(results['bank'][-1][:3], results['solo'][-1][:3], strict=True):
            check(a['trace'] == b['trace'], 'first encounters')
    return dict(splits=counts, exam=sha256(EXAM.read_bytes()).hexdigest(), cases=log_hashes,
                arms={name:summarize(totals[name], results[name]) for name in MODES})


if __name__ == '__main__':
    result = audit()
    if OUT.exists():
        check(result == json.loads(OUT.read_bytes()), 'existing audit differs')
    else:
        with OUT.open('x') as file:
            json.dump(result, file, indent=1, allow_nan=False)
    for name, arm in result['arms'].items():
        print(name, arm['events'], arm['totals'], arm['accuracy'], arm['worst'])
        print('lessons', [c['paid'] for c in arm['courses']], [c['passed'] for c in arm['courses']])
