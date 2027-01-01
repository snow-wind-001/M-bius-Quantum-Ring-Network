"""E40A. Audit public games, matched stopping prefixes and paired effects without the learner."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

from analysis import sound39_audit as prior
from analysis.sound39_audit import GROUPS, check
from mqr.go import GoBoard

DATA = Path(__file__).resolve().parent / 'results'
TIMES = (16, 20, 24, 28, 32, 36, 40, 48)
PRICE = 0.00738008079812636
THRESHOLD = .081586008652
LIVE = ('bank', 'solo', 'keep', 'reset', 'cap')
CONTROL = {'bank': 'keep', 'solo': 'reset', 'cap': 'keep'}
SEEDS = tuple(range(40101, 40119))


def menu(board: GoBoard, rng: random.Random, count: int) -> list:
    """Independent shuffle of the 100 points, retaining only legal stones."""
    pool, out = list(range(100)), []
    while len(out) < count:
        j = rng.randrange(len(pool))
        action = pool[j]
        pool[j] = pool[-1]
        pool.pop()
        if board.is_legal(action):
            out.append(action)
    return out


def game(seed: int, index: int, log: dict, style: int, review: bool) -> None:
    """Check the public game and receipt sequence, including all legal filler moves."""
    history, events = log['history'], log['events']
    check(log['style'] == style and log['review'] is review and len(events) == 8
          and len(history) > TIMES[-1] and history[-2:] == [100, 100], 'game structure')
    board = GoBoard(10)
    rng = random.Random(330000000 + (17000000 + seed) * 100 + index)
    for depth, move in enumerate(history):
        check(type(move) is int, 'move type')
        if depth < 8:
            check([move] == menu(board, rng, 1), 'opening')
        if depth in TIMES:
            k = TIMES.index(depth)
            e = events[k]
            points = menu(board, random.Random(655000000 + seed * 1000 + index * 10 + k), 16)
            i, j = e['ij']
            act, bit, buy, gain = (e[key] for key in ('act', 'bit', 'buy', 'gain'))
            check(e['points'] == points and all(type(t) is int for t in (i, j, act))
                  and 0 <= i < j < 16 and act in (0, 1)
                  and move == points[(i, j)[act]], 'action before receipt')
            check(np.isfinite(gain) and (gain >= PRICE or (i, j) == (0, 1)), 'offer')
            check(type(buy) is bool and (not review or (not buy and gain == 0)), 'review policy')
            queried = review or buy
            check((type(bit) is int and bit in (0, 1)) if queried else bit is None, 'teacher bit')
            change = e['change']
            check((np.shape(change) == (3,) and np.isfinite(change).all()
                   and min(change[:2]) >= 0) if buy else change is None, 'update record')
            times = e['ns']
            check(len(times) == 3 and min(times) >= 0 and times[0] > 0 and
                  (times[1] > 0) == queried and (times[2] > 0) == buy, 'time accounting')
        board.play(move)
    check(board.game_over, 'unfinished game')


def bill(events: list, row: dict, arm: str) -> int:
    """First intercepted offer is indexed by opportunity within a course. Return -1 if none."""
    check(len(events) == 16, 'course length')
    blocked, paid = None, 0
    for k, e in enumerate(events):
        offer = e['gain'] >= PRICE
        if arm in ('keep', 'reset'):
            check(e['buy'] == offer, 'base purchase')
        if arm == 'cap':
            check(e['buy'] == (offer and paid < 5), 'five-payment limit')
        if offer and not e['buy'] and blocked is None:
            blocked = k
        check(e['buy'] == (offer and blocked is None), 'purchase after stop or without offer')
        paid += int(e['buy'])
    mark = row['stopped_at']
    proposed = row['would_stop_at']
    if arm in ('bank', 'solo'):
        check(mark == proposed and (mark is None or paid >= 2), 'invalid learned stop')
    if arm == 'cap':
        check(proposed is None, 'unplanned gate')
    if proposed is None:
        check(row['estimate'] is None, 'spurious stop score')
    else:
        check(type(proposed) is int and np.isfinite(row['estimate'])
              and row['estimate'] <= THRESHOLD, 'stop score')
    check((mark is None or type(mark) is int) and mark == blocked, 'wrong stopping point')
    check(row['paid'] == paid, 'course bill')
    return -1 if blocked is None else blocked


def prefix(x: list, y: list, stop: int) -> None:
    """Match every move up to and including the blocked action, but never its missing receipt."""
    for n, (a, b) in enumerate(zip(x, y, strict=True)):
        for k, (e, f) in enumerate(zip(a['events'], b['events'], strict=True)):
            check(all(e[t] == f[t] for t in ('points', 'ij', 'act'))
                  and abs(e['gain'] - f['gain']) < 1.e-9, 'different offer')
            if n * 8 + k == stop:
                end = TIMES[k] + 1
                check(not e['buy'] and f['buy'] and a['history'][:end] == b['history'][:end],
                      'different intercepted action')
                return
            check(e['buy'] == f['buy'] and e['bit'] == f['bit'], 'different earlier answer')
            if e['buy']:
                np.testing.assert_allclose(e['change'], f['change'], atol=1.e-9, rtol=0.)
        check(a['history'] == b['history'], 'different path')
    check(stop == -1, 'missing stop')


def cutoff(events: list, row: dict) -> tuple:
    """Count purchases strictly before the first withheld purchase on a no-stop path."""
    k = row['would_stop_at']
    if k is None:
        return -1, row['paid']
    check(type(k) is int and 0 <= k < len(events) and events[k]['buy'], 'invalid hypothetical stop')
    n = sum(e['buy'] for e in events[:k])
    check(2 <= n < row['paid'], 'insufficient evidence for hypothetical stop')
    return k, n


def inspect(seed: int, arms: dict, data: dict, index: int, totals: dict) -> dict:
    """Return actual stop indices, and for keep/reset only hypothetical purchase counts."""
    check(set(arms) == set(LIVE), 'real policies')
    times = {m: [] for m in LIVE}
    rng = random.Random(f'court38/{seed}')
    for i in range(9):
        start = 2 * i + i // 3
        styles = rng.sample(range(3), 2)
        if i % 3 == 2:
            styles.append(rng.randrange(3))
        logged, stops = {}, {}
        for m, arm in arms.items():
            check(len(arm['games']) == 21 and len(arm['lessons']) == 9, 'study length')
            logged[m] = arm['games'][start:start+len(styles)]
            for n, style in enumerate(styles):
                row = logged[m][n]
                game(seed, start + n, row, style, n == 2)
                totals[m]['games'] += 1
                for e in row['events']:
                    if e['bit'] is not None:
                        key = 'review' if n == 2 else 'paid'
                        totals[m][key][0] += int(e['bit'] == e['act'])
                        totals[m][key][1] += 1
            events = [e for g in logged[m][:2] for e in g['events']]
            course = arm['lessons'][i]
            stops[m] = bill(events, course, m)
            if m in ('keep', 'reset'):
                stops[m], paid = cutoff(events, course)
                times[m].append(paid)
            check(course['paid'] == data[m]['paid'][index, i], 'array payment mismatch')
        # Initial priors coincide. Every reset has the same fresh within-course beliefs.
        pairs = [('bank', 'solo'), ('keep', 'reset')] if i == 0 else []
        for m, control in CONTROL.items():
            if m == 'solo' or not any(v >= 0 for v in times[m]):
                pairs.append((m, control))
            times[m].append(stops[m])
        for a, b in pairs:
            paired = b == CONTROL.get(a)
            stop = stops[a] if paired else -1
            if paired and a != 'cap':
                check(stop == stops[b], 'real stop differs from no-stop prediction')
            count = 2 if a == 'solo' else len(logged[a])
            prefix(logged[a][:count], logged[b][:count], stop)
            k = int(data[a]['paid'][index, i])
            check((k < data[b]['paid'][index, i]) if stop >= 0 else
                  (k == data[b]['paid'][index, i]), 'matching prefix costs')
            np.testing.assert_array_equal(data[a]['hits'][index, i, :k+1],
                                          data[b]['hits'][index, i, :k+1])
    return times


def matched_mask(times: np.ndarray, reset: bool) -> np.ndarray:
    """Only the first actual interception is isolated if earlier payoffs can carry forward."""
    stopped = times >= 0
    return stopped if reset else stopped & (stopped.cumsum(axis=1) == 1)


def outcomes(passed: np.ndarray, other: np.ndarray, mask: np.ndarray) -> dict:
    """Course frequencies with the same denominator. A failure need not imply harm."""
    return dict(n=int(mask.sum()), both=int((mask & passed & other).sum()),
                harmed=int((mask & ~passed & other).sum()), rescued=int((mask & passed & ~other).sum()),
                neither=int((mask & ~passed & ~other).sum()))


def truncated(data: dict, times: dict) -> dict:
    """Evaluate within-course truncation at the no-stop course starts, without old-task claims."""
    out = {}
    for m, control in CONTROL.items():
        base = data[control]
        n = np.minimum(5, base['paid']) if m == 'cap' else times[control]
        check(np.all((0 <= n) & (n <= base['paid'])), 'invalid prefix length')
        k = np.minimum(n[..., None], np.arange(17))
        h = np.take_along_axis(base['hits'], k[..., None], axis=2)
        out[m] = dict(hits=h, paid=n)
        if m == 'solo':
            np.testing.assert_array_equal(h, data[m]['hits'])
            np.testing.assert_array_equal(n, data[m]['paid'])
    return out


def breakdown(data: dict, times: dict, seeds: tuple) -> dict:
    """Partition purchases and distinguish within-prefix changes from later policy differences."""
    cells = {k: prior.reconstruct(data[k]) for k in LIVE}
    virtual = truncated(data, times)
    output = {}
    for m, x in cells.items():
        ok, step, cost = x['held'], x['stable'], x['cost']
        parts = np.stack((np.where(ok, step, 0), np.where(ok, cost-step, 0),
                          np.where(ok, 0, cost)), axis=2)
        check(np.all(parts >= 0) and np.array_equal(parts.sum(2), cost), 'partition')
        row = {'bills': {s: parts[:, g].sum((0, 1)).tolist() for s, g in GROUPS.items()}}
        if m in CONTROL:
            cut = times[m] >= 0
            matched = matched_mask(times[m], m == 'solo')
            y = cells[CONTROL[m]]
            row['paired'] = {}
            shadow = virtual[m]
            would = shadow['paid'] < y['cost']
            final = shadow['hits'][:, :, -1]
            went = final.sum(-1) >= 288 * final.shape[-1]
            row['shadow'] = {}
            row['matched_courses'] = []
            for s, g in GROUPS.items():
                selected = np.zeros_like(ok)
                selected[:, g] = True
                row['shadow'][s] = dict(**outcomes(went, y['held'], selected & would),
                    paid_delta=int((shadow['paid']-y['cost'])[selected].sum()))
                row['paired'][s] = {
                    label: dict(**outcomes(ok, y['held'], selected & valid),
                                paid_delta=int((cost-y['cost'])[selected & valid].sum()))
                    for label, valid in [('all', np.ones_like(ok)), ('stopped', cut),
                                         ('matched', matched), ('never_stopped_here', ~cut)]}
            for a, b in zip(*np.nonzero(matched)):
                row['matched_courses'].append(dict(seed=seeds[a], course=int(b+1),
                    opportunity=int(times[m][a, b]), paid=[int(z['cost'][a,b]) for z in (x, y)],
                    end=[float(z['end'][a,b]) for z in (x, y)]))
        output[m] = row
    # Compare both limits on exactly the same keep students and acquired evidence.
    a, b = (virtual[m] for m in ('bank', 'cap'))
    delta = a['paid'] - b['paid']
    hits = [v['hits'][:, :, -1].sum(-1) for v in (a, b)]
    den = a['hits'].shape[-1] * 360
    output['allocation'] = {}
    for name, mask in (('shorter', delta < 0), ('same', delta == 0), ('longer', delta > 0)):
        output['allocation'][name] = dict(
            **outcomes(5*hits[0] >= 4*den, 5*hits[1] >= 4*den, mask),
            paid_delta=int(delta[mask].sum()),
            end_delta=float((hits[0][mask].astype(float)-hits[1][mask]).mean()/den)
            if mask.any() else None)
    return output


def recalculate(arm: dict, openings: np.ndarray) -> dict:
    """Recompute threshold times under shared opening weights, before pooling lessons."""
    n, b = openings.shape
    correct = np.einsum('nokb,db->dnok', arm['hits'], openings, optimize=True)
    success = correct >= 288 * b
    # Counting leading failures gives the first crossing. Trailing successes identify
    # the final contiguous run. Padding repeats sealed performance after the last bill.
    first = np.logical_and.accumulate(~success, axis=-1).sum(-1)
    stable = 17 - np.logical_and.accumulate(success[..., ::-1], axis=-1).sum(-1)
    last = correct[..., -1]
    held = success[..., -1]
    paid = np.broadcast_to(arm['paid'], (n, *arm['paid'].shape))
    out = dict(cost=paid, end=last / (360*b), held=held, n80=first, stable=stable,
               through=np.where(held, stable, 0), after=np.where(held, paid - stable, 0),
               failed=np.where(held, 0, paid))
    if 'old' in arm:
        history = np.einsum('nokb,db->dnok', arm['old'], openings, optimize=True)
        old = np.stack([history[:, :, k:, k].min(-1) for k in range(8)], axis=-1)
        out['worst'] = (last[..., :-1] - old) / (360*b)
    return out


def contrast(data: dict, times: dict, draws: int, seed: int) -> dict:
    """Paired student/opening intervals for stopping with and without shared memory."""
    n, _, _, b = data['bank']['hits'].shape
    rng = np.random.default_rng(seed)

    def weights(k):
        boot = rng.multinomial(k, np.full(k, 1. / k), draws)
        return np.vstack([np.ones(k), boot])

    virtual = truncated(data, times)
    users, boards = weights(n), weights(b)
    saved = {}
    for start in range(0, draws + 1, 64):
        part = slice(start, start+64)
        vals = {m: recalculate(data[m], boards[part]) for m in LIVE}

        def stage(values):
            avg = (values * users[part, :, None]).sum(1) / n
            estimates = {s: avg[:, g].mean(1) for s, g in GROUPS.items()}
            estimates['late_minus_early'] = estimates['late'] - estimates['early']
            return estimates

        def store(name, key, values):
            for s, v in stage(values).items():
                key_id = name, s, key
                if key_id not in saved:
                    saved[key_id] = np.empty(draws+1)
                saved[key_id][part] = v

        views = {m: recalculate(row, boards[part]) for m, row in virtual.items()}
        for m, ref in CONTROL.items():
            shadow = views[m]
            for key, v in shadow.items():
                store(f'direct_{m}', key, v.astype(float) - vals[ref][key])
                store(f'carry_{m}', key, vals[m][key].astype(float) - v)
            a, c = shadow['held'], vals[ref]['held']
            store(f'direct_{m}', 'harmed', ~a & c)
            store(f'direct_{m}', 'rescued', a & ~c)
        a, c = views['bank'], views['cap']
        for key in a:
            marginal = a[key].astype(float) - c[key]
            total = vals['bank'][key].astype(float) - vals['cap'][key]
            store('direct_bank_minus_cap', key, marginal)
            store('carry_bank_minus_cap', key, total - marginal)
        store('direct_bank_minus_cap', 'harmed', ~a['held'] & c['held'])
        store('direct_bank_minus_cap', 'rescued', a['held'] & ~c['held'])
        for m, ref in (*CONTROL.items(), ('bank', 'cap'), ('bank', 'solo'), ('keep', 'reset')):
            name = f'{m}_minus_{ref}'
            for key in vals[m]:
                store(name, key, vals[m][key].astype(float) - vals[ref][key])
            a, c = vals[m]['held'], vals[ref]['held']
            store(name, 'harmed', ~a & c)
            store(name, 'rescued', a & ~c)
    for name, s, key in list(saved):
        if name == 'bank_minus_keep' and key not in ('harmed', 'rescued'):
            saved['interaction', s, key] = saved[name, s, key] - saved['solo_minus_reset', s, key]
    out = {}
    for (name, s, k), points in saved.items():
        out.setdefault(name, {}).setdefault(s, {})[k] = [
            float(points[0]), *np.quantile(points[1:], [.025, .975]).tolist()]
    return out


def audit() -> dict:
    """Read only public E40A files and return the independent report to stdout."""
    path = DATA / 'inlet40_score.npz'
    stats = json.loads(path.with_suffix('.json').read_bytes())
    check(sha256(path.read_bytes()).hexdigest() == stats['arrays'], 'score hash')
    check(sha256((DATA/'inlet40_exam.json').read_bytes()).hexdigest() == stats['exam'], 'exam hash')
    check(stats['students'] == len(SEEDS) and stats['openings'] == 120 and stats['draws'] == 2500,
          'unexpected cohort')
    expected = (*LIVE, 'same', 'cross', 'free')
    with np.load(path, allow_pickle=False) as z:
        check({k[:-5] for k in z if k.endswith('_paid')} == set(expected), 'unexpected arms')
        data = {m: {k: z[f'{m}_{k}'] for k in ('hits', 'old', 'paid')} for m in expected}
        prior.auxiliary(z, data, stats)
    points = prior.verify(data, stats)
    points['matched_bills'] = prior.receipts(data)
    totals = {m: dict(games=0, paid=[0, 0], review=[0, 0]) for m in LIVE}
    records = []
    for i, seed in enumerate(SEEDS):
        raw = (DATA/'inlet40_games'/f'{seed}.json').read_bytes()
        check(sha256(raw).hexdigest() == stats['cases'][str(seed)], 'game hash')
        record = json.loads(raw)
        if i == 0:
            terms = record['inputs']
            for key, path in [('analysis/results/inlet40_fit.json', DATA/'inlet40_fit.json'),
                              ('analysis/results/sound39_price.json', DATA/'sound39_price.json')]:
                check(sha256(path.read_bytes()).hexdigest() == terms[key], 'price source')
            check(json.loads((DATA/'inlet40_fit.json').read_bytes())['threshold'] == THRESHOLD
                  and json.loads((DATA/'sound39_price.json').read_bytes())['price'] == PRICE,
                  'price constants')
        check(record['seed'] == seed and record['inputs'] == terms, 'case contract')
        records.append(inspect(seed, record['arms'], data, i, totals))
    for m in LIVE:
        np.testing.assert_array_equal(data[m]['hits'][:, :, 0], data['bank']['hits'][:, :, 0])
        for k, v in totals[m].items():
            check(v == stats['ledger'][m][k], f'{m} {k}')
    times = {m: np.array([rec[m] for rec in records]) for m in LIVE}
    effects = contrast(data, times, stats['draws'], stats['seed'])
    for m in ('solo', 'keep', 'cap'):
        for s, intervals in effects[f'bank_minus_{m}'].items():
            for k in ('cost', 'end', 'held', 'n80', 'stable', 'worst'):
                np.testing.assert_allclose(intervals[k], stats['difference'][m][s][k],
                                           atol=1.e-12, rtol=0.)
    secondary = {}
    for m in ('keep', 'cap'):
        d = effects[f'bank_minus_{m}']['all']
        np.testing.assert_allclose(np.array(d['cost']) * 9, stats['cumulative'][m][-1],
                                   atol=1.e-12, rtol=0.)
        secondary[m] = dict(bill=d['cost'][2] < 0, accuracy=d['end'][1] > -.01,
                            held=d['held'][1] >= -.05 - 1.e-12, retain=d['worst'][2] < .005,
                            stable=d['stable'][2] < 1.)
    check(secondary == stats['stop_gates'], 'stopping gates')
    return dict(secondary=secondary, arrays=stats['arrays'], points=points, receipts=totals, contrasts=effects,
                partition=breakdown(data, times, SEEDS))


if __name__ == '__main__':
    print(json.dumps(audit(), indent=1, allow_nan=False))
