"""E24. Validate every supervised decision, carry, bill, new course and held-out exam."""
from __future__ import annotations

from copy import deepcopy
import json
import random

import numpy as np

from experiments.fjord_engine import SEEDS as PRIOR_SEEDS, draw, opening
from experiments.lagoon_engine import (
    ARMS, AT, DATA, DEVELOPMENT, LOCK, OLD, OUT as LIVE, SEEDS, Delay, GoBoard, Learner,
    bisectors, calibrate, closest, courses, digest, field, menu, prior, require, tune,
)
from experiments.lagoon_engine_exam import LOCK as EXAM_LOCK, OUT as EXAM

OUT = DATA / 'lagoon_engine.json'
NAMES = ARMS + ('matched',)
METRICS = ('first', 'second', 'online', 'paid', 'direction0', 'direction1', 'direction2',
           'brier0', 'brier2', 'trust', 'step', 'wrong_stop')


def validate(live: dict, exam: dict, model: tuple) -> dict:
    """Recompute offers from public boards; independently recover judgments and charges."""
    require(live['plan'] == LOCK and live['previous'] == digest(DEVELOPMENT) == OLD
            and json.loads(json.dumps(tune())) == live['development'], 'tuning')
    require(exam['plan'] == EXAM_LOCK and exam['proxy'] == live['proxy'] and
            live['engine'] == exam['engine'] == json.loads(DEVELOPMENT.read_text())['engine'],
            'changed measurements')
    panels = {tuple(x['history']) for x in exam['rows']}
    require(len(panels) == 192, 'repeated exam board')
    old = {tuple(draw(seed*1000+p*100+j, p)[0].move_history)
           for seed in PRIOR_SEEDS for p in range(4) for j in range(16)}
    require(len(old) == 1024, 'E21')
    dev = set()
    for seed in range(23101, 23133):
        for p in range(17):
            key = seed*10000+p*100
            dev.add(tuple(opening(key, random.Random(7000000+key).randrange(6))[0].move_history))
    require(len(dev) == 544, 'E23')
    warm, prior_streams = set(), set()
    games, calls, charged, drift = 0, 0, 0, 0.
    duplicate, paid = 0, 0
    for seed in SEEDS:
        stream = live['streams'][str(seed)]
        current = set()
        change, swap, tasks = courses(seed)
        require((change, swap, tasks) == (stream['change'], stream['swap'], stream['commands']),
                'task generator')
        params = live['development']['parameters']
        original, rows = calibrate(seed, model, None, params, stream['warm'])
        require(rows == stream['warm'], 'warm receipt')
        j, prev = -1, -1
        for row in rows:
            phase = row['phase']
            j = j+1 if j >= 0 and phase == prev else 0
            prev = phase
            key = 260000000+seed*100+phase*5+j
            board = opening(key, random.Random(7000000+key).randrange(6))[0]
            warm.add(tuple(board.move_history))
        charged += len(rows)
        for arm in ARMS:
            group = [Learner(arm, params)]
            if arm == 'switch':
                group.append(Learner('tree', params, True))
            if arm not in ('local', 'late'):
                for s in group:
                    s.archive = deepcopy(original.archive)
                    size = s.q.shape[1]
                    s.q = np.repeat(original.q/size, size, 1)
            carry = None
            records = stream['arms'][arm]
            require(len(records) == 13, 'wrong count')
            for index, record in enumerate(records):
                games += 1
                hist = record['history']
                require(carry is None or hist[0] == carry, 'cross-game intervention')
                b, d = GoBoard(10), Delay(8)
                for t, move in enumerate(hist):
                    if t in AT:
                        calls += 1
                        current.add(tuple(hist[:t]))
                        pos = AT.index(t)
                        c = tasks[index*2+pos//2]
                        e = record['events'][pos]
                        require(e['ref'] < 100 and b.is_legal(e['ref']), 'GTP reference')
                        if pos % 2 == 0:
                            for s in group:
                                s.begin_task(c['edge'], c['room'])
                        r = random.Random(280000000+seed*100+4*index+pos)
                        pairs, slot = [menu(b, r, 2) for _ in range(9)], r.randrange(2)
                        votes = (bisectors(np.array(pairs)) @ field(b, d, model)[2]).clip(0., 1.)
                        require(e['before'] == [s.p for s in group] and e['slot'] == slot and
                                e['trust'] == [s.trust for s in group], 'prior mismatch')
                        commits = [group[0].offer(votes, slot)]
                        decision, buy, q, _ = commits[0]
                        if len(group) > 1:
                            commits.append(group[1].offer(votes, slot, buy))
                        require([list(a) for a in commits] == e['commits'] and e['paid'] == buy and
                                e['pair'] == pairs[0] and e['clarify'] == pairs[q] and
                                move == pairs[0][decision], 'action or bill mismatch')
                        paid += int(buy)
                        duplicate += int(buy and set(pairs[q]) == set(pairs[0]))
                        action, answer = [closest([e['ref']], pairs[k], 0)^slot^c['bit']
                                          for k in (0, q)]
                        require(e['correct'] == [int(a[0] == action) for a in commits],
                                'incorrect score')
                        for s, a in zip(group, commits):
                            s.settle(bool(a[3] == answer) if buy else None)
                        require(e['after'] == [s.p for s in group], 'unpaid or lost update')
                        if pos % 2:
                            require(e['step'] == [s.finish() for s in group], 'course mutation')
                            drift = max(drift, e['drift'])
                    b.play(move)
                    if move != 100:
                        d.push(move)
                require(hist[-2:] == [100, 100] and b.game_over and
                        b.score()['margin_black'] == record['score'], 'endpoint')
                carry = hist[8]
        require(not current & prior_streams, 'same prefixes across distinct students')
        prior_streams.update(current)
    require(drift < 1.e-12, 'old command drift')
    sets = (panels, warm, prior_streams, old, dev)
    require(len(warm) == charged and sum(map(len, sets)) == len(set.union(*sets)),
            'overlap across enrollment / live / old / exams')
    require(games == 1040 and calls == 4160, 'physical costs')
    return dict(warm=charged, online=calls, exam=len(panels), new_gtp=calls+charged+len(panels),
                old_coordinates=len(old), old_development=len(dev), distinct_online=len(prior_streams),
                physical_purchases=paid, same_pair_clarifications=duplicate,
                distinct_total_new=len(warm)+len(panels)+len(prior_streams), games=games,
                max_register_drift=drift)


def cohort(streams: list, name: str) -> tuple:
    """One row per person and course. Last two commands have no training ballots."""
    group = 'switch' if name == 'matched' else name
    a = int(name == 'matched')
    stats, earlier, lengths, areas = [], [], [], []
    for stream in streams:
        earlier.append(0 if group in ('late', 'local') else len(stream['warm']))
        records = stream['arms'][group]
        events = [e for game in records for e in game['events']]
        areas.extend([g['score'] for g in records])
        lengths.extend([len(g['history']) for g in records])
        rows = []
        for i, cmd in enumerate(stream['commands']):
            x, y = events[i*2:i*2+2]
            require(x['paid'] == (i < 24) and x['after'][a] == y['before'][a] and
                    (i < 24 or not y['paid']), 'price or interrupted task')
            sign = 1-2*cmd['bit']
            curve = sign*(2*np.array([x['before'][a], x['after'][a], y['after'][a]])-1.)
            first, second = x['correct'][a], y['correct'][a]
            rows.append([first, second, .5*(first+second), int(x['paid'])+int(y['paid']),
                         *(.5+.5*np.sign(curve)), .25*(curve[0]-1)**2, .25*(curve[-1]-1)**2,
                         x['trust'][a], y['step'][a], int(i < 24 and not y['paid'] and curve[1]<0)])
        for src, idx in [(0, 24), (2, 25)]:
            require(abs(rows[idx][7]-rows[src][8]) < 1.e-12, 'old task changed')
        stats.append(rows)
    x = np.array(stats)
    ledger = dict(warm=sum(earlier), novel=int(x[:, :24, 3].sum()), revisit=int(x[:, 24:, 3].sum()),
                  per_person=(np.array(earlier)+x[:, :, 3].sum(1)).tolist(),
                  mistaken_early_stop=int(x[:, :, -1].sum()))
    ledger['total'] = ledger['warm']+ledger['novel']+ledger['revisit']
    ledger['mean_step'] = float(x[:, :24, 10].mean())
    if name != 'matched':
        ledger.update(games=len(areas), length=float(np.mean(lengths)), min_length=min(lengths),
                      max_length=max(lengths), wins=int((np.array(areas) > 0).sum()),
                      area=float(np.mean(areas)))
    return x, ledger


def masks(streams: list) -> dict:
    labels = []
    for s in streams:
        person = []
        since = np.zeros(3, int)
        seen = set()
        for i, c in enumerate(s['commands']):
            moved = c['room'] in s['swap'] and i >= s['change']
            if moved:
                since[c['room']] += 1
            person.append([i < 24, i < s['change'], moved, since[c['room']], c['mode'],
                           c['sign'], c['edge'] in seen])
            seen.add(c['edge'])
        labels.append(person)
    new, before, moved, delay, mode, sign, seen = np.moveaxis(np.array(labels), 2, 0)
    new = new.astype(bool)
    moved = new & moved.astype(bool)
    before = before.astype(bool)
    idx = np.arange(26)[None]
    return dict(novel=new, revisit=~new, pre=before, post=new & ~before, swapped=moved,
                first_after=moved & (delay == 1), second_after=moved & (delay == 2),
                later_after=moved & (delay >= 3), stable_post=new & ~moved & ~before,
                direct=new & (mode == 1), reversed=new & (mode == -1), iid=new & (mode == 0),
                first_edge=new & (seen == 0), seen_edge=new & (seen == 1),
                reversed_stable=new & (mode == -1) & ~moved & (idx >= 3),
                reversed_after=moved & (mode == -1),
                unexpected=new & (mode == -sign), early=new & (idx < 6),
                late=new & (idx >= 18), first_exposure=new & (idx < 3),
                before_repeat=before & (idx >= 3), same_names=((idx == 0) | (idx == 2)) & new)


def interval(mean: float, boots: np.ndarray) -> list:
    return [float(mean), *np.quantile(boots, [.025, .975]).tolist()]


def group_report(raw: dict, mask: np.ndarray, gain: np.ndarray,
                 students: np.ndarray, sheets: np.ndarray) -> dict:
    """Pair over students and independently resample shared exam openings."""
    keep = mask.any(1)
    count = mask[keep].sum(1)
    if not len(count):
        return dict(people=0, courses=0)
    boot = students[:, keep]
    boot = boot[boot.sum(1)>0]
    boot = boot/boot.sum(1, keepdims=True)
    exam = sheets[:len(boot)] @ gain
    means, draws = {}, {}
    out = dict(people=int(keep.sum()), courses=int(mask.sum()), arms={})
    for arm, x in raw.items():
        person = (x[keep]*mask[keep, :, None]).sum(1)/count[:, None]
        mean = person.mean(0)
        samples = boot@person
        exams = .5 + (mean[4:7]*2-1)*gain.mean()
        simulations = .5 + (samples[:, 4:7]*2-1)*exam[:, None]
        means[arm] = np.r_[mean, exams]
        draws[arm] = np.column_stack((samples, simulations))
    names = METRICS+('exam0', 'exam1', 'exam2')
    for arm, x in raw.items():
        state = x[mask][:, 4:7]
        hit = .5+(state*2-1)*gain.mean() >= .8
        n80 = np.where(hit.any(1), hit.argmax(1), 3)
        values = {k:interval(a, b) for k, a, b in zip(names, means[arm], draws[arm].T)}
        diffs = {k:interval(a, b) for k, a, b in zip(
            names, means['switch']-means[arm], (draws['switch']-draws[arm]).T)}
        out['arms'][arm] = dict(values=values, switch_minus=diffs,
                                attained=int(hit.any(1).sum()), capped_n80=float(n80.mean()))
    return out


def main(model: tuple | None = None) -> None:
    live, exam = json.loads(LIVE.read_text()), json.loads(EXAM.read_text())
    if model is None:
        model, key = prior()
        require(key == live['proxy'], 'teacher proxy')
    checks = validate(live, exam, model)
    streams = [live['streams'][str(seed)] for seed in SEEDS]
    x, bills = {}, {}
    rng = np.random.default_rng(24812)
    def draws(n: int) -> np.ndarray:
        return rng.multinomial(n, np.full(n, 1./n), 5000)/n
    people, test, old = draws(len(streams)), draws(128), draws(64)
    curves = {}
    for name in NAMES:
        x[name], bills[name] = cohort(streams, name)
        a = x[name][:, :, 3]
        earlier = np.array(bills[name]['per_person'])-a.sum(1)
        curves[name] = (earlier[:, None]+a.cumsum(1)).mean(0).tolist()
    require(sum(bills[a]['novel'] for a in ARMS) == checks['physical_purchases'], 'invoice')
    for name in NAMES:
        v = np.subtract(bills['switch']['per_person'], bills[name]['per_person'])
        bills[name]['switch_minus_total'] = interval(v.mean(), people @ v)
        change = x[name][:, 18:24, :].mean(1) - x[name][:, :6, :].mean(1)
        bills[name]['last_minus_first_six'] = {k:interval(z.mean(), people @ z)
                                               for k, z in zip(METRICS, change.T)}
    gains = np.array([r['gain'] for r in exam['rows']])
    reports = {}
    for key, mask in masks(streams).items():
        is_old = key in ('revisit', 'same_names')
        sheets, points = (old, gains[128:]) if is_old else (test, gains[:128])
        reports[key] = group_report(x, mask, points, people, sheets)
    report = dict(live=digest(LIVE), exam=digest(EXAM), checks=checks, ledger=bills,
                  proxy_test=interval(.5+gains[:128].mean(), .5+test@gains[:128]),
                  proxy_revisit=interval(.5+gains[128:].mean(), .5+old@gains[128:]),
                  cumulative_cost=curves, groups=reports)
    OUT.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    print('ledger', checks, report['proxy_test'])
    for name in NAMES:
        novel = reports['novel']['arms'][name]
        print(name, bills[name]['total'], [round(novel['values'][k][0], 5)
                                          for k in ('first', 'online', 'paid', 'exam2')],
              novel['switch_minus']['first'], novel['switch_minus']['paid'])


if __name__ == '__main__':
    main()
