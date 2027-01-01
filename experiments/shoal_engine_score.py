"""E25. Public receipts to frozen semantic predictions. No blind labels in online learning."""
from __future__ import annotations

from hashlib import sha256
import json
import random

import numpy as np

from experiments.fjord_engine import SEEDS as E21, draw, opening
from experiments.shoal_engine import (
    ARMS, AT, DATA, KEYS, LOCK, N, OUT as LIVE, ROOT, SEEDS, SHADOW, TABLE, WARM,
    GoBoard, Student, check, closest, course, digest, encode, load, menu, message, scenario,
)
from mqr.studies.shoal_engine import Receipt, nearest

CHECKS = ROOT/'analysis/shoal_engine_checks.md'
CHECK_LOCK = '22ce8a137b02fa9776e8c9c4766c9f4a44c7e4f115266642eb0162ddb369e5c5'
OUT = DATA/'shoal_engine.json'
NAMES = ARMS+SHADOW
BOOT = 5000
LIMIT = 12


def exams(data: dict) -> tuple:
    """Direction-correct and always-first scores on the selected or first exam pair."""
    panels = []
    histories = set()
    for j in range(192):
        row = data['exams'][str(j)]
        key = 350000000+j
        b, _, r = opening(key, random.Random(7000000+key).randrange(6))
        check(b.move_history == row['history'] and b.is_legal(row['ref']), 'panel')
        histories.add(tuple(row['history']))
        pairs = [menu(b, r, 2) for _ in range(N)]
        fallback = [.5-closest([row['ref']], pairs[k], 0) for k in (row['index'], 0)]
        # If the proxy ever ties, even nonzero directions must predict the first move.
        tie = np.equal(row['gains'], 0.)
        panels.append([row['gains'], fallback, fallback*tie])
    check(len(histories) == 192, 'duplicate heldout games')
    return np.asarray(panels), histories


def audit(raw: dict, streams: list, histories: set) -> dict:
    check(raw['plan'] == LOCK and raw['keys'] == digest(TABLE) == KEYS
          and digest(CHECKS) == CHECK_LOCK, 'experiment design')
    old = {tuple(draw(seed*1000+i*100+j, i)[0].move_history)
           for seed in E21 for i in range(4) for j in range(16)}
    seen, warm = set(), set()
    total, paid, calls, games = 0, 0, 0, 0
    peak = 0.
    for seed, student in zip(SEEDS, streams):
        check(course(seed) == student['roles'], 'unknown curriculum')
        available = set()
        for e in student['warm']:
            warm.add(tuple(e['history']))
            total += 1
            r = student['roles'][0]
            bit = r['bits'][r['order'][e['course']]]
            answer = closest([e['ref']], e['pair'], 0)^bit
            check(e['ok'] == int(e['choice'] == answer), 'warm verdict')
        for name in ARMS:
            carry = None
            for i, record in enumerate(student['games'][name]):
                moves = record['history']
                peak = max(peak, record['drift'])
                check(carry is None or moves[0] == carry, 'cross-game action mismatch')
                carry = moves[8]
                b = GoBoard(10)
                for t, move in enumerate(moves):
                    if t in AT:
                        p = AT.index(t)
                        old_name, _, _, _, bit = scenario(student['roles'], 2*i+p//2)
                        available.add(tuple(moves[:t]))
                        e = record['events'][p]
                        calls += 1
                        paid += int(e['proposals'][0][1])
                        check(e['ref'] < 100 and b.is_legal(e['ref']) and
                              move == e['pair'][e['proposals'][0][0]], 'physical move')
                        r = random.Random(340000000+seed*100+4*i+p)
                        choices = [menu(b, r, 2) for _ in range(N)]
                        check(choices[e['selected']] == e['pair'], 'menu changed')
                        answer = closest([e['ref']], e['pair'], 0)^bit
                        for (choice, buy), ok in zip(e['proposals'], e['correct']):
                            check(ok == int(answer == choice) and buy == e['proposals'][0][1]
                                  and not (old_name and buy), 'accuracy, billing or old entry')
                    b.play(move)
                games += 1
                check(moves[-2:] == [100, 100] and b.score()['margin_black'] == record['score'],
                      'terminal game')
        check(not seen & available, 'prefix shared across students')
        seen |= available
    check(games == 640 and calls == 2560 and peak < 1.e-12, 'main accounting')
    pools = (histories, old, seen, warm)
    check(len(warm) == total and sum(map(len, pools)) == len(set.union(*pools)), 'split collision')
    return dict(games=games, warm=total, online=calls, blind=192, old_proxy=len(old),
                new_calls=calls+total+192, unique_online=len(seen), actual_billed_online=paid,
                failed_start_estimate=sum(len(x['warm'])+1 for x in streams[:2]),
                distinct_new=calls+total+192-(calls-len(seen)), drift=peak)


def trace(student: dict, name: str, keys: dict, unseen: tuple | None = None,
          source: str | None = None) -> dict:
    """Replay each learner solely from its emitted commitments and purchased correctness."""
    s = Student(name)
    bank = None if name == 'char' else keys
    roles = student['roles']
    if name in WARM:
        s.enter(-1)
        for j, topic in enumerate(roles[0]['order']):
            text = message(topic, 0)
            s.start_request(text, encode(text, bank))
            for e in student['warm']:
                if e['course'] == j:
                    proposal = s.offer(e['vote'], True if name in SHADOW else None)
                    check(proposal == (e['choice'], True), 'training mismatch')
                    s.settle(bool(e['ok']))
            s.end_request()
        s.leave()
    own = name if name not in SHADOW else 'joint'
    at = SHADOW.index(name)+1 if name in SHADOW else 0
    if source is not None:
        check((name in WARM) == (source in WARM) and source in ARMS and
              name in ARMS, 'unmatched tuition')
        own = source
    events = [e for g in student['games'][own] for e in g['events']]
    hits, costs, directions, trace_size, endings = [], [], [], [], []
    utterances = unseen if unseen is not None else tuple(message(i, 4) for i in range(8))
    held = [encode(t, bank) for t in utterances]

    def snapshot() -> list:
        return [float(np.sign(s.predict(key))) for key in held]

    for u in range(3):
        s.enter(u)
        path = [snapshot()]
        for j in range(6):
            idx = 6*u+j
            _, _, _, text, _ = scenario(roles, idx)
            s.start_request(text, encode(text, bank))
            for e in events[2*idx:2*idx+2]:
                action, buy = e['proposals'][at]
                check(source or s.value == e['before'][at], 'before-action mismatch')
                got = s.offer(e['vote'], buy if name in SHADOW else None)
                if source is not None:
                    # Post hoc only. The owner has already paid for that exact action pair.
                    # Force the old purchasing schedule, never use scores at unpaid steps.
                    s.pending = (buy, got[0], s.pending[2])
                else:
                    check(got == (action, buy), 'billing mismatch')
                s.settle(bool(e['correct'][at] ^ action ^ got[0]) if buy else None)
                check(source or s.value == e['after'][at], 'unpaid feedback or wrong update')
                if buy:
                    path.append(snapshot())
                hits.append(e['correct'][at]^action^got[0])
                costs.append(int(buy))
            s.end_request()
        check(s.paid+1 == len(path) and snapshot() == path[-1], 'unpaid change')
        directions.append(path+[path[-1]]*(LIMIT+1-len(path)))
        endings.append([s.predict(key) for key in held])
        s.leave()
        trace_size.append(len(s.library))
    review = []
    for k, e in enumerate(events[-4:]):
        _, user, _, text, _ = scenario(roles, 18+k//2)
        got = s.revisit(user, text, e['vote'])
        check(source or got == tuple(e['proposals'][at]), 'old action')
        review.append(e['correct'][at]^e['proposals'][at][0]^got[0])
    restored = [[s.frozen_query(u, key) for key in held] for u in range(3)]
    check(restored == endings, 'readout prefix changed')
    # A separate diagnostic uses only archived signs and the previous user's original phrases.
    archive = []
    for u in range(3):
        reg = s.bank[u]
        stored = [Receipt(encode(t, bank), reg.read(t), 0.) for t in reg.tags]
        archive.append([float(np.sign(nearest(key, stored)[1])) for key in held])
    return dict(warm=len(student['warm']) if name in WARM else 0,
                hits=np.array(hits).reshape(3, 6, 2), cost=np.array(costs).reshape(3, 6, 2),
                review=review, direction=directions, archived=archive, library=trace_size)


def threshold(values: np.ndarray) -> tuple:
    """Last axis 0..12, first and sustained N80 with failures capped at 13."""
    hit = values >= .8
    return (np.where(hit.any(-1), hit.argmax(-1), LIMIT+1),
            LIMIT+1-np.cumprod(hit[..., ::-1], axis=-1).sum(-1))


def summarize(routes: dict, mask: np.ndarray, topics: np.ndarray, sign: np.ndarray,
              sample: np.ndarray, sheets: np.ndarray, point: np.ndarray,
              full: bool = False) -> dict:
    """Average subjects equally. All users in the primary cohort contribute the same count."""
    n = len(sign)
    per_user = mask.sum(1)
    check(np.all(per_user == per_user[0]) and per_user[0] > 0, 'unequal subgroup size')
    count = int(per_user[0])
    stats, report = {}, {}
    for name, path in routes.items():
        d = path['direction']
        base = sign[:, :, None, :]*topics[:, :, None, :]
        # S=0 deterministically predicts the first candidate on this exam.
        coeff = np.stack((base*d, base*(d == 0), base*(d != 0)), axis=-1).sum(-2)
        coeff = coeff/topics.sum(2)[:, :, None, None]
        keep = coeff[mask].reshape(n, count, LIMIT+1, 3)
        scores = .5+keep@point
        n80, sustained = threshold(scores)
        a = path['archived']
        old = np.stack((a, a == 0, a != 0), axis=-1)*sign[:, :, :, None]
        old = (old*topics[:, :, :, None]).sum(-2)/topics.sum(2)[:, :, None]
        old = old[mask].reshape(n, count, 3).mean(1)
        def subset(key: str) -> np.ndarray:
            return path[key][mask].reshape(n, count, 6, 2)
        cost, hits = subset('cost'), subset('hits')
        ordinary = dict(first=hits[..., 0].mean((1, 2)), online=hits.mean((1, 2, 3)),
                        per_user=cost.sum((2, 3)).mean(1),
                        skipped=(cost.sum(-1)==0).mean((1, 2)))
        estimates = {k:(float(x.mean()), sample @ x) for k, x in ordinary.items()}
        for k, co in [('exam0', keep[:, :, 0].mean(1)), ('exam', keep[:, :, -1].mean(1)),
                      ('archive', old), ('loss', keep[:, :, -1].mean(1)-old)]:
            offset = 0. if k == 'loss' else .5
            estimates[k] = (float(offset+co.mean(0)@point),
                            offset+np.sum((sample@co)*sheets, 1))
        if full:
            panels = .5+(sheets@keep.reshape(-1, 3).T).reshape(BOOT, n, count, LIMIT+1)
            bn, bs = threshold(panels)
            for k, val, b in [('n80', n80, bn), ('sustained', sustained, bs),
                              ('attainment', n80<=LIMIT, bn<=LIMIT),
                              ('end_hit', scores[:, :, -1]>=.8, panels[:, :, :, -1]>=.8)]:
                estimates[k] = (float(val.mean()), np.sum(sample*b.mean(2), 1))
        stats[name] = estimates
        report[name] = dict(users=n*count, hit=int((n80<=LIMIT).sum()),
                            end_hit=int((scores[:, :, -1]>=.8).sum()),
                            sustained=float(sustained.mean()), n80=float(n80.mean()),
                            by_purchase=scores.mean((0, 1)).tolist(),
                            attainment=np.mean(scores>=.8, axis=(0, 1)).tolist())
    for name, estimates in stats.items():
        report[name]['values'] = {k:interval(v, b) for k, (v, b) in estimates.items()}
        report[name]['joint_minus'] = {k:interval(stats['joint'][k][0]-v, stats['joint'][k][1]-b)
                                      for k, (v, b) in estimates.items()}
    return report


def interval(mean: float, draws: np.ndarray) -> list:
    return [float(mean), *np.quantile(draws, [.025, .975]).tolist()]


def aggregate(streams: list, rows: dict, panels: np.ndarray) -> dict:
    rng = np.random.default_rng(25501)
    def draw_weights(n: int) -> np.ndarray:
        return rng.multinomial(n, np.full(n, 1./n), BOOT)/n
    sw = draw_weights(len(streams))
    bw = draw_weights(len(panels))
    modes = np.array([[r['mode'] for r in s['roles'][1:]] for s in streams])
    sign = 1.-2.*np.array([[r['bits'] for r in s['roles'][1:]] for s in streams])
    train = np.array([[[i in r['order'][:6] for i in range(8)] for r in s['roles'][1:]]
                       for s in streams])
    width = rows['joint']['direction'].shape[-1]
    check(width % 8 == 0, 'incomplete topic coverage')
    sign = np.repeat(sign, width//8, axis=2)
    train = np.repeat(train, width//8, axis=2)
    structured = modes != 0
    users, topics = np.ones_like(modes, bool), np.ones_like(train, bool)
    groups = dict(structured=(structured, topics, 0), everyone=(users, topics, 0),
                  unrelated=(~structured, topics, 0), known=(structured, train, 0),
                  untouched=(structured, ~train, 0), random_menu=(structured, topics, 1),
                  previous=(users & (np.arange(3)<2), topics, 0))
    for j in range(3):
        groups['user'+str(j)] = (users & (np.arange(3)==j), topics, 0)
    out = {}
    for key, (who, test, mode) in groups.items():
        # Keep exact original point estimates by computing them from the original sheets.
        sheets = bw @ panels[:, :, mode]
        out[key] = summarize(rows, who, test, sign, sw, sheets, panels[:, :, mode].mean(0),
                             full=key in ('structured', 'everyone', 'unrelated'))
    return out, sw


def main() -> None:
    check(OUT.parent.is_dir(), 'missing result folder')
    raw = json.loads(LIVE.read_text())
    streams = [raw['streams'][str(seed)] for seed in SEEDS]
    panel, markers = exams(raw)
    checks = audit(raw, streams, markers)
    keys, traces = load(), {}
    for name in NAMES:
        data = [trace(s, name, keys) for s in streams]
        traces[name] = {k:np.stack([s[k] for s in data]) for k in data[0]}
    scores, sw = aggregate(streams, traces, panel)
    bills = {}
    for name, run in traces.items():
        warm = run['warm']
        cost = run['cost'].sum((1, 2, 3))
        active = traces['joint']
        delta = active['cost'].sum((1, 2, 3))+active['warm']-cost-warm
        review = run['review'].mean(1)
        bills[name] = dict(teaching=int(warm.sum()), live=int(cost.sum()),
                           total=int(cost.sum()+warm.sum()), per_student=(warm+cost).tolist(),
                           joint_minus=interval(delta.mean(), sw@delta),
                           revisit=interval(review.mean(), sw@review),
                           mean_library=run['library'].mean(0).tolist())
        if name in ARMS:
            games = [g for s in streams for g in s['games'][name]]
            lengths = [len(g['history']) for g in games]
            bills[name].update(wins=sum(g['score'] > 0 for g in games), games=len(games),
                               margin=np.mean([g['score'] for g in games]),
                               length=np.mean(lengths), min=min(lengths), max=max(lengths))
    check(sum(bills[n]['live'] for n in ARMS) == checks['actual_billed_online'], 'ledger')
    target = scores['structured']['late']['joint_minus']
    passed = bool(target['exam'][1] >= -.03 and target['n80'][2] < 0.
                  and bills['late']['joint_minus'][2] < 0.)
    record = dict(scores=scores, ledger=bills, checks=checks, parent=digest(LIVE),
                  exams=(.5+panel[:, 0, :].mean(0)).tolist(), secondary=CHECK_LOCK,
                  directions={k:sha256(z['direction'].tobytes()).hexdigest()
                              for k, z in traces.items()}, passed=passed)
    OUT.write_text(json.dumps(record, separators=(',', ':'), allow_nan=False)+'\n')
    print('checked', checks, 'passed', passed)
    for name in NAMES:
        group = scores['structured'][name]
        print(name, bills[name]['total'], group['hit'], group['n80'],
              group['values']['exam'], group['joint_minus']['n80'])


if __name__ == '__main__':
    main()
