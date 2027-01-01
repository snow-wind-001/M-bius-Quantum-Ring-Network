"""Exploratory E11 continuation from the same qwen checkpoint, crossing eight questions."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from experiments import stride_online as m
from experiments.stride_shift import change, compare, cycle
from mqr.studies.stride_alarm import Alarm
from mqr.studies.stride_checkpoint import load
from mqr.studies.stride_student import key, value

LOCK = '1e6bbb16e3fafced231d08ad6a753848c440f46adc5ee22aebe38fb053e5aec7'
ARMS = ('qwen', 'reset', 'alarm')
CONDITIONS = ('stable', 'full', 'partial')
FIELDS = ('paid', 'cost', 'qualified', 'false_release', 'published', 'score')


def samples(seed: int, ids: list, encoder, forms: list, handles: list) -> dict:
    out = {}
    for i in ids:
        for j in range(12):
            ep = m.draw(seed*10000+i*12+j, j % 6*2)
            frame = encoder.encode(ep.moves)
            axis = (seed+i+j) % 2
            follow = np.stack([m.sign(encoder.old.book.score(frame.base, forms[0][2*axis+k]))
                               for k in (0, 1)], axis=1)
            draw = np.sort(np.random.default_rng([seed, 119, i, j]).choice(32, 2, replace=False))
            out[i, j] = ep, frame.bits, handles[i][int(j >= 8)], draw, follow
    return out


def run(arm, base, stream, waves, handles, rules, process, terminal, exam, truth) -> tuple:
    s = base.fork()
    if arm == 'reset':
        s.mode = 'reset'
    policy = Alarm(s) if arm == 'alarm' else s
    trace = {i: [] for i in waves[0]}
    for j, wave in enumerate(waves):
        for i in wave:
            ep, bits, query, lottery, follow = stream[i, j]
            y = m.labels(ep.truth, rules[i], 0)
            trace[i].append(m.perform(policy, (ep, bits, query, lottery, y, follow), True))
    items = []
    for i, seq in trace.items():
        item = m.grade(s, i, seq, process, terminal, handles)
        if item['paid'] != sum(len(row['rows']) for row in seq) or any(len(r['rows']) != 2 for r in seq[8:]):
            raise ArithmeticError('Bill mismatch')
        for body, q in handles[i]:
            code = s.read(key(body), q)
            if code != item['code'] or np.mean(m.sign(value(exam[0], code)+q.bias) == truth[i]) != item['score']:
                raise ArithmeticError('Deployment mismatch')
        item.update(false_release=item['published'] and not item['qualified'],
                    path=[[r['n'], r['code']] for r in seq[:8]], decision=seq[-1]['decision'])
        items.append(item)
    if s.paid != base.paid+sum(t['paid'] for t in items) or s.pending or s.attempts:
        raise ArithmeticError('Incorrect continuation charges')
    result = dict(items=items, drift=s.check())
    if arm == 'alarm':
        result.update(history=policy.history, trigger=policy.trigger, reopened=policy.reopened)
    return result, trace


def study(seed: int) -> dict:
    event, forms = m.inputs()
    parent, digest = m.predecessor(seed-2000, event)
    raw = (m.DATA/f'stride_{seed}_qwen_32.e11').read_bytes()
    base, records = load(raw, parent, digest)
    if len(records) != 37*12 or len(base.ledger) != 37:
        raise ValueError('Wrong snapshot')
    encoder = m.Encoder(parent, event)
    _, rules, groups, orders = m.curriculum(seed)
    ids = groups[-1]
    queries = m.language.questions()
    handles = [[(m.language.bodies(f, *pair), q) for f, q in zip(m.language.FAMILIES, queries[pair])]
               for pair in m.PAIRS]
    stream = samples(seed, ids, encoder, forms, handles)
    audit, exam = [m.panel(seed, k, encoder) for k in (1, 2)]
    mapping = cycle(seed)
    partial = np.random.default_rng([seed, 11652]).choice(ids, 4, replace=False).tolist()
    results = {}
    for cond, subset in zip(CONDITIONS, ([], ids, partial)):
        current = rules.copy()
        for i in subset:
            current[i] = change(rules[i], mapping)
        process, _ = m.panel_scores(audit, current, seed)
        terminal, truth = m.panel_scores(exam, current, seed)
        results[cond] = {}
        for arm in ARMS:
            result, trace = run(arm, base, stream, orders[-1], handles, current, process, terminal, exam, truth)
            results[cond][arm] = result
            if cond == 'stable' and arm == 'qwen':
                original = trace
    ref = json.loads((m.DATA/f'stride_{seed}.json').read_bytes())
    old = next(t for t in ref['runs'] if t['mode'] == 'qwen')
    for row in old['lessons'][-8:]:
        i = row['pair']
        compare(original[i], row['trace'], str(seed))
        item = next(t for t in results['stable']['qwen']['items'] if t['pair'] == i)
        compare(item, {k:v for k,v in row.items() if k not in ('trace', 'stage', 'positive')}, str(seed))
    print(seed, 'verified', flush=True)
    return dict(seed=seed, checkpoint=m.digest(raw), partial=partial, cycle=mapping, results=results)


def summary(data: list) -> dict:
    boot = np.random.default_rng(11381).integers(32, size=(10000, 32))

    def stats(x):
        low, high = np.quantile(x[boot].mean(1), [.025, .975], axis=0)
        return dict(zip(FIELDS, np.stack([x.mean(0), low, high], axis=1).tolist()))

    out = {}
    for cond in CONDITIONS:
        alarm = [t['results'][cond]['alarm'] for t in data]
        triggered = [a['trigger'] for a in alarm if a['trigger']]
        out[cond] = dict(triggered=len(triggered), paid_at_alarm=triggered,
                         reopened=sum(a['reopened'] for a in alarm))
        for subset in (('all', 'changed', 'unchanged') if cond == 'partial' else ('all',)):
            groups = {}
            for arm in ARMS:
                rows = [[r for r in t['results'][cond][arm]['items']
                         if subset == 'all' or (r['pair'] in t['partial']) == (subset == 'changed')]
                        for t in data]
                groups[arm] = np.array([[[r[k] for k in FIELDS] for r in batch] for batch in rows], float).mean(1)
            for control in ARMS[:2]:
                groups['alarm-'+control] = groups['alarm']-groups[control]
            out[cond][subset] = {k:stats(x) for k,x in groups.items()}
    return out


if __name__ == '__main__':
    plan = (m.ROOT/'analysis/stride_alarm.md').read_bytes().split(b'<!-- end-methods -->')[0]
    if m.digest(plan+b'<!-- end-methods -->\n') != LOCK:
        raise ValueError('Changed plan')
    with ProcessPoolExecutor(max_workers=4) as pool:
        data = list(pool.map(study, range(11301, 11333)))
    result = dict(plan=LOCK, script=m.digest(Path(__file__).read_bytes()),
                  learner=m.digest((m.ROOT/'mqr/studies/stride_alarm.py').read_bytes()),
                  students=data, summary=summary(data))
    (m.ROOT/'analysis/results/stride_alarm.json').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
