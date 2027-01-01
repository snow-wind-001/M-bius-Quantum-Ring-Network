"""E27 protected transfer cohort and action-for-action counterfactuals."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from analysis.buoyant_check import grades, pair, paired
from experiments import buoyant_guard, buoyant_study
from experiments.buoyant_followup import rotated
from experiments.buoyant_guard import GROUPS, SEEDS, OUT, schedule


def replay(args: tuple) -> tuple:
    """First cohorts stored width inside the digest. Reproduce it and separate actions."""
    seed, method = args
    keys = (buoyant_study.bank if seed < 27201 else rotated)()
    s = buoyant_study.Student(method)
    source, decisions = sha256(), sha256()
    for i, row in enumerate(schedule(seed)[0]):
        s.begin(tuple(keys[t] for t in row.text))
        for g in range(2):
            rec = buoyant_study.play(s, row.code, seed*500+i*2+g)[0]
            source.update(json.dumps(rec, separators=(',', ':')).encode())
            rec.pop('width')
            decisions.update(json.dumps(rec, separators=(',', ':')).encode())
        s.finish()
    return seed, method, source.hexdigest(), decisions.hexdigest()


def queues() -> dict:
    result = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k in ('study', 'followup'):
            rows = json.loads((OUT/f'buoyant_{k}.json').read_text())['rows']
            data = {}
            for seed, method, source, cleaned in pool.map(replay, [(int(s), a) for s in rows
                                                                   for a in ('active', 'fifo')]):
                assert rows[str(seed)][method]['digest'] == source
                data.setdefault(seed, {})[method] = cleaned
            assert all(x['active'] == x['fifo'] for x in data.values())
            result[k] = data
    return result


def evaluate() -> dict:
    path = OUT/'buoyant_guard.json'
    raw = json.loads(path.read_text())
    assert raw['inputs'] == buoyant_guard.inputs() and list(map(int, raw['rows'])) == list(SEEDS)
    scores, ties = buoyant_study.paper(seed=2755001)
    assert np.array_equal(scores, raw['scores']) and np.array_equal(ties, raw['ties'])
    data, common = {m: [] for m in GROUPS}, []
    matches = {'fifo': 0, 'table': 0}
    count = replayed = 0
    for seed, methods in raw['rows'].items():
        tasks, blind = schedule(int(seed))
        for m in matches:
            assert methods[m]['digest'] == methods['guard']['digest']
            matches[m] += 1
        assert list(methods) == list(GROUPS)
        for arm, row in methods.items():
            if int(seed) == SEEDS[0]:
                check = buoyant_guard.run((int(seed), arm))[-1]
                assert all(row[k] == check[k] for k in row if k != 'elapsed')
                replayed += 2*len(row['ledger'])
            for r, t in zip(row['ledger'], tasks[15 if arm == 'late' else 0:], strict=True):
                assert (r['code'], r['kind'], r['stage']) == (t.code, t.kind, t.stage)
            count += 2*len(row['ledger'])
            for restricted in ((False, True) if arm == 'guard' else (False,)):
                item = grades(row, [r.code for r in blind], scores, restricted)
                rec = row['exams'][-1]
                item['extra'] = (scores[np.repeat(np.arange(48), 2), rec['extra']].min(1) >= .8).mean()
                item['full'] = np.mean([k == 32 for v in row['ledger'] for k in v['widths']])
                if 's0_paid' in item:
                    item['saved_gain'] = item['s0_paid'] - item['s3_paid']
                if arm not in ('kernel', 'residual'):
                    for stage in row['exams']:
                        assert stage['extra'] == methods['static']['exams'][0]['extra']
                        assert stage['cases'] == methods['static']['exams'][0]['cases']
                (common if restricted else data[arm]).append(item)
    contrasts = {}
    for arm in GROUPS[1:]:
        c = pair(common if arm == 'late' else data['guard'], data[arm])
        c['passed_with_extra'] = bool(c['success'] and c['delta']['extra'][1] >= -.02)
        contrasts[arm] = c
    return dict(games=count, replayed=replayed, equivalent=matches, sha256=sha256(path.read_bytes()).hexdigest(),
                good_pairs=int((scores.min(2) >= .8).sum()), ties=[int(ties[i*8]) for i in range(6)],
                stats={k: {v: paired([y[v] for y in x]) for v in x[0]} for k, x in data.items()},
                contrasts=contrasts)


if __name__ == '__main__':
    (OUT/'buoyant_queues.json').write_text(json.dumps(queues(), indent=2)+'\n')
    summary = evaluate()
    (OUT/'buoyant_guard_check.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(summary['games'], summary['replayed'], summary['equivalent'])
