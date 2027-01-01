"""E31. Score all paired exams after the experiment, including failures and paid warmup."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments import arc_study as main, arc_certificate as second
from mqr.studies.arc_protocol import PROGRAM, BITS, Reader

OUT = main.OUT / 'arc_score.json'
CODES = np.array(PROGRAM)[:, BITS]
CORRECT = np.repeat(np.arange(4), 16)
BOOT = np.random.default_rng(310409).integers(48, size=(10000, 48))


def ci(values: np.ndarray) -> list:
    if not np.isfinite(values).all():
        raise ArithmeticError('Invalid paired statistic')
    return [float(values.mean()), *np.quantile(values[BOOT].mean(1), [.025, .975]).tolist()]


def prior_sequence(bank: tuple, seed: int, kind: str) -> np.ndarray:
    """Only public paid labels. Identical regardless of private convention or path."""
    anchors, tasks = main.schedule(seed, 0)
    reader = Reader(bank)
    base = {k: main.LABEL[k] for k in anchors}
    reader.learn(base)
    out = [reader.resolve(main.EVAL)]
    for row in tasks:
        k = row[3]
        if kind == 'fresh':
            reader = Reader(bank)
            reader.learn({**base, k: main.LABEL[k]})
        elif kind != 'static':
            reader.learn({k: main.LABEL[k]})
        out.append(reader.resolve(main.EVAL))
    return np.array(out)


def cost(scores: np.ndarray, sustained: bool = False) -> int:
    hits = (scores >= .8)
    if sustained:
        hits = np.minimum.accumulate(hits[::-1])[::-1]
    return int(hits.argmax()) if hits.any() else 11


def measure(record: dict, count: int, names: np.ndarray, arm: str) -> dict:
    seed = record['seed']
    anchors, tasks = main.schedule(seed, count)
    assert len(anchors) == 8 and not set(main.EVAL).intersection(anchors)
    programs = np.array([t[2] for t in tasks])
    ref = CODES[programs[:, None], CORRECT]
    final = np.array([t['path'][-1] for t in record['tasks']])
    # Each course's entire future under continually shared readout, with that course's program.
    shared = (CODES[final[:, None, None], names[None, 1:, :]] == ref[:, None, :]).mean(-1)
    shared_min = np.minimum.accumulate(shared[:, ::-1], axis=1)[:, ::-1]
    drift = shared.diagonal() - shared_min.diagonal()
    rows = []
    exams = []
    first = record['first']
    def hit(g: dict, start: int = 0, end: int = 16) -> float:
        return sum(t[5] for t in g['moves'][start:end]) / (end-start)
    fees = 16
    visits = []
    rejected = first['rejected']
    for j, (t, assignment) in enumerate(zip(record['tasks'], tasks)):
        a, b, true, new, replaced, changed = assignment
        assert t['new'] == main.LABEL[new] and new not in main.EVAL
        before = names[0 if arm == 'fresh' else j]
        path = np.array(t['path'])
        charge = len(path)+1
        g = t['game']
        rejected += g['rejected']
        assert 4 <= charge <= 10 and sum(e[-1] for e in g['moves']) == charge
        fees += charge
        v = (CODES[path[:, None], before] == ref[j]).mean(1)
        curve = np.r_[v, v[-1], shared[j, j]]
        reached, sustained = cost(curve), cost(curve, True)
        hint = t['hint']
        wrong = hint is not None and hint != true//4
        exams.append(curve.tolist())
        if 'visit' in t:
            visits.append(hit(t['visit']))
            rejected += t['visit']['rejected']
        rows.append(dict(fee=charge, n=reached, stay=sustained, initial=curve[0], zero=int(reached == 0),
                         final=curve[-1], pass80=int(curve[-1] >= .8), fail=int(reached == 11),
                         program=int(path[-1] == true), query=hit(g, 10), online=hit(g), cut=t['cut']/6,
                         prior=int(hint is not None), mismatch=int(wrong), miss=int(wrong and final[j] != true),
                         cert=int(t['certified']), drift=drift[j], private=charge-2, changed=int(changed),
                         review=int(t['votes'] > 1), step=t['step']))
    row = {k: np.array([v[k] for v in rows]) for k in rows[0]}
    stats = {k: np.mean(v) for k, v in row.items()}
    stats.update(bill=fees, paidPrivate=fees-106, visit=np.mean(visits), fmax=max(drift),
                 rejections=rejected, total=record['timing'][0], fit=record['timing'][1],
                 status0=hit(first), successes=int(sum(row['pass80'])==45))
    for start in (0, 15, 30):
        for k in ('fee','n','stay','final','pass80','zero','fail','query','mismatch'):
            stats[k+str(start)] = np.mean(row[k][start:start+15])
    for k in ('fee','n','stay','query','pass80','final'):
        stats['late_'+k] = stats[k+'30']-stats[k+'0']
    return dict(score=stats, rows=row, exams=exams)


def summary(groups: dict) -> dict:
    def series(arm):
        return {k: np.array([s['score'][k] for s in groups[arm]]) for k in groups[arm][0]['score']}
    data = {a: series(a) for a in groups}
    out = {}
    for arm, stats in data.items():
        def stack(k, a=arm):
            return np.stack([s['rows'][k] for s in groups[a]])
        subset = (stack('zero')+stack('zero','local')) == 0
        pair = subset & (stack('fail')+stack('fail','local') == 0)
        assert subset.any(1).all()
        def average(v):
            return np.sum(v * subset, 1) / subset.sum(1)
        g = {}
        for k in ('fee', 'n', 'stay', 'final', 'pass80', 'fail', 'query'):
            g[k] = ci(average(stack(k)))
            g['diff_'+k] = ci(average(stack(k)-stack(k,'local')))
        if pair.any():
            g['conditional_ratio'] = float((1 - stack('n')[pair]/stack('n','local')[pair]).mean())
        out[arm] = dict(stats={k: ci(v) for k,v in stats.items()},
            delta={k: ci(v-data['local'][k]) for k,v in stats.items()},
            common=g, n_common=int(subset.sum()), both_passing=int(pair.sum()),
            totals={k: int(stack(k).sum()) for k in (
                'prior','mismatch','miss','cert','fail','pass80','program','zero','changed','review')},
            all_students=int(stats['successes'].sum()), costs=np.bincount(stack('private').ravel()).tolist())
    return out


def main_score() -> None:
    bank = main.features()
    output = {}
    hashes = {}
    for name, path, seeds, lock in (('A',main.PATH,main.SEEDS,main.inputs), ('B',second.PATH,second.SEEDS,second.lock)):
        raw = json.loads(path.read_bytes())
        assert raw['inputs'] == lock() and len(raw['runs']) == 48
        hashes[name] = sha256(path.read_bytes()).hexdigest()
        arms = list(raw['runs'][0]['0'])
        by_count = {k: {a: [] for a in arms} for k in ('0','6','45')}
        arrays = {}
        for seed, run in zip(seeds, raw['runs']):
            modes = ('path','static','fresh') if name == 'A' else ('path',)
            labels = {m: prior_sequence(bank, seed, m) for m in modes}
            for count, experiments in run.items():
                for arm, record in experiments.items():
                    assert record['seed'] == seed
                    values = measure(record, int(count), labels.get(arm, labels['path']), arm)
                    by_count[count][arm].append(values)
        output[name] = {}
        for k, groups in by_count.items():
            for a, group in groups.items():
                for col in group[0]['rows']:
                    arrays[f'{k}_{a}_{col}'] = np.stack([v['rows'][col] for v in group])
            output[name][k] = summary(groups)
            for a, g in output[name][k].items():
                print(name, k, a, *[round(g['stats'][col][0], 5) for col in
                      ('bill','n','final','pass80','query','cut','fmax')], g['totals']['miss'], g['n_common'])
        target = OUT.with_name(f'arc_{name}_metrics.npz')
        if target.exists():
            with np.load(target, allow_pickle=False) as old:
                assert set(arrays) == set(old) and all(np.array_equal(array,old[k]) for k,array in arrays.items())
        else:
            np.savez_compressed(target, **arrays)
    output['hashes'] = hashes
    if OUT.exists():
        assert json.loads(OUT.read_bytes()) == output
    else:
        OUT.write_text(json.dumps(output, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main_score()
