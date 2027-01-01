"""Compare whole-map learners using the same stream, without access to middle labels."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from analysis.tidal_score import interval, prompts, exam
from experiments.tidal_study import pair, schedule, prefix, menu, closest, lock as old
from experiments.tidal_meaning import PATH, INDEX, lock
from mqr.studies.tidal_semantic import ARMS, ITEMS, KEY, MAP, Semantic, representation
from mqr.studies.tidal_new import RESERVE
from mqr.studies.tidal_words import BLIND, TRAIN, OUT, ROOT, apply_op


def load() -> dict:
    meta = json.loads(INDEX.read_bytes())
    assert lock() == meta['inputs'] and sha256(PATH.read_bytes()).hexdigest() == meta['cache']
    with np.load(PATH, allow_pickle=False) as data:
        return {k: representation(data, k) for k in ARMS}


def suite(g: tuple, length: int, relative: bool, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    marks = rng.integers(0, 2 if relative else 4, (256, length))
    idx = np.array([[KEY[w] for w in group] for group in g])
    seq = idx[marks, rng.integers(idx.shape[1], size=marks.shape)]
    start = np.tile([0, 1], (len(seq), 1))
    end = start.copy()
    for j, row in enumerate(marks):
        for k in row:
            end[j] = MAP[k, end[j]]
    return start, seq, end


def assess(tables: np.ndarray, group: tuple) -> dict:
    """No outcome, hidden midpoints or the blind group membership reaches the model."""
    result = {}
    for n in (1, 2, 8, 32):
        for name, rel in (('natural', False), ('paired', True)):
            s, q, y = suite(group, n, rel, 302100+n)
            a, b = exam(tables, (s, q, y))
            result[name+str(n)] = a if rel else b
            if n == 32 and rel:
                _, other, end = suite(TRAIN, n, rel, 302100+n)
                assert np.array_equal(end, y)
                result['trained'] = exam(tables, (s, other, y))[0]
                other[:, [0, -1]] = q[:, [0, -1]]
                result['mixed'] = exam(tables, (s, other, y))[0]
    result['primary'] = .5*(result['paired8']+result['paired32'])
    result['normal'] = sum(result[f'natural{n}'] for n in (1, 2, 8, 32))/4
    for i, g in enumerate(group):
        a = tables[:, [KEY[t] for t in g]]
        result['op'+str(i)] = (a == MAP[i]).all(2).mean(1)
    v = tables[:, [KEY[t] for g in group[:2] for t in g]]
    result['collapse'] = (v[:, :, 0] == v[:, :, 1]).mean(1)
    result['exact'] = sum(result['op'+str(i)] for i in range(4))/4
    return result


def lesson(seed: int, mode: str, f: dict) -> tuple:
    s = Semantic(f[mode], mode)
    initial = s.scores.copy()
    history, timing = [], 0.
    for j, (rows, _) in enumerate(schedule(seed)):
        r = random.Random(seed*100+j)
        b = prefix(r)
        events = []
        for start, seq, target in rows:
            options, votes, n = pair(b, r)
            a, trace = s.predict(start, seq, votes)
            before = b.move_history.copy()
            b.play(options[a])
            reply = menu(b, r, 1)[0]
            b.play(reply)
            hit = closest(before, options, target) == a
            s.result(hit)
            events.append([*options, a, reply, n, int(hit)])
        b.play(100)
        b.play(100)
        assert b.game_over
        tic = perf_counter()
        s.update()
        timing += perf_counter()-tic
        assert s.log[-1]['maps'] == 8*(j+1)
        history.append(dict(steps=events, prefix=b.move_history[:32], update=s.log[-1],
                            table=''.join(map(str, (s.scores>0).astype(int).flatten()))))
    return history, timing, initial, s


def collect() -> dict:
    f = load()
    results, timing, metrics = {}, {}, {}
    for mode in ARMS:
        start = perf_counter()
        results[mode] = {}
        times, hits, tables = [], [], []
        for seed in range(30101, 30133):
            history, t, initial, s = lesson(seed, mode, f)
            results[mode][seed] = history
            times.append(t)
            hits.append([np.mean([item[-1] for item in j['steps']]) for j in history])
            tables.append((s.scores>0).astype(int))
        tables = np.stack(tables)
        assert (tables == tables[0]).all()
        timing[mode] = [perf_counter()-start, sum(times)]
        metrics[mode] = {}
        for k, group in (('previous', BLIND), ('fresh', RESERVE)):
            before = assess((initial[None]>0).astype(int), group)
            scores = assess(tables[:1], group)
            metrics[mode][k] = {name: [float(before[name][0]), float(val[0])] for name, val in scores.items()}
        metrics[mode]['online'] = interval(np.mean(hits, 1))
        metrics[mode]['stages'] = np.mean(hits, 0).tolist()
        metrics[mode]['by_student'] = np.mean(hits, 1).tolist()
        print(mode, {k: v for k, v in metrics[mode]['fresh'].items()
                     if k in ('exact', 'collapse', 'primary', 'paired32', 'normal', 'mixed')}, metrics[mode]['online'])
    for m in ARMS:
        metrics[m]['delta'] = interval(np.array(metrics['inject']['by_student'])-metrics[m]['by_student'])
    return dict(record=results, stats=metrics, elapsed=timing)


def main() -> None:
    out = collect()
    out['inputs'] = {**old(), **{str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in
                     [INDEX, Path(__file__).resolve(), ROOT/'mqr/studies/tidal_semantic.py',
                      ROOT/'analysis/tidal_score.py']}}
    file = OUT/'tidal_maps.json'
    if file.exists():
        prior = json.loads(file.read_bytes())
        assert out['inputs'] == prior['inputs'] and out['stats'] == prior['stats']
        assert json.loads(json.dumps(out['record'])) == prior['record']
    else:
        file.write_text(json.dumps(out, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
