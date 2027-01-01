"""Single-actor E37 replay. Keep storage, timing and peak-allocation measurements separate."""
from __future__ import annotations

import gc
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
from time import perf_counter_ns
import tracemalloc

import numpy as np

from experiments import berth_pack as trial
from mqr.studies.berth_pack import PATTERNS, Packed, restore
from mqr.studies.cove_student import Student

OUT = trial.OUT.with_name('berth_pack_latency.json')
ARMS = ('original', 'shared', 'protected')


def cases(seed: int, language: dict) -> list:
    """Recover just the purchased contrasts of the public E36A bank schedule."""
    events = trial.load(seed, False)['students']['bank']['log']
    lessons = []
    for k, (key, _) in enumerate(trial.a.schedule(seed)):
        questions = []
        for i, row in enumerate(events[k]['moves']):
            if i % 16 == 0:
                b = trial.a.go.prefix(random.Random(seed*1000 + 2*k + i//16))
            if row[6] >= 0:
                past = [b.move_history[-j] for j in trial.a.go.LAGS]
                questions.append((trial.a.go.raw(b, row[4:6], past), bool(row[6])))
            b.play(row[2])
            b.play(row[3])
        assert len(questions) == events[k]['paid']
        lessons.append(((key, *(language[t] for t in key)), questions))
    return lessons


def actor(arm: str) -> Student:
    return Student() if arm == 'original' else Packed(compress=arm == 'protected')


def timed(arm: str, data: list) -> dict:
    model = actor(arm)
    result = {k:[] for k in ('open','update','seal','full','recall','save','restore')}
    for i, (args, questions) in enumerate(data):
        t = perf_counter_ns()
        lesson = model.begin(*args)
        result['open'].append(perf_counter_ns()-t)
        for x,y in questions:
            t = perf_counter_ns()
            lesson.request(x)
            lesson.settle(y)
            result['update'].append(perf_counter_ns()-t)
        t = perf_counter_ns()
        model.seal()
        dt = perf_counter_ns()-t
        result['seal'].append(dt)
        if (i+1) % 6 == 0:
            result['full'].append(dt)
        t = perf_counter_ns()
        model.recall(data[0][0][0])
        result['recall'].append(perf_counter_ns()-t)
        if arm == 'protected':
            t = perf_counter_ns()
            blob = model.checkpoint()
            result['save'].append(perf_counter_ns()-t)
            t = perf_counter_ns()
            model = restore(blob)
            result['restore'].append(perf_counter_ns()-t)
    return result


def allocation(arm: str, data: list) -> dict:
    """Transient rotation, shadow code, verifier, student objects, optional restart."""
    gc.collect()
    tracemalloc.start()
    try:
        model = actor(arm)
        for args, questions in data:
            lesson = model.begin(*args)
            for x,y in questions:
                lesson.request(x)
                lesson.settle(y)
            model.seal()
            del lesson
            model.recall(data[0][0][0])
        live, peak = tracemalloc.get_traced_memory()
        gc.collect()
        final = tracemalloc.get_traced_memory()[0]
        restart = None
        if arm == 'protected':
            tracemalloc.reset_peak()
            model = restore(model.checkpoint())
            restart = tracemalloc.get_traced_memory()[1]
        return dict(live=live, peak=peak, after_gc=final, restart=restart)
    finally:
        tracemalloc.stop()


def describe(rows: list) -> dict:
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for key in rows[0][arm]:
            times = [v/1.e3 for r in rows for v in r[arm][key]]
            if times:
                out[arm][key] = [len(times), *np.percentile(times,[50,95]).tolist(), np.mean(times)]
        total = [sum(sum(r[arm][key]) for key in ('open','update','seal','recall'))/1.e3 for r in rows]
        out[arm]['book_us'] = [len(total), *np.percentile(total,[50,95]).tolist(), np.mean(total)]
        out[arm]['max_allocated'] = {
            k:max(r['allocation'][arm][k] or 0 for r in rows)
            for k in rows[0]['allocation'][arm]}
    return out


def main() -> None:
    stamp = dict(result=sha256(trial.OUT.read_bytes()).hexdigest(),
                 code=sha256(Path(__file__).read_bytes()).hexdigest())
    d = json.loads(trial.OUT.read_bytes())
    assert d['inputs'] == trial.inputs()
    if OUT.exists():
        obj = json.loads(OUT.read_bytes())
        assert obj['stamp'] == stamp and obj['summary'] == describe(obj['data'])
        print('Timing rows and summary verified.')
        return
    lang = trial.a.language_bank()
    data = []
    for idx, seed in enumerate(trial.a.SEEDS):
        examples = cases(seed, lang)
        if idx == 0:
            for arm in ARMS:
                timed(arm, examples)
        runs = dict(seed=seed, allocation={})
        for i in range(3):
            arm = ARMS[(i+idx) % 3]
            gc.collect()
            runs[arm] = timed(arm, examples)
            runs['allocation'][arm] = allocation(arm, examples)
        data.append(runs)
    summary = describe(data)
    assert summary['original']['update'][0] == d['summary']['a_bank']['paid']
    obj = dict(stamp=stamp, platform=platform.machine(), python=platform.python_version(),
               numpy=np.__version__, constant_patterns=sum(a.nbytes for a in PATTERNS),
               summary=summary, data=data)
    with OUT.open('x') as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
