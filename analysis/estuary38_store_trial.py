"""Supplementary single-command restarts and shadow-allocation checks using public E37 data."""
from __future__ import annotations

from collections import defaultdict
import gc
import json
from pathlib import Path
import tempfile
from time import perf_counter_ns as clock
import tracemalloc

import numpy as np

from analysis import estuary38_store_replay as trial
from experiments import estuary38_store as cli
from mqr.studies.berth_student import Field
from mqr.studies.estuary38_store import StoredField, check, read, loads, dumps
from mqr.studies.harbor_engine import proposal

OUT = trial.OUT.with_name('estuary38_store_trial.json')
SEED = 37101


def allocation(callback) -> int:
    gc.collect()
    tracemalloc.start()
    try:
        callback()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def measure_shadow(seed: int, mode: str, book: dict, expected: dict) -> dict:
    """Trace allocations at the sixth close, holding the external stream fixed."""
    normal, retiring = Field(mode,seed), StoredField(mode,seed)
    def both():
        return (normal,retiring)
    tasks = trial.ENV.curriculum(seed)
    games = [g for g in book['games'] if not g['review']]
    for i, (_,key,_) in enumerate(tasks[:6]):
        for model in both():
            model.begin(key)
        for g in games[i*3:i*3+3]:
            for t,event in zip(trial.ENV.TIMES,g['events'],strict=True):
                if event['buy']:
                    x,_ = cli.observe(key,g['history'][:t],event['points'])
                    for model in both():
                        model.learn(x,event['ranks'])
        if i<5:
            for model in both():
                model.seal()
    pre = [s.measure() for s in both()]
    normal_bytes,arch_bytes = [allocation(m.seal) for m in both()]
    check(retiring.archive.last==expected['packed'][0],'Different archival decision')
    trial.same(normal.archive.constraints(),retiring.archive.constraints())
    closed = dumps(retiring)
    return dict(seed=seed, before=pre, reference_extra=normal_bytes, candidate_extra=arch_bytes,
                encode_extra=allocation(lambda:dumps(retiring)),
                decode_extra=allocation(lambda:loads(closed)))


def run(mode: str, book: dict, path: Path) -> dict:
    """Reload before every CLI command. Teacher labels are requested only after committed decisions."""
    rev = 0
    times = defaultdict(list)
    stats = dict(seed=SEED, policy=mode, commands=0, requests=0, after=0, after_nonzero=0,
                 actions=0, reviews=0, archived_reviews=0, paid=0, max_file=0, max_two=0,
                 traced={}, saved=[], close=None)

    def command(op: str, trace: bool = False, **kwargs) -> dict:
        nonlocal rev
        args = dict(at=rev) if op in cli.MUTATIONS else {}
        before = path.stat().st_size if path.exists() else 0
        if trace:
            tracemalloc.start()
        tic = clock()
        try:
            out = cli.transact(path,op,**args,**kwargs)
            elapsed = clock()-tic
            if trace:
                stats['traced'][op] = tracemalloc.get_traced_memory()[1]
            else:
                times[op].append(elapsed)
        finally:
            if trace:
                tracemalloc.stop()
        if op in cli.MUTATIONS:
            rev += 1
        check(out['revision']==rev,'Unexpected revision')
        after = path.stat().st_size
        stats['max_file'] = max(stats['max_file'],after)
        if op in cli.MUTATIONS:
            stats['max_two'] = max(stats['max_two'],before+after)
        stats['commands'] += 1
        return out

    model = Field(mode)
    command('init',mode=mode)
    tasks = trial.ENV.curriculum(SEED)
    n = 0
    for index,(_,key,_) in enumerate(tasks):
        model.begin(key)
        command('start',time=key[0],space=key[1])
        for _ in range(3):
            g = book['games'][n]
            check(not g['review'],'Bad game order')
            for i,(t,ev) in enumerate(zip(trial.ENV.TIMES,g['events'],strict=True)):
                available = (n+i)%2==0
                obs = dict(history=g['history'][:t],points=ev['points'])
                x,pts = cli.observe(key,**obs)
                chosen,margin = proposal(x,model.w,pts)
                score = model.value(x) if available else None
                answer = command('ask',**obs,observe_only=not available,
                                 trace=index==5 and 'ask' not in stats['traced'])
                check(answer['action']==pts[chosen]==g['history'][t] and answer['margin']==margin
                      and answer['gain']==score and answer['request']==ev['buy'],'Divergent issue')
                stats['actions'] += 1
                if answer['request']:
                    stats['requests'] += 1
                    pending = command('status')['pending']
                    check(pending['ticket']==answer['ticket'] and pending['history']==obs['history']
                          and pending['points']==pts,'Ticket lost')
                    ranks = ev['ranks']
                    update = command('grade',ticket=pending['ticket'],ranks=ranks,
                                     trace='grade' not in stats['traced'])
                    check(update['size']==model.learn(x,ranks)[0],'Changed update')
                    stats['paid'] += 1
                    if index>=6:
                        stats['after'] += 1
                        stats['after_nonzero'] += int(update['size']>0.)
                    restored,note = loads(read(path))
                    check(not note['pending'],'Ticket not consumed')
                    trial.compare_models(model,restored)
            n += 1
        event = command('seal',trace=index==5)
        check(event['protected']==model.seal(),'Changed retention count')
        if index==5:
            stats['close'] = event['retirement']['reason']
        restored,note = loads(read(path))
        check(restored.current is None and not note['pending'],'Unsealed')
        trial.compare_models(model,restored)
        trial.same(model.archive.constraints(),restored.archive.constraints())
        stats['saved'].append(path.stat().st_size)
        if index%3==2:
            g = book['games'][n]
            check(g['review'],'Missing revisit')
            old = tasks[index//3][1]
            for t,ev in zip(trial.ENV.TIMES,g['events'],strict=True):
                audit = command('recall',time=old[0],space=old[1],
                                history=g['history'][:t],points=ev['points'])
                check(audit['action']==g['history'][t] and abs(audit['margin']-ev['margin'])<1.e-8,
                      'Revisit changed')
                stats['reviews'] += 1
                stats['archived_reviews'] += int(audit['from_archive'])
            n += 1
    check(n==30 and stats['paid']==book['updates'],'Wrong course totals')
    stats['ms'] = {k:[len(v), *np.percentile(np.asarray(v)/1.e6,[50,95]).tolist()]
                   for k,v in times.items()}
    return stats


def main() -> None:
    result = json.loads(trial.OUT.read_bytes())
    check(result['inputs']==trial.manifest(),'Invalid primary result')
    lock = dict(trial=trial.digest(Path(__file__)),main=trial.digest(trial.OUT),
                plan=trial.digest(trial.ROOT/'analysis/estuary38_store_trial_plan.md'),
                cli=cli.contract())
    if OUT.exists():
        check(json.loads(OUT.read_bytes())['inputs']==lock,'Unexpected diagnostics')
        print('Local diagnostics metadata verified')
        return
    actors = []
    with tempfile.TemporaryDirectory(prefix='estuary38_store_') as folder:
        for arm in ('keep','reset'):
            row = run(arm,trial.teaching(SEED)[arm],Path(folder)/arm)
            actors.append(row)
            print(row,flush=True)
    shadow = defaultdict(list)
    for idx,seed in enumerate(trial.ENV.SEEDS):
        books = trial.teaching(seed)
        for mode,book in books.items():
            row = measure_shadow(seed,mode,book,result['rows'][mode][idx])
            shadow[mode].append(row)
        print(seed,flush=True)
    trial.save(OUT,dict(inputs=lock,actors=actors,shadow=shadow))


if __name__ == '__main__':
    main()
