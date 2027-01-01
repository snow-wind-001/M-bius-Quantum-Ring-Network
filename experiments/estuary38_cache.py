"""Reverify the changed lifecycle on every B action and obtain fresh independent review bits."""
from __future__ import annotations

from contextlib import nullcontext
import json

import numpy as np

from experiments import estuary38_switch as b
from mqr.studies.estuary38_cache import LocalCouncil,require

env,run = b.env,b.run
OUT = env.DATA/'estuary38_cache_games.json'


def inputs() -> dict:
    return {**b.inputs(),**env.lock(('experiments/estuary38_cache.py','analysis/estuary38_cache_plan.md',
             'analysis/results/estuary38_switch.json','mqr/studies/estuary38_cache.py'))}


def trials(seed: int,keys: dict,engine,prior: dict | None) -> dict:
    source = run.load(seed,keys,b.DIR)['council']
    student = LocalCouncil(b.prefix(seed)[0])
    tasks = b.schedule(seed)
    lang = env.lang.load()
    failed = []
    for i in range(6,12):
        key = tasks[i][1]
        student.begin(key)
        start = 2*(i-6)+(i-6)//3
        for j in (start,start+1):
            old = source['games'][j]
            run.game(seed,14+j,tasks[i],old['style'],False,student,lang,None,old)
        row = source['events'][i-6]
        np.testing.assert_allclose(student.mean(),row['proposed'],atol=1.e-9,rtol=0.)
        change = student.seal()
        require(change==row['decision'],'decision changed')
        if change['choice']=='freeze':
            failed.append(i)
        if i%3==2:
            j = start+2
            old = source['games'][j]
            run.game(seed,14+j,tasks[(i-6)//3],old['style'],True,student,lang,None,old)
        for k,item in enumerate(row['recall']):
            expected = source['events'][k-6]['proposed'] if k in failed else item
            np.testing.assert_allclose(student.recall(tasks[k][1]),expected,atol=1.e-9,rtol=0.)
    games = []
    for j,i in enumerate(failed):
        old = prior['games'][j] if prior is not None else None
        games.append(run.game(seed+10000,28+i,tasks[i],(i+seed)%3,True,student,lang,engine,old))
    return dict(games=games,failed=failed,bytes=sum(x.nbytes for x in student.local))


def main() -> None:
    keys = inputs()
    old = json.loads(OUT.read_bytes()) if OUT.exists() else None
    if old:
        require(keys==old['inputs'],'input mismatch')
    ctx = nullcontext() if old else env.SayuriGTPClient(
        *env.discover_sayuri_paths(),board_size=10,threads=1,playouts=1)
    lock = b.inputs()
    with ctx as engine:
        rows = {str(s):trials(s,lock,engine,old['rows'][str(s)] if old else None) for s in b.judge.SEEDS}
    if old is None:
        require(keys==inputs(),'changed source')
        with OUT.open('x') as f:
            json.dump(dict(inputs=keys,rows=rows),f,separators=(',',':'))
    print(sum(len(r['failed']) for r in rows.values()))


if __name__=='__main__':
    main()
