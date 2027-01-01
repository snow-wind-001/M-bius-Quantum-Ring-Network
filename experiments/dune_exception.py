"""E28C. Fixed edge exceptions within otherwise coherent perspective conversions."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

from experiments import dune_study as base
from experiments.dune_island import inputs as upstream
from mqr.studies.dune_forest import ARMS, Forest

SEEDS = range(28301,28333)
PLAN = base.ROOT/'analysis/dune_exception_plan.md'
FILE = base.OUT/'dune_exception.json'


def inputs() -> dict:
    files = (Path(__file__), PLAN, base.ROOT/'mqr/studies/dune_forest.py')
    return dict(upstream(), **{str(p.resolve().relative_to(base.ROOT)):sha256(p.read_bytes()).hexdigest()
                               for p in files})


def schedule(seed: int) -> tuple:
    rows = base.schedule(seed)
    rng = random.Random(910000+seed)
    changed = (rng.sample(range(10,18),1)+rng.sample(range(40,48),1)+rng.sample(range(50,58),2))
    for i in changed:
        h, k = divmod(rows[i].code,8)
        rows[i] = replace(rows[i],code=8*h+(k+rng.randrange(1,8))%8)
    for i,r in enumerate(rows):
        if r.repeat>=0:
            rows[i] = replace(r,code=rows[r.repeat].code)
    return rows,changed


def run(job: tuple) -> tuple:
    seed, arm = job
    rows, exceptions = schedule(seed)
    keys = base.rotated()
    s = Forest(arm)
    ledger, exams = [], []
    digest = sha256()
    start = perf_counter()
    for i, row in enumerate(rows):
        if arm=='late' and not row.stage:
            continue
        s.begin(row.u, row.v, keys[row.text])
        path, spans, margins, events = [s.guess.best], [], [], []
        route, hits = list(s.path), 0
        for g in range(2):
            rng = random.Random(seed*1000+2*i+g)
            b = base.prefix(rng)
            s.open()
            spans.append(s.state.width)
            for p in b.move_history:
                s.push(p)
            events.extend(b.move_history)
            for _ in range(16):
                pair = tuple(base.menu(b, rng, 2))
                a, buy = s.offer(pair)
                b.play(pair[a])
                s.push(pair[a])
                white = base.menu(b,rng,1)[0]
                b.play(white)
                s.push(white)
                y = base.judge(b.move_history[:-2], pair, row.code)
                s.settle(a==y if buy else None)
                if buy:
                    path.append(s.guess.best)
                hits += a==y
                events.extend((*pair,a,int(buy),white,y))
            b.play(100)
            b.play(100)
            assert b.game_over
            margins.append(b.score()['margin_black'])
        digest.update(bytes(events))
        assert s.mask & (1<<row.code)
        s.finish()
        credit, active, pred = s.audit[-1]
        ledger.append(dict(i=i, hits=hits, paid=s.paid, code=row.code, trace=path,
            width=spans,path=route,left=s.mask.bit_count(),margin=margins,credit=list(credit),
            active=active, proposed=pred, after=s.infer(row.u,row.v,keys[row.text]),
            edges=s.count['edge'], hold=path[-1]==row.code, exception=i in exceptions))
        if i%10==9:
            checked = 0
            for j in ledger:
                t = rows[j['i']]
                k = s.shortcuts.get((t.u,t.v),s.maps.get(t.u,{}).get(t.v))
                assert k is None or k==t.code%8
                h = s._key(keys[t.text])
                assert h is None or h==t.code//8
                if j['left']==1:
                    assert s.infer(t.u,t.v,keys[t.text])==t.code
                    checked += 1
            exams.append(dict(checks=checked, payload=s.payload(), weights=s.weights.tolist(),
                old=[s.infer(t.u,t.v,keys[t.text]) for t in rows[:10]],
                altered=[s.infer(t.u,t.v,keys[t.held]) for t in rows[:10]],
                never=[s.infer(t.u,t.v,keys[t.text]) for t in rows if t.repeat<0]))
    return seed,arm,dict(ledger=ledger, exams=exams,count=dict(s.count),digest=digest.hexdigest(),
                         drift=s.memory.drift,step=s.memory.path,elapsed=perf_counter()-start)


def main() -> None:
    h = inputs()
    base.rotated()
    grid = base.paper(2810000)
    cases = {seed: {} for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,arm,row in pool.map(run,[(s, a) for s in SEEDS for a in ARMS]):
            cases[seed][arm] = row
            if arm==ARMS[-1]:
                print(seed,flush=True)
    assert inputs()==h
    FILE.write_text(json.dumps(dict(inputs=h,scores=grid.tolist(),rows=cases),
                               allow_nan=False,separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
