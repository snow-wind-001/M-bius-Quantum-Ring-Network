"""Exhaust remaining pairs under clean calibration versus dispersed exceptions."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random

from experiments import dune_exception as prior
from mqr.studies.dune_forest import Forest

base = prior.base
PLAN = base.ROOT/'analysis/dune_all_plan.md'
FILE = base.OUT/'dune_all.json'
SEEDS = range(28401,28433)
ARMS = ('forest','late','separate','exact','late_exact')
WORLD = ('clean','dispersed')


def inputs() -> dict:
    paths = (Path(__file__),PLAN)
    return dict(prior.inputs(), **{str(p.resolve().relative_to(base.ROOT)):sha256(p.read_bytes()).hexdigest()
                                   for p in paths})


def schedule(seed: int, world: str) -> tuple:
    # Recover only teacher-side coordinate frames, verifying them against every coherent pair.
    r = random.Random(2800000+seed)
    names = r.sample(base.NAMES,18)
    frames = {t:r.randrange(8) for t in names}
    common = set(names[:12])
    rows = base.schedule(seed)
    keys = {}
    for t in rows:
        keys[t.code//8] = t.text,t.held
        if t.u in common:
            assert base.relative(frames[t.u],frames[t.v]) == t.code%8
    rng = random.Random(2840000+seed)
    known = {frozenset([t.u,t.v]) for t in rows}
    remaining = [edge for group in (names[:12],names[12:]) for edge in combinations(group,2)
                 if frozenset(edge) not in known]
    assert len(remaining)==31
    rng.shuffle(remaining)
    for u,v in remaining:
        if rng.getrandbits(1):
            u,v = v,u
        k = base.relative(frames[u],frames[v]) if u in common else rng.randrange(8)
        h = rng.randrange(4)
        rows.append(base.Lesson(u,v,*keys[h],8*h+k,6))
    pool = [i for i,t in enumerate(rows) if t.repeat<0 and t.u in common]
    assert len(pool)==66 and len(set(frozenset((t.u,t.v)) for t in rows))==81
    if world=='clean':
        rows[:60], changed = prior.schedule(seed)
    else:
        changed = rng.sample(pool,4)
        for i in changed:
            h,k = divmod(rows[i].code,8)
            rows[i] = replace(rows[i],code=8*h+(k+rng.randrange(1,8))%8)
        for i,t in enumerate(rows):
            if t.repeat>=0:
                rows[i] = replace(t,code=rows[t.repeat].code)
    return rows,changed,common


def run(job: tuple) -> tuple:
    seed,world,arm = job
    rows,changed,connected = schedule(seed,world)
    keys = base.rotated()
    s = Forest('exact' if arm=='late_exact' else arm)
    log, held = [], []
    digest = sha256()
    snapshots = []
    for i,t in enumerate(rows):
        if arm.startswith('late') and i<10:
            continue
        s.begin(t.u,t.v,keys[t.text])
        path, hits, events = [s.guess.best],0,[]
        for g in range(2):
            rng = random.Random(seed*1000+2*i+g)
            b = base.prefix(rng)
            s.open()
            for p in b.move_history:
                s.push(p)
            events.extend(b.move_history)
            for _ in range(16):
                pair = tuple(base.menu(b,rng,2))
                a,buy = s.offer(pair)
                b.play(pair[a])
                s.push(pair[a])
                white = base.menu(b,rng,1)[0]
                b.play(white)
                s.push(white)
                y = base.judge(b.move_history[:-2],pair,t.code)
                ok = y==a
                hits += ok
                s.settle(ok if buy else None)
                if buy:
                    path.append(s.guess.best)
                events.extend((*pair,a,int(buy),white,y))
            b.play(100)
            b.play(100)
            assert b.game_over
        digest.update(bytes(events))
        assert s.mask & (1<<t.code)
        s.finish()
        if s.mask.bit_count()==1:
            held.append(t)
        log.append(dict(i=i,code=t.code,paid=s.paid,hits=hits,trace=path,left=s.mask.bit_count(),
            repeat=t.repeat>=0,exception=i in changed,independent=t.u not in connected,
            active=s.audit[-1][1],proposed=s.audit[-1][2],after=s.infer(t.u,t.v,keys[t.text])))
        if i%10==9 or i==90:
            assert all(s.infer(c.u,c.v,keys[c.text])==c.code for c in held)
            snapshots.append(dict(i=i,checks=len(held),paid=s.count['paid'],memory=s.payload(),
                conflict=s.count['conflict'],held=[s.infer(c.u,c.v,keys[c.held]) for c in rows[:10]]))
    assert len(log) in (81,91) and s.memory.drift<1e-8
    return seed,world,arm,dict(ledger=log,snapshots=snapshots,drift=s.memory.drift,digest=digest.hexdigest())


def main() -> None:
    old = json.loads(FILE.read_text()) if FILE.exists() else None
    h = inputs()
    base.rotated()
    grid = base.paper(2814000)
    data = {s:{w:{} for w in WORLD} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,w,a,v in pool.map(run, [(s,w,a) for s in SEEDS for w in WORLD for a in ARMS]):
            data[s][w][a] = v
            if old:
                assert old['rows'][str(s)][w][a]==v
            if a==ARMS[-1] and w==WORLD[-1]:
                print(s,flush=True)
    assert h==inputs()
    if old:
        assert grid.tolist()==old['scores'] and h==old['inputs']
        print('complete replay')
    else:
        FILE.write_text(json.dumps(dict(inputs=h,scores=grid.tolist(),rows=data),
                                   allow_nan=False,separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
