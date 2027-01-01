"""E25. Unannounced switches with conditional re-learning in real Go trajectories."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.lagoon_study import Task, OUT, ROOT, game
from mqr.studies.lagoon_agent import BANDS, Student, embeddings
from mqr.studies.lagoon_guard import StudentWithGuard
from mqr.studies.lagoon_loop import TABLE as OLD, TEXTS as ORIGINAL
from mqr.studies.shoal_agent import Revisable
from mqr.studies.shoal_loop import TABLE, TEXTS, load

PLAN = ROOT / 'analysis/shoal_plan.md'
SEEDS = tuple(range(25101, 25133))
ARMS = ('edit','local','table','queue','locked','cold','late','legacy','ridge','nearest')
FILES = [PLAN, OLD, TABLE, Path(__file__), ROOT / 'mqr/studies/shoal_agent.py',
         ROOT / 'experiments/lagoon_study.py', ROOT / 'mqr/studies/lagoon_agent.py',
         ROOT / 'mqr/studies/lagoon_guard.py', ROOT / 'mqr/studies/shore_go.py']


@dataclass(frozen=True)
class Course:
    task: Task
    stage: int
    kind: str
    domain: int
    source: int = -1


def schedule(seed: int) -> tuple[list[Course], dict[str, list[Task]]]:
    """Private teacher. Each role has an independent address map in each theme family."""
    rng = random.Random(712903 * seed)
    classes = [tuple(tuple(s[2:]) for s in ORIGINAL), TEXTS[8:]]
    maps = [[rng.sample(range(b, b+8), 8) for b in BANDS] for _ in classes]
    used = [set(),set()]
    phase = []
    for topics in classes:
        variants = [[], [], []]
        for group in topics:
            held = [rng.choice(range(0,8,2)), rng.choice(range(1,8,2))]
            rest = sorted(set(range(8)) - set(held))
            for role in variants:
                role.append(rng.sample(rest,6) + rng.sample(held,2))
        phase.append(variants)

    def wave(d: int, w: int, extra: bool = False) -> list[Task]:
        while True:
            ids = list(zip(*(rng.sample(range(8), 8) for _ in range(3))))
            if not used[d].intersection(ids):
                used[d].update(ids)
                break
        result = []
        for group in ids:
            indices = tuple(w if extra else phase[d][k][topic][w] for k,topic in enumerate(group))
            source = TEXTS[:8] if extra else classes[d]
            words = tuple(source[t][j] for t,j in zip(group,indices))
            lags = tuple(maps[d][k][topic] for k, topic in enumerate(group))
            result.append(Task(words, lags, indices, False))
        return result

    lessons, previous = [], []
    for stage in range(6):
        d = stage % 2
        altered = set(rng.sample(range(16),4))
        block = []
        base = 2 * (stage // 2)
        for i, t in enumerate(wave(d,base) + wave(d,base+1)):
            origin = len(lessons)
            block.append(Course(t, stage+1, 'change' if i in altered else 'same', d, origin))
            if i in altered:
                k = rng.randrange(3)
                b = BANDS[k]
                q = list(t.lags)
                q[k] = rng.choice([j for j in range(b,b+8) if j!=q[k]])
                t = replace(t, lags=tuple(q), exception=True)
            lessons.append(Course(t, stage, 'exception' if i in altered else 'regular', d))
        if previous:
            picks = [p for kind in ('same','change') for p in rng.sample(
                [q for q in previous if q.kind==kind],2)]
            rng.shuffle(picks)
            lessons.extend(picks)
        previous = block
    panels = dict(A=wave(0,6)+wave(0,7), B=wave(1,6)+wave(1,7),
                  new_A=[t for j in range(8) for t in wave(0,j,True)])
    return lessons, panels


@lru_cache(maxsize=1)
def bank() -> dict:
    return {**embeddings(), **load()}


def matrix(items: list[Task]) -> np.ndarray:
    return np.stack([[bank()[x] for x in t.text] for t in items])


def create(mode: str) -> Student:
    if mode in ('legacy','ridge'):
        return StudentWithGuard('semantic' if mode == 'legacy' else mode)
    return Student('nearest') if mode == 'nearest' else Revisable(mode)


def evaluate(seed: int, mode: str, record: bool = False) -> dict:
    """The student only sees continuous keys and menus at their proper times."""
    rows, panels = schedule(seed)
    student = create(mode)
    X = matrix([c.task for c in rows])
    exam = {k:(matrix(test),np.array([t.lags for t in test])) for k,test in panels.items()}
    ledger, blind = [], []
    active = {}
    digest = sha256()
    first = 8 if mode == 'late' else 0
    start = perf_counter()
    totals = []
    for i in range(first, len(rows)):
        c = rows[i]
        t = c.task
        if c.kind == 'change':
            active.pop(c.source, None)
        student.begin(X[i])
        observed = [student.q == t.lags]
        initial = list(student.q)
        edits = student.meter['edit']
        hit = 0
        margins, logs = [], []
        for g in range(3):
            log, correct, curve = game(student,t,seed*500+i*3+g)
            observed.extend(curve)
            hit += correct
            margins.append(log['margin'])
            digest.update(json.dumps(log,separators=(',',':')).encode())
            if record:
                logs.append(log)
        student.finish()
        ok = int(student.q == t.lags)
        curve = ''.join('1' if v else '0' for v in observed)
        assert len(curve) == student.n + 1
        item = dict(i=i, stage=c.stage, domain=c.domain, kind=c.kind, source=c.source,
                    paid=student.n, hit=hit, curve=curve, final=ok, approved=int(student.accepted),
                    first=curve.find('1') if '1' in curve else 49,
                    stay=curve.rfind('0')+1 if curve.endswith('1') and ok else 49,
                    start=initial, final_q=list(student.q), target=list(t.lags),
                    edit=student.meter['edit']-edits, margin=margins, loss=0, retained=ok)
        if record:
            item['games'] = logs
        ledger.append(item)
        active[i] = item
        # After a revision the retired convention is no longer part of the valid old set.
        # Revisit predictions themselves are separately scored, including unchanged items.
        valid = list(active)
        pred = student.stored(X[valid])
        for key, guess in zip(valid, pred):
            old = active[key]
            old['retained'] = int(old['target']==guess.tolist())
            old['loss'] = max(old['loss'], old['final']-old['retained'])
        if i+1 == len(rows) or rows[i+1].stage != c.stage:
            blind.append({name:[''.join('1' if b else '0' for b in part)
                                      for part in (student.stored(x) == truth)]
                          for name,(x,truth) in exam.items()})
            totals.append(student.size())
    return dict(ledger=ledger, blind=blind, cost=dict(student.meter), digest=digest.hexdigest(),
                memory=totals, elapsed=perf_counter()-start,
                path=sum(x.path for x in student.channels),
                drift=max(getattr(x,'drift',0.) for x in student.channels))


def task(args: tuple[int,str]) -> tuple:
    seed, arm = args
    row = evaluate(seed, arm, seed == SEEDS[0] and arm=='edit')
    return seed, arm, row


def hashes() -> dict:
    return {str(p.resolve().relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in FILES}


def main() -> None:
    before = hashes()
    bank()
    rows = {n:{} for n in SEEDS}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for seed, arm, row in pool.map(task, [(s,m) for s in SEEDS for m in ARMS]):
            rows[seed][arm] = row
            if len(rows[seed])==len(ARMS):
                print(seed, sum(x['paid'] for x in rows[seed]['edit']['ledger']), flush=True)
    if hashes() != before:
        raise RuntimeError('Inputs changed during acquisition')
    (OUT/'shoal_study.json').write_text(json.dumps(dict(inputs=before, rows=rows),
                allow_nan=False, separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
