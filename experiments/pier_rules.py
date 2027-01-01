"""Run the E35 classroom on public Go rules. No human journal can be read by this module."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random

from experiments.pier_trial import lock as base_lock, q
from experiments.prism_classroom import Live
from mqr.go import GoBoard
from mqr.studies.pier_live import Tutor
from mqr.studies.prism_words import HISTORY, TACTIC, DECK

SEEDS = tuple(range(35301,35317))
TESTS = 32
LAGS = (1,2,4,8,16,32)
OUT = q.OUT/'pier_rules.json'


def lock() -> dict:
    return base_lock('experiments/pier_rules.py','analysis/pier_rules_plan.md',
                     'mqr/studies/pier_live.py','experiments/fjord_live.py',
                     'experiments/prism_classroom.py','experiments/loom_classroom.py',
                     'mqr/sayuri.py')


def curriculum(seed: int) -> list:
    rng = random.Random(seed+350012)
    actions = rng.sample([0,1,3],3)
    times = rng.sample([0,2,4,5],4)
    counts = Counter()
    rows = []
    for off in rng.sample(range(3),3):
        for j in rng.sample(range(4),4):
            i,k = actions[(j+off)%3],times[j]
            words = [TACTIC[i][counts[i]],HISTORY[k][counts[k+6]]]
            counts[i] += 1
            counts[k+6] += 1
            rows.append((words,i,k,rng.choice([-1,1]),rng.choice([-1,1])))
    assert len({tuple(r[1:3]) for r in rows})==12
    assert len({word for row in rows for word in row[0]})==24
    return rows


def verdict(view: dict, i: int, k: int, s: int, t: int) -> bool:
    """Reconstruct the board using only a visible question and the teacher's lesson."""
    b = GoBoard(10)
    for point in view['history']:
        b.play(point)
    assert b.board==view['board'] and b.to_play==1
    rr,cc = divmod(view['history'][-LAGS[k]],10)

    def order(point: int) -> tuple:
        assert b.is_legal(point)
        stones,_,lib = b._simulate_stone(point)
        count = len(b._group_and_liberties(stones,point)[0])
        enemy = sum(b.board[p]<0 for p in b._neighbors(point))
        x,y = divmod(point,10)
        return s*{0:lib,1:count,3:enemy}[i],t*((x-rr)**2+(y-cc)**2)
    a,d = view['probe']
    return order(d)>order(a)


class Teacher(Live):
    """Use exactly the frozen language cache and a fresh, external CPU Go opponent."""
    def encode(self, r: int, text: str) -> list:
        assert text in DECK
        return super().encode(r,text)


def session(seed: int) -> list:
    tutor = Tutor(seed,'aim',TESTS)
    teacher = Teacher('cpu')
    log = []

    def send(op,**fields):
        event = dict(op=op,**fields)
        tutor.apply(event,teacher)
        log.append({k:v for k,v in event.items() if not k.endswith('_ns')})
    try:
        for words,*truth in curriculum(seed):
            send('begin',text=words)
            for _ in range(32):
                send('ask')
                if tutor.question is not None:
                    send('mark',correct=verdict(tutor.view()['last'],*truth))
            send('seal')
            for _ in range(TESTS):
                send('test')
                send('mark',correct=verdict(tutor.view()['last'],*truth))
            send('finish')
    finally:
        teacher.close()
    assert tutor.closed==12
    return log


def collect() -> None:
    """Check completed immutable per-person files before resuming a collection."""
    directory = OUT.with_suffix('')
    directory.mkdir(exist_ok=True)
    hashes = lock()
    missing = []
    for seed in SEEDS:
        path = directory/f'{seed}.json'
        if path.exists():
            assert json.loads(path.read_text())['inputs']==hashes
        else:
            missing.append(seed)
    if missing:
        with ProcessPoolExecutor(max_workers=2) as pool:
            for seed,log in zip(missing,pool.map(session,missing),strict=True):
                assert hashes==lock()
                path = directory/f'{seed}.json'
                with path.open('x') as f:
                    json.dump(dict(inputs=hashes,seed=seed,events=log),f,ensure_ascii=False,
                              allow_nan=False,separators=(',',':'))
                print(seed,len(log),flush=True)
    digests = {f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(directory.glob('*.json'))}
    record = dict(inputs=hashes,files=digests,students=list(SEEDS),tests=TESTS)
    if OUT.exists():
        assert json.loads(OUT.read_text())==record
    else:
        with OUT.open('x') as f:
            json.dump(record,f,indent=2)


if __name__=='__main__':
    collect()
