"""Learning preferences over 10x10 Go histories. Each score and offer precedes any feedback."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from experiments.keel_play import menu
from experiments.shore_go import prefix
from experiments.loom_encode import load, META, scaled
from mqr.studies.loom_filter import Learner, MODES, OrthogonalDelay, unit
from mqr.studies.loom_words import BOARD, CARDS, LAGS, TIME
from mqr.studies.tidal_words import ROOT, OUT

SEEDS = tuple(range(32101,32133))
FILE = OUT/'loom_study.json'
STATS = OUT/'loom_meta.json'
FEATURE = {}
WHITE = None
EXAM = None
COORDS = np.array([divmod(p,10) for p in range(100)],float)
DIST = np.linalg.norm(COORDS[:,None]-COORDS,axis=2)
NEAR = [tuple(np.flatnonzero(row<=2.25)) for row in DIST]


def lock() -> dict:
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in (
        Path(__file__).resolve(), META, ROOT/'analysis/loom_algorithm.md',
        ROOT/'mqr/studies/loom_filter.py',ROOT/'mqr/go.py',
        ROOT/'experiments/shore_go.py',ROOT/'experiments/keel_play.py')}


def grams() -> dict:
    vec = load()
    words = [w.lower().replace(' ','') for w in CARDS]
    vocab = sorted(set(t for w in words for t in [*w,*[w[i:i+2] for i in range(len(w)-1)]]))
    letters = scaled(np.array([[w.count(t) for t in vocab] for w in words],float))
    return dict(semantic=vec@vec.T,letters=letters@letters.T)


def schedule(seed: int, world: str) -> list:
    """Opaque phrases, no semantic labels. The sign of each preference is independently drawn."""
    r = random.Random(seed)
    g = np.random.default_rng(seed+120020)
    axes = [[unit(row+.65*unit(g.normal(size=6))) for row in np.eye(6)] for _ in range(2)]
    text = [r.sample([CARDS.index(s) for s in pool],6) for pool in BOARD+TIME]
    a, b = (r.sample(range(6),6) for _ in range(2))
    full = []
    seen = []
    for k, delta in enumerate(r.sample(range(6),6)):
        for i in r.sample(range(6),6):
            u, v = a[i],b[(i+delta)%6]
            key = (text[u][k],text[v+6][k])
            parts = []
            for j,index in enumerate((u,v)):
                alt = unit(g.normal(size=6))
                signed = r.choice((-1,1))*axes[j][index]+.12*unit(g.normal(size=6))
                parts.append(alt if world=='unrelated' else signed)
            full.append((key,unit(np.concatenate(parts)),False,(u,v)))
            seen.append(full[-1])
        previous = r.choice(seen[:-1])
        full.append((*previous[:2],True,previous[-1]))
    return full


def raw(board, moves: list, last: list) -> np.ndarray:
    """The same two blocks of six numerical channels for each candidate. No paid labels."""
    def vector(p):
        stones, _, libs = board._simulate_stone(p)
        n = len(board._group_and_liberties(stones,p)[0])
        r,c = divmod(p,10)
        return (np.log1p(libs),np.log1p(n),min(r,c,9-r,9-c),
                sum(board.board[k]<0 for k in board._neighbors(p)),
                sum(board.board[k]>0 for k in NEAR[p]),np.hypot(r-4.5,c-4.5))
    p,q = moves
    return np.concatenate((np.subtract(vector(q),vector(p)),DIST[q,last]-DIST[p,last]))


def panel(seed: int, size: int) -> np.ndarray:
    """A separate public normalization deck or scoring-only deck, one choice per game."""
    r = random.Random(seed)
    values = []
    for j in range(size):
        b = prefix(r)
        for _ in range(2*(j%16)):
            b.play(menu(b,r,1)[0])
        pair = menu(b,r,2)
        values.append(raw(b,pair,[b.move_history[-i] for i in LAGS]))
    return np.stack(values)


def build() -> tuple:
    deck = panel(320020,2048)
    matrix = np.zeros((12,12))
    for offset in (0,6):
        sl = slice(offset,offset+6)
        x = deck[:,sl]
        vals, vec = np.linalg.eigh(x.T@x/len(deck))
        matrix[sl,sl] = (vec/np.sqrt(vals+1.e-5))@vec.T
    return matrix, panel(320021,1024)@matrix


def init(features, white, exam):
    global FEATURE, WHITE, EXAM
    FEATURE, WHITE, EXAM = features, white, exam


def one_game(r: random.Random, s: Learner, key: tuple, task: np.ndarray, selected: set,
             offset: int, states: list, times: list) -> dict:
    board = prefix(r)
    memory = OrthogonalDelay(s.mode=='queue')
    for p in board.move_history:
        memory.push(p)
    log = []
    for t in range(16):
        pair = menu(board,r,2)
        start = perf_counter()
        last = memory.query(LAGS)
        assert last==[board.move_history[-k] for k in LAGS]
        x = raw(board,pair,last) @ WHITE
        choice, ask, margin = s.propose(key,x,offset+t in selected)
        times[0] += perf_counter()-start
        board.play(pair[choice])
        white = menu(board,r,1)[0]
        board.play(white)
        memory.push(pair[choice])
        memory.push(white)
        # The teacher can score every decision for auditing. An unpaid verdict is never sent.
        hit = choice == int(x @ task > 0.)
        start = perf_counter()
        step = s.settle(hit if ask else None)
        times[1] += perf_counter()-start
        if ask:
            states.append(s.w.copy())
        log.append([*pair,choice,white,int(ask),int(hit),round(step,7)])
    board.play(100)
    board.play(100)
    assert board.game_over
    return dict(pre=board.move_history[:32],steps=log)


def play(seed: int, world: str, mode: str, quota: list, make=Learner) -> dict:
    start = perf_counter()
    s = make(mode,FEATURE['letters' if mode=='letters' else 'semantic'])
    history = []
    times = [0.,0.]
    previous = {}
    for j,(key,target,review,_) in enumerate(schedule(seed,world)):
        opened = s.listen(key)
        assert opened != review
        if review:
            assert np.array_equal(previous[key],s.w)
        selected = set()
        if mode=='matched' and not review:
            selected = set(random.Random(seed*100+j).sample(range(32),quota[j]))
        states = [s.w.copy()]
        games = [one_game(random.Random(seed*1000+2*j+i),s,key,target,selected,i*16,states,times)
                 for i in range(2)]
        assert len(states)==1+len([e for g in games for e in g['steps'] if e[4]])
        if mode=='matched':
            assert len(states)==1+quota[j]
        if not review:
            previous[key] = s.w.copy()
        assert all(np.array_equal(w,s.saved[k]) for k,w in previous.items() if k!=key)
        # Only the logger sees EXAM. It cannot alter acquisition, publication or the next prior.
        goal = EXAM@target>0
        correct = ((EXAM@np.stack(states).T>0)==goal[:,None]).sum(0)
        cut = int(((EXAM[:,:6] @ s.w[:6]>0)==goal).sum())
        history.append(dict(rounds=games,curve=correct.tolist(),cut=cut,w=s.w.tolist()))
    assert s.paid == sum(len(t['curve'])-1 for t in history)
    return dict(lessons=history,seconds=[*times,perf_counter()-start])


def run(seed: int) -> dict:
    result = {}
    for world in ('related','unrelated'):
        result[world] = {}
        quota = []
        for mode in MODES:
            row = play(seed,world,mode,quota)
            if mode=='transfer':
                quota = [len(x['curve'])-1 for x in row['lessons']]
            elif mode=='queue':
                assert row['lessons'] == result[world]['transfer']['lessons']
            result[world][mode] = row
    return result


def save(path: Path, data: dict) -> None:
    if path.exists():
        old = json.loads(path.read_bytes())
        for result in (data,old):
            for row in result['people']:
                for experiment in row.values():
                    for group in experiment.values():
                        group.pop('seconds',None)
        assert data == old
    else:
        path.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')


def main() -> None:
    start = perf_counter()
    objects = (grams(),*build())
    people = []
    with ProcessPoolExecutor(max_workers=3, initializer=init, initargs=objects) as workers:
        for i,record in enumerate(workers.map(run,SEEDS)):
            people.append(record)
            if i%4==3:
                print(i+1,round(perf_counter()-start,2))
    save(FILE,dict(inputs=lock(),people=people))


if __name__=='__main__':
    main()
