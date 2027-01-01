"""Replay only the public E35C automated sessions and check decisions and all billed questions."""
from __future__ import annotations

from hashlib import sha256
import json
from itertools import product

import numpy as np

from analysis.loom_score import interval
from experiments import pier_rules as c
from mqr.go import GoBoard

SIGNS = np.array(list(product((-1,1),repeat=2)))
OUT = c.OUT.with_name('pier_rules_score.json')


def measurements(view: dict, board_axis: int, history_axis: int) -> np.ndarray:
    """Independent direct differences for two displayed intersections and a lag."""
    r,u = divmod(view['history'][-(1<<history_axis)],10)
    current = view['board']
    def read(pt):
        b = GoBoard.from_stones(size=10,black=[p for p,v in enumerate(current) if v==1],
                                white=[p for p,v in enumerate(current) if v==-1])
        b.play(pt)
        group,free = b._group_and_liberties(b.board,pt)
        i,j = divmod(pt,10)
        h = (len(free),len(group),min(i,j,9-i,9-j),sum(current[p]==-1 for p in b._neighbors(pt)),
             sum(v==1 and (p//10-i)**2+(p%10-j)**2<=5 for p,v in enumerate(current)),
             (2*i-9)**2+(2*j-9)**2)
        return np.array([h[board_axis],(i-r)**2+(j-u)**2])
    left,right = view['probe']
    return read(right)-read(left)


def answers(pair: np.ndarray) -> np.ndarray:
    """[4] predicted choices under the four possible preference sign pairs."""
    j = int(pair[0]==0)
    return SIGNS[:,j]*pair[j]>0


def replay(seed: int) -> list:
    path = c.OUT.with_suffix('')/f'{seed}.json'
    image = json.loads(path.read_text())
    assert image['seed']==seed and image['inputs']==c.lock()
    tutor = c.Tutor(seed,'aim',c.TESTS)
    lessons = c.curriculum(seed)
    channels = c.q.b.lang.load()
    rows = []
    test = False
    for event in image['events']:
        op = event['op']
        if op=='mark':
            visible = tutor.view()['last']
            x = measurements(visible,i,k)
            agree = x[0]*s>0 if x[0] else x[1]*t>0
            assert event['correct']==agree
            preds = answers(measurements(visible,m,n))
            if test:
                tied = errs==errs.min()
                small = preds[tied].mean()>.5
                hits += np.array([*estimates,small])==agree
                ties += int(x[0]==0)
                ntests += 1
            else:
                errs += preds!=agree
        tutor.apply(event)
        if op=='begin':
            words,i,k,s,t = lessons[len(rows)]
            assert event['text']==words
            m,n = (channels[c.DECK.index(w)] for w in words)
            assert (m,n)==tuple(tutor.channels[j,w] for j,w in enumerate(words))
            host = event['arm']
            errs = np.zeros(4,int)
            test = False
        elif op=='seal':
            assert tutor.games==2 and tutor.trained==32 and tutor.answered>=4
            assert event['storage']==[9*(len(rows)+1)]*2
            check = [a.memory.rows.copy() for a in tutor.pair]
            test,ntests,ties = True,0,0
            hits = np.zeros(3,int)
        elif op=='test':
            estimates = event['exam']['predictions']
        elif op=='finish':
            assert ntests==c.TESTS and tutor.scored==c.TESTS
            for a,saved in zip(tutor.pair,check,strict=True):
                np.testing.assert_array_equal(a.memory.rows,saved)
            rows.append(dict(host=host,paid=tutor.answered,hits=hits.tolist(),ties=ties,
                             missed=int(m!=i or n!=k)))
    assert len(rows)==tutor.closed==12
    return rows


def evaluate(rows: list) -> dict:
    host = np.array([[r['host'] for r in p] for p in rows])
    costs = np.array([[r['paid'] for r in p] for p in rows])
    hits = np.array([[r['hits'] for r in p] for p in rows])/c.TESTS
    active = np.take_along_axis(hits,host[:,:,None],2)[:,:,0]
    def group(condition):
        return dict(n=int(condition.sum()),paid=float(costs[condition].mean()),
                    blind=float(active[condition].mean()))
    def compare(y,baseline):
        return interval((2*(1-2*host)*(y-baseline)).mean(1))
    return dict(same=interval((hits[:,:,0]-hits[:,:,1]).mean(1)),
                simple=interval((hits[:,:,0]-hits[:,:,2]).mean(1)),
                paid=compare(costs,16.),blind=compare(active,.5),
                experience=group(host==0),reset=group(host==1),
                score=hits.mean((0,1)).tolist(),passed=(hits>=.8).sum((0,1)).tolist(),
                ties=sum(r['ties'] for p in rows for r in p),billed=int(costs.sum()),
                address_errors=sum(r['missed'] for p in rows for r in p))


def main() -> None:
    manifest = json.loads(c.OUT.read_text())
    assert manifest['inputs']==c.lock() and manifest['students']==list(c.SEEDS)
    assert manifest['tests']==c.TESTS
    for seed in c.SEEDS:
        f = c.OUT.with_suffix('')/f'{seed}.json'
        assert manifest['files'][f.name]==sha256(f.read_bytes()).hexdigest()
    rows = [replay(seed) for seed in c.SEEDS]
    out = {'rows':rows,'inputs':sha256(c.OUT.read_bytes()).hexdigest()}
    for name,section in [('whole',slice(None)),('early',slice(4)),('late',slice(8,None))]:
        g = evaluate([p[section] for p in rows])
        print(name,g)
        out[name] = g
    if OUT.exists():
        assert out==json.loads(OUT.read_text())
    else:
        with OUT.open('x') as f:
            json.dump(out,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
