"""Rebuild public boards, recalculate receipts and run two independent compact transfer banks."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from experiments import loom_study as a, loom_balance as b
from mqr.go import GoBoard
from mqr.studies.loom_bank import Compact
from mqr.studies.loom_switch import Tracking
from mqr.studies.loom_words import LAGS
from mqr.studies.tidal_words import OUT

FILE = OUT/'loom_check.json'


def init(white, one, two, channels, layout=a.schedule):
    global MATRIX, TESTS, CHANNELS, LAYOUT
    MATRIX, TESTS, CHANNELS = white, (one,two), channels
    LAYOUT = layout


def audit(job: tuple) -> tuple:
    label,seed,record = job
    exam = TESTS[int(label=='B')]
    totals = Counter()
    maxerr = 0.
    for world,groups in record.items():
        lessons = LAYOUT(seed,world)
        for name,group in groups.items():
            compact = [Compact(CHANNELS,flag) for flag in (False,True)] if name=='mix' else []
            if label=='C':
                compact = [Tracking(CHANNELS,m) for m in ('share','queue')] if name=='share' else []
            history = {}
            for (key,truth,review,_),row in zip(lessons,group['lessons'],strict=True):
                w = np.array(row['w'])
                goal = exam@truth>0.
                assert int(((exam@w>0.)==goal).sum())==row['curve'][-1]
                assert int(((exam[:,:6]@w[:6]>0.)==goal).sum())==row['cut']
                if review:
                    assert np.array_equal(w,history[key]) and len(row['curve'])==1
                else:
                    assert key not in history
                    history[key] = w
                steps = 0
                if compact:
                    for s in compact:
                        fresh = s.listen(key)
                        assert fresh != review
                    committed = [compact[0].w.copy()]
                for game in row['rounds']:
                    board = GoBoard(10)
                    for p in game['pre']:
                        board.play(p)
                    assert len(board.move_history)==32
                    for u,v,choice,reply,ask,ok,step in game['steps']:
                        assert u!=v and board.is_legal(u) and board.is_legal(v)
                        z = a.raw(board,[u,v],[board.move_history[-l] for l in LAGS])@MATRIX
                        assert (int(z@truth>0.)==choice)==ok
                        for s in compact:
                            predicted = s.propose(key,z)
                            assert predicted[:2]==(choice,bool(ask))
                            s.settle(bool(ok) if ask else None)
                        if ask and compact:
                            committed.append(compact[0].w.copy())
                        steps += ask
                        if not ask:
                            assert step==0.
                        board.play((u,v)[choice])
                        board.play(reply)
                    board.play(100)
                    board.play(100)
                    assert board.game_over and len(board.move_history)==66
                    totals['games'] += 1
                totals['paid'] += steps
                totals['lessons'] += 1
                assert steps+1==len(row['curve'])
                for s in compact:
                    maxerr = max(maxerr,float(np.max(np.abs(s.w-w))))
                    assert maxerr<1.e-9
                if compact:
                    curve = ((exam@np.stack(committed).T>0.)==goal[:,None]).sum(0)
                    assert list(curve)==row['curve'],(seed,key,curve,row['curve'],steps,maxerr)
                    totals['compact_actions'] += 32
            for s in compact:
                np.testing.assert_allclose(s.loss,group['loss'],rtol=0,atol=1.e-8)
                assert len(s.axes)<=12 and len(s.saved)==36
    return totals,maxerr


def main() -> None:
    white, one = a.build()
    two, channels = a.panel(320022,1024)@white, b.encode()
    output = {}
    with ProcessPoolExecutor(max_workers=3,initializer=init,initargs=(white,one,two,channels)) as pool:
        for tag,file,seeds in (('A',a.FILE,a.SEEDS),('B',b.FILE,b.SEEDS)):
            people = json.loads(file.read_bytes())['people']
            counts, peak = Counter(), 0.
            jobs = [(tag,s,row) for s,row in zip(seeds,people,strict=True)]
            for totals,error in pool.map(audit,jobs):
                counts.update(totals)
                peak = max(peak,error)
            output[tag] = dict(counts,maximum_parameter_error=peak)
            print(tag,output[tag])
    if FILE.exists():
        assert json.loads(FILE.read_bytes())==output
    else:
        FILE.write_text(json.dumps(output,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
