"""Resume a full 32-lesson E9 checkpoint, grow its binding limit and teach an unseen name."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from experiments.weave_arena import Arena, cells, targets
from experiments.weave_online import DATA, inputs, ROOT, version, TEST_LAGS
from experiments.weave_switch import schedule
from mqr.studies.weave_checkpoint import load

NEW = [
    'Black and White have both played. Does the Quasar rule accept their opening moves?',
    'Using the Quasar rule, do the initial placements of these two players pass the test?',
    'Consider both first moves together. Is Quasar satisfied?',
]


def profile(source: Path, dest: Path) -> dict:
    previous = json.loads((ROOT/'analysis/results/weave_live.json').read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest()!=previous['digest']:
        raise ValueError('Unexpected earlier student')
    book = load(source.read_bytes(), version())
    _, _, tasks, _ = schedule(9551)
    old = np.array(previous['tables'])
    y = next(t for t in tasks if not np.any(np.abs(old @ t)==16))
    arena = Arena(9551,inputs()[0])
    tests = [arena.draw(n) for n in TEST_LAGS]
    steps = [arena.draw(n) for n in (2,6,10,6,2,10)]
    truth = y[cells(np.vstack([ep.moves[:,:4] for ep in tests]))]
    proc = subprocess.Popen([sys.executable,'-B','-m','experiments.weave_coach','--device','cuda',
                             '--checkpoint',str(source),'--capacity','48','--output',str(dest)],
                            text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,cwd=ROOT)

    def ask(op, **fields):
        proc.stdin.write(json.dumps(dict(op=op,**fields))+'\n')
        proc.stdin.flush()
        result=json.loads(proc.stdout.readline())
        if 'error' in result:
            raise ValueError(result)
        return result

    def exam():
        out=[]
        for q in NEW:
            responses=[ask('predict',question=q,histories=ep.moves.tolist()) for ep in tests]
            ab=np.array([1 if a=='A' else -1 for r in responses for a in r['answer']])
            native=[i for r in responses for i in r['top_token']]
            out.append(dict(actions=ab.tolist(), top=native, correct=int((ab==truth).sum()),
                            native=int(np.sum(native==np.where(truth>0,362,425)))))
        return out

    try:
        start=ask('status')
        before=exam()
        ask('begin')
        trace=[]
        for j,ep in enumerate(steps):
            r=ask('act', question=NEW[int(j==5)],histories=ep.moves.tolist())
            actions=np.array([1 if a=='A' else -1 for a in r['answer']])
            if [g.move_history[-1] for g in ep.commit(actions)]!=r['point']:
                raise ArithmeticError('Committed point changed')
            take=np.array(r['requested'],dtype=int)
            verdict=(targets(ep.moves[take],y)==actions[take]).tolist()
            check=ask('feedback',commitment=r['commitment'],correct=verdict)
            if check['paid']!=len(take):
                raise ArithmeticError('Charge changed')
            trace.append(dict(history=ep.moves.tolist(),actions=actions.tolist(),indices=take.tolist(),
                              correct=verdict))
        end=ask('publish')
        after=exam()
    finally:
        proc.stdin.close()
        if proc.wait(timeout=90):
            raise ArithmeticError('Unexpected exit')
    new=load(dest.read_bytes(),version())
    if not np.array_equal(book.c,new.c[:len(book.c)]):
        raise ValueError('Prior registrations changed')
    delta=float(np.max(np.abs((new.w-book.w)@book.c.T)))
    if delta>1e-8 or end['total']!=start['total']+sum(len(t['indices']) for t in trace):
        raise ArithmeticError('Prior drift or bill')
    return dict(source=previous['digest'],digest=hashlib.sha256(dest.read_bytes()).hexdigest(),
                start=start,end=end,phrases=NEW,seed=9551,table=y.tolist(),history=trace,
                tests=[e.moves.tolist() for e in tests],before=before,after=after,drift=delta)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--save',type=Path)
    args=parser.parse_args()
    if args.save and (args.save.suffix!='.e9' or args.save.exists() or args.save.is_symlink()):
        raise ValueError('Choose a new path')
    with TemporaryDirectory() as folder:
        destination=Path(folder)/'next.e9'
        info=profile(DATA/'weave_live_9501.e9',destination)
        if args.save:
            with args.save.open('xb') as f:
                f.write(destination.read_bytes())
    print(info['end'],[t['correct'] for t in info['before']],[t['correct'] for t in info['after']],info['drift'])
    (ROOT/'analysis/results/weave_extend.json').write_text(json.dumps(info,indent=2)+'\n')
