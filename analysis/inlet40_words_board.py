"""E40. Re-score E39A responses using the sealed multi-turn routes only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.sound39_speech import (
    score_bank, digest, require, intervals, N, TASKS, OPENINGS, PAIRS, STUDENT, TASK,
)
from experiments.inlet40_words_data import REPORT, ROUTES, ROOT, RESULTS, NAMES
from experiments.inlet40_words_encode import check, LOCK

OUT = RESULTS/'inlet40_words_board.json'
DRAWS = 2500
SEED = 400036


def evaluate() -> dict:
    check()
    archive = json.loads(ROUTES.read_bytes())
    scores = json.loads(REPORT.read_bytes())['summary']['routes']
    require(archive['plan']==LOCK and archive['types']==list(NAMES),'Locked route format')
    keys,hits,changed = score_bank()
    forms = len(NAMES)
    total = N*TASKS*forms*OPENINGS*PAIRS
    choices = {m:np.repeat(q[:,:,None],forms,axis=2) for m,q in keys.items()}
    for name,route in archive['routes'].items():
        a = np.asarray(route)
        require(a.dtype.kind in 'iu' and a.shape==(9,forms,2)
                and ((0<=a)&(a<3)).all(),'Illegal semantic route')
        q = a@np.array([3,1])
        right = q==np.arange(9)[:,None]
        require(scores[name]['joint']==right.sum()
                and scores[name]['by_form']==right.sum(0).tolist(),'Route verification')
        choices[name] = np.broadcast_to(q,(N,TASKS,forms))

    rng = np.random.default_rng(SEED)

    def draw(n: int) -> np.ndarray:
        return np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1./n),DRAWS)))

    student,opening,phrase = draw(N),draw(OPENINGS),draw(forms)
    weight = (student[:,:,None]*phrase[:,None,:]).reshape(DRAWS+1,-1)
    estimates,stats = {},{}
    for name,q in choices.items():
        selected = hits[STUDENT,TASK,q]
        cells = selected.sum(1).reshape(N*forms,OPENINGS).astype(float)
        acc = ((opening@cells.T)*weight).sum(1)/total
        estimates[name] = 100.*acc
        stats[name] = dict(accuracy_percent=intervals(100.*acc),hits=int(selected.sum()),
                           by_form=(selected.mean((0,1,3))/PAIRS).tolist())
    compare = {}
    primary = choices['online']
    for name,q in choices.items():
        edits = changed[STUDENT,TASK,primary,q]
        net = (hits[STUDENT,TASK,primary]-hits[STUDENT,TASK,q]).sum(-1)
        require((edits>=abs(net)).all() and ((edits+net)%2==0).all(),'Edit accounting')
        good = (edits+net)//2
        bad = edits-good
        require(int(net.sum())==stats['online']['hits']-stats[name]['hits'],'Accounting')
        compare[name] = dict(delta_pp=intervals(estimates['online']-estimates[name]),
                             changed=int(edits.sum()),repaired=int(good.sum()),harmed=int(bad.sum()),
                             net=int(net.sum()),by_form=net.sum((0,1)).tolist())
    sources = (Path(__file__),ROOT/'analysis/sound39_speech.py',ROOT/'analysis/sound39_score.py',
               RESULTS/'sound39_exam.json',RESULTS/'sound39_score.npz',
               RESULTS/'sound39_score.json',ROUTES,REPORT)
    return dict(total=total,draws=DRAWS,seed=SEED,inputs={str(p.relative_to(ROOT)):digest(p) for p in sources},
                methods=stats,online_minus=compare,pass_board=compare['qwen']['delta_pp'][1]>0.)


if __name__=='__main__':
    report = evaluate()
    if OUT.exists():
        require(json.loads(OUT.read_bytes())==report,'Changed board scores')
    else:
        with OUT.open('x') as f:
            json.dump(report,f,allow_nan=False,indent=1)
    for m in report['methods']:
        print(m,report['methods'][m]['accuracy_percent'][0],report['online_minus'][m]['delta_pp'])
