"""Independently check E37B final scores and old-course minima by direct time iteration."""
from __future__ import annotations

import json
import numpy as np

from analysis.berth_audit import features, view, ranks, check
from experiments import berth_clarify as b


def main() -> None:
    bank = json.loads(b.EXAM.read_bytes())['records']
    report = json.loads((b.env.DATA/'berth_clarify.json').read_bytes())
    views = {q:[] for q in b.env.AXES}
    truth = {q:[] for q in b.env.AXES}
    pts = np.asarray([r['points'] for r in bank])
    for r in bank:
        board = b.env.GoBoard(10)
        for i,p in enumerate(r['history'],1):
            board.play(p)
            age = len(r['history'])-i
            if age in (0,4,8):
                x = features(board)
                for j in range(3):
                    q = age//4,j
                    views[q].append(view(x,r['points'],j))
                    truth[q].append(ranks(r['ranks'][age//4][j]))
    pairs = {}
    for q,labels in truth.items():
        y = np.stack(labels)
        a,i,j = np.where(y[:,:,None]>y[:,None,:])
        pairs[q] = a,i,j,pts[a,i]<pts[a,j]
    views = {k:np.vstack(v) for k,v in views.items()}
    lock = b.inputs()
    scores = b.lang.scores()
    for m in b.ARMS:
        ends,losses,weak = [],[],[]
        for s in b.SEEDS:
            tasks = b.courses(s)
            rows = b.load(s,lock)[m]['rows']
            weights = np.asarray([v['weights'][-1] for v in rows])
            for k,(target,words) in enumerate(tasks):
                a,i,j,tie = pairs[target]
                q = int(np.argmax(scores[words[0]])),rows[k]['chosen']
                predictions = (views[q] @ ((weights[k:]+weights[k])*.5).T).reshape(len(bank),16,-1)
                delta = predictions[a,i]-predictions[a,j]
                wins = np.where(abs(delta)<1.e-12,tie[:,None],delta>0)
                marks = wins.sum(0)
                end = marks[0]/len(a)
                ends.append(end)
                if rows[k]['gap']<1:
                    weak.append(end)
                if k<8:
                    worst = 0
                    for later in marks[1:]:
                        worst = max(worst,int(marks[0])-int(later))
                    losses.append(worst/len(a))
        check(len(ends)==162 and len(losses)==144,'samples')
        ref = report['estimate'][m]
        summary = [np.mean(ends),np.mean(weak),np.mean(losses)]
        expected = [ref['all']['end'][0],ref['weak']['end'][0],ref['all']['worst'][0]]
        np.testing.assert_allclose(summary,expected,rtol=0.,atol=1.e-14)
        print(m,summary)


if __name__=='__main__':
    main()
