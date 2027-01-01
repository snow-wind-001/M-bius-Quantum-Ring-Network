"""Intervene on between-row dependence while leaving prior marginals and purchases equal."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import random

import numpy as np

from analysis.sail_summary import paired
from experiments.keel_play import closest, menu
from mqr.go import GoBoard
from experiments.shore_matched import by_word
from experiments.shore_study import (Check, DATA, DOMAINS, ROOT, TEXT, Student, digest, prefix, school)
from mqr.studies.shore_agent import GAIN

OUT = DATA/'shore_cross.json'
PLAN = ROOT/'analysis/shore_cross_plan.md'
SEEDS = range(19601,19633)


def factorized(prior: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Same starting means, independent rows, same sufficient statistics."""
    z = prior*np.exp(GAIN*(counts-counts.max(1,keepdims=True)))
    return z/z.sum(1,keepdims=True)


class Comparison(Student):
    def __init__(self, parent: Student):
        self.__dict__.update(deepcopy(parent.__dict__))
        self.initial = {}
        self.first_drift = []
        self.observed = []

    def offer(self, name, key, index, far, pair):
        v = super().offer(name,key,index,far,pair)
        current = self.book[name]
        if name not in self.initial:
            self.initial[name] = current.posterior()[0]
            np.testing.assert_allclose(self.read(name),self.initial[name],rtol=0,atol=1.e-10)
        row = factorized(self.initial[name],current.wins)[index]
        predicted = int(round(float(row@self.pending[2]),10)>.5)
        self.observed.append((v.choice,predicted,current.visits[index]==0))
        return v

    def settle(self, correct, *, skip=False):
        name,index,*_ = self.pending
        first = correct is not None and self.book[name].receipts.sum()==0
        super().settle(correct,skip=skip)
        if first:
            gap = np.abs(self.read(name)-self.initial[name]).sum(1)
            self.first_drift.append(float(gap.sum()-gap[index]))


def run(seed: int) -> tuple:
    check = Check(seed,json.loads(TEXT.read_text()))
    parent = prefix(check,seed,'compose')[0][-1]
    results = {}
    for d in DOMAINS:
        main = Comparison(parent)
        x = by_word(main,check,seed,d)
        free = deepcopy(parent)
        free.mode = 'free'
        z = by_word(free,check,seed,d)
        words,targets,_ = school(seed,d)
        actual = np.array(main.observed,dtype=int)
        if (len(actual)!=512 or actual[:,2].sum()!=32 or len(main.first_drift)!=4 or
                any(v['paid']!=16 for r in (x,z) for v in r['course'])):
            raise ArithmeticError('Exposure mismatch')
        # Gold is reconstructed by an independent evaluator after all four games per word.
        truth = []
        for stage in range(4,8):
            rng = random.Random(seed*81091+stage)
            order = [j for _ in range(16) for j in rng.sample(range(8),8)]
            for t,i in enumerate(order):
                base = seed*1000000+stage*4096+t*16
                if t%32==0:
                    board = GoBoard(10)
                    opening = random.Random(base)
                    for _ in range(8):
                        board.play(menu(board,opening,1)[0])
                pair = tuple(menu(board,random.Random(base+1),2))
                truth.append(closest(board.move_history,pair,int(targets[stage][i]))^rng.randrange(2))
                rng.random()
                board.play(pair[actual[len(truth)-1,0]])
                board.play(menu(board,random.Random(base+2),1)[0])
                if t%32==31:
                    board.play(100)
                    board.play(100)
                    margin = x['course'][stage-4]['games'][t//32]
                    if board.score()['margin_black']!=margin or len(board.move_history)!=74:
                        raise AssertionError('Board replay mismatch')
            start = (stage-4)*128
            if np.sum(actual[start:start+128,0]==np.asarray(truth[-128:]))!=x['course'][stage-4]['correct']:
                raise AssertionError('Different trajectory')
        scores = actual[:,:2]==np.asarray(truth)[:,None]
        if scores[:,0].sum()!=sum(c['correct'] for c in x['course']):
            raise AssertionError('Teacher replay mismatch')
        shadow = deepcopy(main)
        for w in words[4:]:
            shadow.activate(w,None)
            shadow._write(w,factorized(main.initial[w],main.book[w].wins),None)
        if max(abs(shadow.read(w)-factorized(main.initial[w],main.book[w].wins)).max()
               for w in words[4:])>1.e-8:
            raise ArithmeticError('Shadow write mismatch')
        results[d] = dict(online=scores[:,0].mean(),separate=scores[:,1].mean(),
                          first=scores[actual[:,2]==1,0].mean(),first_separate=scores[actual[:,2]==1,1].mean(),
                          end=x['exam'][-1][1],separate_end=check.panel(shadow,words[4:],targets[4:]).mean(),
                          old=x['old'][-1],drop=x['old'][0]-min(x['old']),
                          free_old=z['old'][-1],free_drop=z['old'][0]-min(z['old']),
                          free_end=z['exam'][-1][1],change=np.mean(main.first_drift),
                          traces=[[t['trace'] for t in a['course']] for a in (x,z)])
    return seed,results


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = dict(pool.map(run,SEEDS))
    summary = {}
    for d in DOMAINS:
        sample = [r[d] for r in rows.values()]
        means = {k:np.mean([v[k] for v in sample]) for k in sample[0] if k!='traces'}
        delta = {a:paired([v[a]-v[b] for v in sample]) for a,b in (
            ('online','separate'),('first','first_separate'),('end','separate_end'),
            ('drop','free_drop'),('old','free_old'))}
        summary[d] = dict(means=means,delta=delta)
    OUT.write_text(json.dumps(dict(plan=digest(PLAN),text=digest(TEXT),summary=summary,rows=rows),
                              allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    main()
