"""Actually skip receipt calls after warm-up. E20 independent direct-reader CPU follow-up."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.delta_loop import ROOT, SEEDS, Roles, balanced, digest, phrases, HEADERS, MAPPING
from experiments.sound_intent import scores
from mqr.studies.delta_loop import Coupled
from mqr.studies.jetty_loop import Text, loss
from mqr.studies.sail_loop import Transfer

PLAN = ROOT/'analysis/delta_loop_budget_plan.md'
OUT = ROOT/'analysis/results/delta_loop_budget.json'
POLICIES = ('full','reset','first','flat','audit')


def purchase(policy: str, stage: int, position: int, accepted: np.ndarray) -> np.ndarray:
    if policy not in POLICIES or not 0<=stage<4 or not 0<=position<16:
        raise ValueError('Invalid policy or budget')
    if policy=='audit' and stage>0 and position>=4:
        return ~accepted
    asked = (policy in ('full','reset','audit') or policy=='first' and stage==0
             or policy=='flat' and position<4)
    return np.full_like(accepted,asked,dtype=bool)


def settle(trial, pick: int, buy: bool) -> tuple:
    if buy:
        return trial.submit(pick)
    board = trial.board.fork()
    board.play(trial.scores[pick])
    branch,_ = board.reply()
    board.finish(trial.follow[np.arange(32),branch])
    if board.complete!=32 or board.paid!=0:
        raise ArithmeticError('Improperly charged or unfinished')
    return 0,None,int((trial.scores[pick]==trial.y).sum())


class Budget(Roles):
    @torch.no_grad()
    def configure(self, model, tokenizer) -> None:
        words = tuple(w.format(a,b) for w in phrases()
                      for a,b in [('blue','red'),('red','blue')])
        encoder = Text.encode(model,tokenizer,HEADERS,MAPPING,words)
        _,query = scores(model,tokenizer,words)
        self.text = SimpleNamespace(heading=encoder.heading,value=encoder.value,
                                    diagnostics=encoder.diagnostics,
                                    adapter=SimpleNamespace(endpoints=query))
        self.meta['endpoints'] = query.tolist()
        self.train,roles = balanced(self.train,self.seeds)
        self.meta['roles'] = roles.tolist()

    def restart(self) -> None:
        self.student = Coupled(list(self.seeds),1024)
        self.opt = Transfer(self.student,'skill')

    def issue(self, t: int, buy: np.ndarray) -> dict:
        m,k,q,target,trials = zip(*self.train[t])
        score,_,_ = self.student(self.text,self.ids,*self.inputs(np.stack(m),k,q),'direct')
        pick = (score.detach()>0).int().numpy()
        earned = [settle(g,int(a),bool(b)) for g,a,b in zip(trials,pick,buy)]
        evidence,bits,hits = zip(*earned)
        y = torch.tensor(evidence)
        loss(score,y).sum().backward()
        step = self.opt.update(y)
        if not torch.isfinite(step).all() or torch.any(step[y==0]!=0):
            raise ArithmeticError('Invalid step')
        return dict(pick=pick.tolist(),target=target,buy=buy.tolist(),evidence=evidence,
                    bits=bits,correct=hits,step=step.tolist())

    def run(self, policy: str) -> dict:
        rows,seen,exam,price = [],[],[],[]
        for stage in range(4):
            if not stage or policy=='reset':
                self.restart()
            else:
                self.opt.seal()
            def current(j):
                return self.evaluate('direct',range(2*j,2*j+2))['route']
            accepted = np.zeros(self.n,dtype=bool)
            paid = np.zeros(self.n,dtype=int)
            times = []
            for i in range(16):
                if i%4==0:
                    times.append((paid.tolist(),current(stage)))
                if i==4:
                    signed = np.array([r['evidence'] for r in rows[-4:]])
                    picks = np.array([r['pick'] for r in rows[-4:]])
                    good = signed*(2*picks-1)
                    accepted = (np.sum(good>0,0)>=3)&(good>=0).all(0)
                buy = purchase(policy,stage,i,accepted)
                rows.append(self.issue(stage*16+i,buy))
                paid += buy
            price.append(paid.tolist())
            seen.append([current(j) for j in range(stage+1)])
            times.append((paid.tolist(),seen[-1][-1]))
            exam.append(times)
        old = np.max([np.subtract(seen[j][j],v[j]) for j in range(3) for v in seen[j:]],0)
        visits = np.array(exam)
        n80 = np.min(np.where(visits[:,:,1]>=.80,visits[:,:,0],17),1)
        final = self.evaluate('direct',range(8,20))
        return dict(rows=rows,retention=seen,curve=exam,paid=price,n80=n80.tolist(),
                    old=old.tolist(),test=final)


def summary(runs: dict) -> dict:
    metrics,detail = {},{}
    for policy,r in runs.items():
        fees = np.array(r['paid'])
        n = np.array(r['n80'])
        outcomes = np.array([t['correct'] for t in r['rows']]).reshape(4,16,-1)/32.
        begin = np.array(r['curve'])[:,0,1]
        metrics[policy] = dict(total=fees.sum(0),later=outcomes[1:].mean((0,1)),
                               drop=r['old'],n80=n[1:].mean(0),
                               entrance=begin[1:].mean(0),
                               **{m:r['test'][m] for m in ('pair','route','hit')})
        detail[policy] = dict(per_stage=fees.mean(1).tolist(),online=outcomes.mean((1,2)).tolist(),
                              missed=(n>16).sum(1).tolist(),n80_stage=n.mean(1).tolist(),
                              means={k:np.mean(x) for k,x in metrics[policy].items()})
    for p in runs:
        for ref in ('reset','full'):
            detail[p]['minus_'+ref] = {k:paired(np.subtract(v,metrics[ref][k]))
                                       for k,v in metrics[p].items()}
    return detail


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(17)
    s = Budget(SEEDS,'cpu',1)
    runs = {}
    for p in POLICIES:
        runs[p] = s.run(p)
        print(p,np.mean(runs[p]['test']['hit']),flush=True)
    OUT.write_text(json.dumps(dict(plan=digest(PLAN.read_bytes()),meta=s.meta,
                                   runs=runs,summary=summary(runs)),
                              separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
