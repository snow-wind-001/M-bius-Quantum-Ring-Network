"""E20 post hoc alternative. Preserve four interpretations rather than commit to one early."""
from __future__ import annotations

import json
import numpy as np
import torch

from analysis.sail_summary import paired
from experiments.jetty_stream import prepare, panels
from experiments.delta_loop import SEEDS, ROOT, balanced, digest
from experiments.delta_loop_budget import settle, OUT as SOURCE
from mqr.studies.jetty_loop import read_mail

PLAN = ROOT/'analysis/delta_loop_compete_plan.md'
OUT = ROOT/'analysis/results/delta_loop_compete.json'


class Candidates:
    """Frozen Qwen projections plus two candidate title directions and two label orientations."""
    def __init__(self, meta: dict):
        self.guess = np.zeros(4)
        self.role = np.sign(meta['endpoints'])
        self.values = torch.tensor(meta['prefix']['mapping'])
        self.weight = torch.exp(6*torch.outer(torch.tensor([1.,-1.]),
                                              torch.tensor(meta['prefix']['header_cos'])))

    @property
    def beliefs(self) -> np.ndarray:
        a = np.exp(self.guess-self.guess.max())
        return a/a.sum()

    def options(self, m, k, q) -> np.ndarray:
        """Evaluate the existing signed orthogonal sums, returning [batch, four hypotheses]."""
        base = torch.as_tensor(np.asarray(m),dtype=torch.long)
        who = torch.as_tensor(k,dtype=torch.long)
        h = [read_mail(base,who,w.expand(len(k),-1),self.values).numpy() for w in self.weight]
        raw = np.stack(h,1)*self.role[q,None]
        return np.column_stack((raw,-raw))>0

    def vote(self, v: np.ndarray) -> np.ndarray:
        return (v@self.beliefs).round(12)

    def receive(self, v: np.ndarray, evidence: int) -> None:
        if evidence:
            self.guess += np.where(v==(evidence>0),np.log(.95),np.log(.05))


def panel(c: Candidates, layout: tuple, test: np.ndarray, labels: range, rename=False) -> dict:
    x,k,q,y,slot = layout
    x = x.copy()
    if rename:
        x[:,:,1] += 2
    routes,actions = [],[]
    for i in labels:
        pick = (c.vote(c.options(x,k,2*i+q))>.5).astype(int)
        target = y^(i%2)
        routes.append(pick==target)
        actions.append(test[slot,0,pick]==test[slot,1,target])
    ok = np.stack(routes)
    return dict(route=ok.mean(),pair=(ok[::2]&ok[1::2]).mean(),hit=np.mean(actions))


def run(seed: int, meta: dict, previous: dict) -> dict:
    trials,test,manifest = prepare(seed)
    if json.loads(json.dumps(manifest))!=meta['streams'][SEEDS.index(seed)]:
        raise ArithmeticError('Unexpected history')
    stream,roles = balanced([(x,) for x in trials],(seed,))
    if roles[0].tolist()!=meta['roles'][SEEDS.index(seed)]:
        raise ArithmeticError('Schedule mismatch')
    layout = panels(seed,64)
    controls = {}
    for name in ('full','first','active'):
        c = Candidates(meta)
        results,retained = [],[]
        for i,((m,k,q,_,trial),) in enumerate(stream):
            v = c.options([m],[k],np.asarray([q]))[0]
            probability = c.vote(v)
            p = int(probability>.5)
            buy = name=='full' or (name=='first' and i<16) or (
                name=='active' and (i%16==0 or .025<=probability<=.975))
            y,bit,correct = settle(trial,p,buy)
            if buy and y!=previous['rows'][i]['evidence'][SEEDS.index(seed)]:
                raise ArithmeticError('Mismatch with recorded usable preference')
            c.receive(v,y)
            results.append([p,bool(buy),y,bit,correct,c.beliefs.tolist()])
            if (i+1)%16==0:
                retained.append([panel(c,layout,test,range(2*j,2*j+2))['route']
                                 for j in range(i//16+1)])
        drop = max(retained[j][j]-v[j] for j in range(3) for v in retained[j:])
        charges = np.array([r[1] for r in results]).reshape(4,16).sum(1)
        controls[name] = dict(total=int(charges.sum()),per_stage=charges.tolist(),
                              later=np.mean([r[4] for r in results[16:]])/32.,
                              drop=drop,old=retained[-1][0],retention=retained,
                              renamed=panel(c,layout,test,range(8,20),True)['hit'],
                              trace=results,**panel(c,layout,test,range(8,20)))
    return controls


def main() -> None:
    torch.set_num_threads(1)
    budget = json.loads(SOURCE.read_text())
    rows = {}
    for seed in SEEDS:
        rows[seed] = run(seed,budget['meta'],budget['runs']['full'])
        if seed%8==0:
            print(seed,flush=True)
    summary = {}
    for policy in ('full','first','active'):
        a = [r[policy] for r in rows.values()]
        b = {k:np.array([v[k] for v in a]) for k in ('total','old','hit','drop','route','pair','later','renamed')}
        means = {k:v.mean() for k,v in b.items()}
        means['stages'] = np.mean([v['per_stage'] for v in a],0).tolist()
        for ref in ('full','reset','audit'):
            prev = budget['runs'][ref]
            values = dict(total=np.sum(prev['paid'],0),later=np.mean([t['correct'] for t in prev['rows'][16:]],0)/32.,
                          **{k:prev['test'][k] for k in ('hit','route','pair')})
            means['minus_'+ref] = {k:paired(b[k]-val) for k,val in values.items()}
        summary[policy] = means
    OUT.write_text(json.dumps(dict(plan=digest(PLAN.read_bytes()),source=digest(SOURCE.read_bytes()),
                                   summary=summary,rows=rows),allow_nan=False,separators=(',',':'))+'\n')
    print(summary['active'])


if __name__=='__main__':
    main()
