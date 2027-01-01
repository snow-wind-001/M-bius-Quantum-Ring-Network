"""E15. New user-dependent word meanings, crossed and held out before teaching."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis.jetty_summary import paired
from experiments.jetty_compile import ORDER, OUT, ROOT, SEEDS, digest
from experiments.jetty_stream import prepare, panels
from mqr.studies.jetty_code import Lexicon
from mqr.studies.jetty_register import Inbox
from mqr.studies.jetty_pair import Check

PLAN = ROOT/'analysis/jetty_code_plan.md'
MODES = ('first','fixed','semantic','words','joint','lookup')


def schedule(seed: int) -> list:
    rng = np.random.default_rng([seed,159106])
    pos,neg = rng.permutation(8).reshape(2,4).tolist()
    result = []
    for j in range(3):
        for i,side in enumerate(rng.permutation([0,0,1,1]).tolist()):
            pair = pos[i],neg[(i+j)%4]
            result.append((pair[::-1] if side else pair,side))
    return result


def render(messages: np.ndarray, sender: int, requested: int, target: int, side: int) -> int:
    """Environment only. The old trial encodes the requested color, not the first color."""
    first_color = (requested%2)^side
    valid = messages[(messages[:,0]==sender)&(messages[:,1]==0),2]
    if len(valid)!=1 or int(valid[0])^(first_color^side)!=target:
        raise ArithmeticError('Instruction and teacher disagree')
    return first_color


def run(seed: int) -> dict:
    with np.load(OUT,allow_pickle=False) as z:
        v, w = z['values'],z['weights'][seed-SEEDS[0]]
        vector,q = z['directions'][seed-SEEDS[0]],z['q']
    _,_,meta,train,test = prepare(seed,'code')
    origin = json.loads((ROOT/'analysis/results/jetty_pair.json').read_bytes())['meta']['streams'][seed-SEEDS[0]]
    old = {tuple(sorted(p)) for p in origin['pairs']}
    if old.intersection(tuple(sorted(p)) for p in meta['pairs'][72:]):
        raise ArithmeticError('Repeated combination')
    def first(m,k,t):
        state = Inbox()
        for sender,header,assignment in m.tolist():
            state.receive(sender,w[header],v[assignment])
        return int((1-2*(t%2))*state.read(int(k))<0)
    lessons = schedule(seed)
    train_first = [first(m,k,render(m,k,t,goal,lessons[i//8][1]))
                   for i,(m,k,t,goal,_) in enumerate(train)]
    x,k,t,y,layout = panels(seed+119715,64)
    base = np.array([first(*r) for r in zip(x,k,t)])
    cache = {}
    outcomes = {}

    def exam(side, desired):
        goal = y^desired
        pick = base^side
        hits = (test[layout,0,pick]==test[layout,1,goal])
        return float(np.mean(goal==pick)),float(hits.mean())

    def buy(i,side,symmetric):
        c = Check(symmetric)
        while c.paid<8 and c.choice is None:
            j = i*8+c.paid
            initial = train_first[j]^side
            proposal = initial^int(c.validating)
            key = j,proposal
            if key not in cache:
                cache[key] = train[j][-1].submit(proposal)
            evidence,_,_ = cache[key]
            c.settle(evidence*(2*initial-1))
        return c.paid,c.choice

    for mode in MODES:
        reader = Lexicon(mode,q,vector,ORDER)
        history,stages = [], []
        for level in range(5):
            rows = []
            for i in range(4,12):
                pair,goal = lessons[i]
                side = reader.choose(pair)
                paid,choice = buy(i,side,False)
                symmetric,other = buy(i,side,True)
                zero,action = exam(side,goal)
                after,hit = exam(side^int(choice==1),goal)
                rows.append(dict(paid=paid,balanced=symmetric,unresolved=int(choice is None),
                                 balanced_hit=exam(side^int(other==1),goal)[1],
                                 zero=zero,reverse=exam(side,goal^1)[0],initial=action,route=after,hit=hit,
                                 passed=int(after>=.8)))
            for h in history:
                if h['accepted'] and reader.choose(h['pair'])!=h['choice']:
                    raise ArithmeticError('Published query changed')
            stages.append(rows)
            if level<4:
                pair,goal = lessons[level]
                side = reader.choose(pair)
                n,r = buy(level,side,False)
                actual = side^int(r==1)
                norm = reader.publish(pair,actual) if r is not None else 0.
                history.append(dict(paid=n,step=norm,pair=pair,choice=actual,
                                    correct=actual==goal,accepted=r is not None))
        outcomes[mode] = dict(teaching=history,stages=stages)
    return dict(seed=seed,pairs=meta['pairs'][72:],layouts=meta['layouts'],source=meta['source'],
                runs=outcomes,lessons=lessons,unique=len(cache))


def main() -> None:
    with ProcessPoolExecutor(max_workers=3) as pool:
        streams = list(pool.map(run,SEEDS))
    summary,metrics = {},{}
    for mode in MODES:
        cases = [s['runs'][mode] for s in streams]
        fields = cases[0]['stages'][0][0].keys()
        x = {k:np.array([[[q[k] for q in t] for t in a['stages']] for a in cases]).mean(2)
             for k in fields}
        cost = np.array([[r['paid'] for r in a['teaching']] for a in cases]).sum(1)
        accept = sum(r['accepted'] for a in cases for r in a['teaching'])
        stats = dict(curve={k:v.mean(0).tolist() for k,v in x.items()},
                     total8=float((cost+8*x['paid'][:,-1]).mean()),teaching=float(cost.mean()),
                     accepted=accept,bad=sum(r['accepted'] and not r['correct'] for a in cases for r in a['teaching']))
        stats['four_minus_zero'] = {k:paired(v[:,4]-v[:,0]) for k,v in x.items()}
        stats['four_minus_one'] = {k:paired(v[:,4]-v[:,1]) for k,v in x.items()}
        metrics[mode],summary[mode] = x,stats
        print(mode,stats['teaching'],stats['accepted'],stats['bad'],flush=True)
        for k in ('zero','paid','hit','balanced'):
            print(k,stats['curve'][k])
    for mode in MODES:
        summary[mode]['joint_minus_this'] = {k:paired(metrics['joint'][k][:,-1]-v[:,-1])
                                             for k,v in metrics[mode].items()}
    out = dict(plan=digest(PLAN.read_bytes()),parameters=digest(OUT.read_bytes()),summary=summary,streams=streams)
    (ROOT/'analysis/results/jetty_code.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
