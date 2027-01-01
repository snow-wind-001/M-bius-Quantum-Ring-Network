"""E35. Rebuild paid updates and evaluate held-out paired memberships and task switches."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import random
from time import perf_counter

import numpy as np

from experiments import pier_engine as sim
from experiments.arc_engine_score import interval
from experiments.arc_engine_log_score import boards as board_keys
from experiments.dune_engine import AT, DATA, ROOT, digest, require
from experiments.harbor_engine_score import passage
from experiments.loom_engine_score import B, historical
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import L, R
from mqr.studies.harbor_engine import Field, proposal
from mqr.studies.pier_engine import D, LIVE, SHADOW, Pupil, design, inputs
from mqr.studies.reef_engine import GoBoard, Delay

OUT = DATA/'pier_engine.json'
ARMS = (*LIVE,*SHADOW)


def views(seed: int,stream: dict) -> tuple:
    """Reconstruct menus and public states without teacher information."""
    paths = {}
    positions = set()
    require(stream['order']==sim.old.order(seed)[::2],'course')
    for arm,games in stream['paths'].items():
        paths[arm] = []
        for j,g in enumerate(games,0 if arm in sim.SOURCE else 14):
            require((g['task'],g['domain'],g['review'])==
                    sim.old.teacher.lesson(seed,j,sim.old.order(seed)),'assignment')
            history = g['history']
            require(g['j']==j and history[-2:]==[100,100] and len(g['events'])==8,'finish')
            b,d = GoBoard(10),Delay(8)
            for t,p in enumerate(history[:AT[-1]+1]):
                if t in AT:
                    k = AT.index(t)
                    e = g['events'][k]
                    points = e['choices']
                    rng = random.Random(1122000000+1000*seed+10*j+k)
                    require(sim.menu(b,rng,16)==points and points[e['pick']]==p,'move')
                    require(e['buy']==sim.old.paid(j,k,arm),'purchase')
                    require((e['ranks'] is not None)==(e['buy'] or g['review']),'receipt')
                    require(e['buy'] or e['step']==0.,'unbilled step')
                    if e['ranks'] is not None:
                        r = e['ranks']
                        require(len(r)==16 and set(r)==set(range(max(r)+1)) and
                                all(type(y) is int for y in r),'card')
                    require(d.rows==[1+a for a in history[t-8:t][::-1]],'delay')
                    positions.add(tuple(b.board))
                    paths[arm].append((j,g['task'],e,inputs(b,d,points)))
                b.play(p)
                d.push(p)
    return paths,positions


def point(model, entry: tuple, live: bool) -> tuple:
    j,task,e,obs = entry
    x,w = sim.inference(model,obs,task,j==21)
    pick,margin = proposal(x,w,e['choices'])
    if live:
        require((pick,margin)==(e['pick'],e['margin']),'prediction')
    answer = None
    if e['ranks'] is not None:
        a,b = e['ranks'][:2]
        answer = (int(b>a)-int(a>b))*(2*pick-1)
    step = model.learn(x,e['ranks']) if e['buy'] else 0.
    if live:
        require(step==e['step'],'step')
    return answer,step


def fit(job: tuple) -> tuple:
    seed,stream = job
    paths,positions = views(seed,stream)
    old = {}
    for key in ('common','earlier','muted'):
        model = Pupil('muted') if key=='muted' else sim.start(key)
        audit = []
        for entry in paths['common' if key=='muted' else key]:
            answer,_ = point(model,entry,key!='muted')
            if entry[0]==6:
                audit.append(answer)
        require(len(audit)==8,'source audit')
        old[key] = (model,audit)
    result = {}
    for arm in ARMS:
        key = {'legacy':'earlier','muted':'muted'}.get(arm,'common')
        src,review = old[key]
        model = sim.start(arm,src,src)
        live = arm in LIVE
        previous = model.updates
        reviews = [review,[],[]]
        answers,steps = [],[]
        trajectory = [model.w.copy()]
        recall = [src.w.copy()]
        for entry in paths[arm if live else 'main']:
            j,task,e,_ = entry
            answer,step = point(model,entry,live)
            if j>=20:
                reviews[j-19].append(answer)
            if e['buy']:
                answers.append(answer)
                steps.append(step)
                trajectory.append(model.w.copy())
                recall.append(model.w.copy() if isinstance(model,Field) else model.weights(True).copy())
        require(len(steps)==(24 if arm=='full' else 12) and all(len(x)==8 for x in reviews),
                'budget')
        last = trajectory[-1]
        result[arm] = dict(w=np.stack(trajectory),old=np.stack(recall),audit=reviews,
                           steps=steps,updated=model.updates-previous,answers=answers,
                           fixed=len(model.fixed),drift=model.drift,peak=model.peak,final=model.size(),
                           residual=float(np.linalg.norm(last[D:])),source_size=src.size(),
                           newton=max(getattr(model,'residuals',[0.])))
    print('reconstructed',seed,flush=True)
    return result,positions


def draw(orders: np.ndarray) -> tuple:
    rng = np.random.default_rng(354091)
    weights = np.ones((B+1,16))
    for s in (1,2):
        ix = np.flatnonzero(orders[:,0]==s)
        require(len(ix)==8,'direction')
        weights[1:,ix] = rng.multinomial(8,np.full(8,1/8),B)
    loose = np.ones_like(weights)
    loose[1:] = rng.multinomial(16,np.full(16,1/16),B)
    boards = np.ones((B+1,sim.N))
    boards[1:] = rng.multinomial(sim.N,np.full(sim.N,1/sim.N),B)
    return weights/16,loose/16,boards


class Exam:
    """Pair tests and all their repeated checkpoints on the same 840 unseen boards."""

    def __init__(self,data: dict, samples: np.ndarray):
        rows,xs = [],[]
        self.boards = set()
        for i in range(sim.N):
            for row in data[str(i)]:
                rows.append(row)
                h = row['history']
                require(len(h)==AT[1+i%7] and h[:8]==data[str(i)][0]['history'][:8],'opening')
                b,d = GoBoard(10),Delay(8)
                for p in h:
                    b.play(p)
                    d.push(p)
                self.boards.add(tuple(b.board))
                points = row['choices']
                require(len(set(points))==16 and set(points)<=set(b.legal_moves(include_pass=False)),
                        'illegal test')
                xs.append(inputs(b,d,points))
        self.x = np.stack(xs)
        points = np.array([r['choices'] for r in rows])
        q = np.array([r['ranks'] for r in rows])
        self.ties = points[:,R]<points[:,L]
        self.label = np.sign(q[:,:,R]-q[:,:,L]).transpose(1,0,2).copy()
        self.opp = self.label[1]*self.label[2]<0
        self.agree = self.label[1]*self.label[2]>0
        self.draws = samples
        self.matrices = {}
        self.denom = self.reduce((self.label!=0).sum(2))
        self.n = self.reduce(np.stack([self.opp,self.agree]).sum(2))
        require(self.n.min()>0,'conflict denominator')

    def reduce(self, counts: np.ndarray) -> np.ndarray:
        return counts.reshape(len(counts),sim.N,3).sum(2) @ self.draws.T

    def success(self, task: int, w: np.ndarray, mute: bool) -> np.ndarray:
        d = w.shape[1]
        if (task,d) not in self.matrices:
            self.matrices[task,d] = design(self.x,task,d).reshape(-1,d)
        if mute:
            w = w.copy()
            w[:,38:50] = 0.
        values = (w@self.matrices[task,d].T).reshape(len(w),-1,16)
        m = values[:,:,R]-values[:,:,L]
        choice = (m>0)|((m==0)&self.ties)
        return (choice==(self.label[task]>0))&(self.label[task]!=0)

    def score(self,row: dict, order: list, mode: str) -> dict:
        s,t = order
        ok = self.success(t,row['w'],mode=='muted')
        old = self.success(s,row['old'],mode=='muted')
        rate = self.reduce(ok.sum(2))/self.denom[t]
        retain = self.reduce(old.sum(2))/self.denom[s]
        first,stable = passage(rate.T)
        data = dict(curve=rate[:,0].tolist(),old_curve=retain[:,0].tolist(),
                    start=rate[0],early=rate[1:9].mean(0),end=rate[-1],gain=rate[-1]-rate[0],
                    early_gain=rate[1:9].mean(0)-rate[0],n80=first,stable=stable,initial=first==0,
                    reached=first<25,held=stable<25,zero=stable==0,learned=(first>0)&(stable<25),
                    source=retain[0],retained=retain[-1],worst=retain[0]-retain.min(0),
                    old_gain=retain[-1]-retain[0])
        for k,(name,mask) in enumerate([('joint',self.opp),('agreement',self.agree)]):
            correct = ok[[0,-1]]
            previous = old[[0,-1]]
            stack = np.stack((correct[0]&previous[0],correct[1]&previous[1],correct[1],
                              previous[1],correct[1]&previous[0],~correct[1]&~previous[1]))
            base,both,new,prior,keep,miss = self.reduce((stack&mask).sum(2))/self.n[k]
            data.update({name:both,name+'_start':base,name+'_gain':both-base,name+'_new':new,
                         name+'_old':prior,name+'_keep':keep,name+'_both_wrong':miss})
        return data


def metrics(rows: list, orders: np.ndarray, exam: Exam, arm: str,
            users: np.ndarray, loose: np.ndarray) -> tuple:
    estimates,trials = {},[]
    for row,order in zip(rows,orders,strict=True):
        record = {'target':int(order[1])}
        for key,v in exam.score(row,order,arm).items():
            if isinstance(v,list):
                record[key] = v
            else:
                estimates.setdefault(key,[]).append(v)
                record[key] = v[0].item()
        trials.append(record)
    results = {}
    for k,vs in estimates.items():
        y = np.stack(vs,1)
        results[k] = (users*y).sum(1)
        if k in ('joint','agreement','joint_new','agreement_new','start','end','early','gain',
                 'worst','old_gain','learned','held','stable','n80'):
            results['loose_'+k] = (loose*y).sum(1)
            for t in (1,2):
                ix = orders[:,1]==t
                results[sim.TASKS[t]+'_'+k] = 2*(users[:,ix]*y[:,ix]).sum(1)
    details = dict(updates=sum(r['updated'] for r in rows),step=float(np.mean([r['steps'] for r in rows])),
                   anchors=sum(r['fixed'] for r in rows),drift=max(r['drift'] for r in rows),
                   peak=max(r['peak'] for r in rows),last=max(r['final'] for r in rows),
                   source_size=max(r['source_size'] for r in rows),newton=max(r['newton'] for r in rows),
                   residual=float(np.mean([r['residual'] for r in rows])))
    if arm in LIVE:
        audit = np.array([r['audit'] for r in rows]).transpose(1,0,2)
        details['actual'] = {}
        for name,parts in zip(('source_action','action','return','paid'),
                              (*audit,np.array([r['answers'] for r in rows])),strict=True):
            n = users@(parts!=0).sum(1)
            require(n.min()>0,'audit denominator')
            results[name] = (users@(parts==1).sum(1))/n
            details['actual'][name] = [int((parts==1).sum()),int((parts!=0).sum()),int(parts.size)]
    return results,trials,details


def earlier() -> set:
    ids = historical()
    for path in (sim.old.teacher.old.OUT,sim.old.teacher.OUT,DATA/'prism_engine_pilot_games.json',sim.old.OUT):
        raw = json.loads(path.read_text())
        for group in raw['tests'].values():
            for e in group:
                ids.update(board_keys(e['history'],(len(e['history']),)))
        for s in raw['streams'].values():
            for branch in s['paths'].values():
                for g in branch:
                    ids.update(board_keys(g['history'],AT))
    return ids


def gates(diff: dict, estimates: dict) -> dict:
    return dict(package=diff['legacy']['joint'][1]>0 and diff['legacy']['agreement'][1]>-.01
                and diff['legacy']['end'][1]>0,
                residual=diff['plain']['joint'][1]>0 and diff['plain']['agreement'][1]>-.01
                and diff['plain']['end'][1]>-.01,
                early=all(diff[k]['early'][1]>0 for k in ('cold','matched')),
                continued=estimates['main']['gain'][1]>0,noninferior=diff['full']['end'][1]>-.01)


def main() -> None:
    started = perf_counter()
    raw = json.loads(sim.OUT.read_text())
    require(raw['inputs']==sim.manifest(),'manifest')
    streams = [raw['streams'][str(seed)] for seed in sim.SEEDS]
    orders = np.array([s['order'] for s in streams])
    rows = {a:[] for a in ARMS}
    live = set()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for entries,boards in pool.map(fit,zip(sim.SEEDS,streams,strict=True)):
            for arm in ARMS:
                rows[arm].append(entries[arm])
            live.update(boards)
    users,loose,cases = draw(orders)
    exam = Exam(raw['tests'],cases)
    prior = earlier()
    require(len(exam.boards)==3*sim.N and not exam.boards&(live|prior),'reused board')
    result = dict(raw=digest(sim.OUT),code=digest(ROOT/'experiments/pier_engine_score.py'),
                  seeds=sim.SEEDS,orders=orders.tolist(),seconds=raw['seconds'],replicates=B,
                  live=len(live),held=len(exam.boards),prior=len(prior),
                  strict=exam.denom[:,0].tolist(),opposite=int(exam.opp.sum()),agree=int(exam.agree.sum()),
                  games={},estimates={},details={},trials={},difference={})
    for mode in (*sim.SOURCE,*LIVE):
        gs = [g for s in streams for g in s['paths'][mode]]
        events = [e for g in gs for e in g['events']]
        paid = sum(e['buy'] for e in events)
        audit = sum(g['review'] for g in gs)*8
        require(paid+audit==sum(e['ranks'] is not None for e in events),'ledger')
        result['games'][mode] = dict(complete=len(gs),black=sum(g['score']>0 for g in gs),
                                     paid=paid,audit=audit,skipped=len(events)-paid-audit)
    for arm,group in rows.items():
        values,trials,info = metrics(group,orders,exam,arm,users,loose)
        result['details'][arm] = info
        result['estimates'][arm] = {k:interval(v) for k,v in values.items()}
        result['trials'][arm] = trials
        if arm=='main':
            first = values
        else:
            result['difference'][arm] = {k:interval(first[k]-v) for k,v in values.items()}
        if arm=='cold':
            result['difference']['public'] = {k:interval(first[k]-values['start'])
                                              for k in ('start','early','end')}
        print(arm,*[interval(values[k]) for k in ('joint','agreement','end')],flush=True)
    result['passed'] = gates(result['difference'],result['estimates'])
    save(OUT,result)
    print(result['passed'],perf_counter()-started)


if __name__=='__main__':
    main()
