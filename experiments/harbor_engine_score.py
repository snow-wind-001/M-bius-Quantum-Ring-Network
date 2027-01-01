"""E34. Audit all purchases, reconstruct updates, and resample students and held-out prefixes."""
from __future__ import annotations

from copy import deepcopy
import json
import random
from time import perf_counter

import numpy as np

from experiments import harbor_engine as sim
from experiments.arc_engine_score import interval, times
from experiments.arc_engine_log_score import boards as board_keys
from experiments.dune_engine import AT, DATA, ROOT, digest, require
from experiments.loom_engine_score import B, historical
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import L, R
from mqr.studies.harbor_engine import COLD, Field, features, operator, proposal, select
from mqr.studies.loom_engine import Learner, extend
from mqr.studies.tidal_engine import GoBoard, Delay, public

OUT = DATA/'harbor_engine.json'
ARMS = (*sim.ARMS,'matched','copy','free','nohistory','tiny','wrong')


def prepare(seed: int, stream: dict, positions: set) -> dict:
    """Regenerate the menus, views and actions from logged prefixes."""
    paths = {}
    require(stream['order']==sim.order(seed), 'unexpected order')
    for arm,games in stream['paths'].items():
        paths[arm] = []
        for j,g in enumerate(games,0 if arm=='common' else 14):
            require((g['task'],g['domain'],g['review'])==
                    sim.teacher.lesson(seed,j,stream['order']),'assignment')
            history = g['history']
            require(g['j']==j and history[-2:]==[100,100] and len(g['events'])==8,'finish')
            b,d = GoBoard(10),Delay(8)
            views = []
            for t,p in enumerate(history[:AT[-1]+1]):
                if t in AT:
                    k = AT.index(t)
                    e = g['events'][k]
                    pool = e['pool']
                    rng = random.Random(1050000000+1000*seed+10*j+k)
                    require(sim.menu(b,rng,32)==pool and pool[e['pick']]==p,'move')
                    require(e['buy']==sim.paid(j,k,arm),'purchase')
                    require((e['ranks'] is not None)==(e['buy'] or g['review']),'verdict')
                    require(e['buy'] or e['step']==0.,'unbilled update')
                    if e['ranks'] is not None:
                        v = e['ranks']
                        require(len(v)==16 and set(v)==set(range(max(v)+1)) and
                                all(type(y) is int for y in v),'card')
                    require(d.rows==[1+a for a in history[t-8:t][::-1]],'delay')
                    positions.add(tuple(b.board))
                    if g['task']:
                        x = features(b,d)
                        views.append([None,x[pool],operator(x,2)[pool]])
                    else:
                        views.append([extend(public(b,d,pool[:2])[0][pool])])
                b.play(p)
                d.push(p)
            paths[arm].append((g,views))
    return paths


def replay(mode: str, order: list, paths: dict, policy: Learner) -> dict:
    """Shadow learners share only the active trajectory and the purchased labels."""
    d = {'nohistory':38,'tiny':8}.get(mode,50)
    model = Field(d)
    live = mode in sim.ARMS
    separate = mode in COLD or mode=='copy'
    audit,steps,curve = [],[],[]
    changed = 0
    source_task,_,target = order
    path = paths['common']+paths[mode if live else 'active']
    for j,(g,views) in enumerate(path):
        if j==14:
            source = model.w.copy()
            model.transition(mode)
            curve.append(model.w.copy())
            updates = model.updates
        if g['review']:
            audit.append([])
        task = g['task']
        for e,v in zip(g['events'],views,strict=True):
            ix = list(range(16))
            if task==0:
                x,w = v[0],policy.w
            else:
                op = source_task if mode=='wrong' else task
                x = v[op][...,:d]
                w = source if j==21 and separate else model.w
            pick,margin = proposal(x,w,e['pool'])
            if live:
                require((pick,margin)==(e['pick'],e['margin']),'prediction')
                if mode=='active' and task==target and e['buy']:
                    ix = select(v[source_task]@source,x@model.w)
                    changed += len(set(ix)-set(range(16)))
                require(e['ix']==ix,'selection')
            if g['review']:
                a,b = e['ranks'][:2]
                audit[-1].append((2*pick-1)*(int(b>a)-int(a>b)))
            if e['buy']:
                learner = model if task else policy
                step = learner.learn(x[e['ix']],e['ranks'])
                if live:
                    require(e['step']==step,'update')
                if task==target:
                    steps.append(step)
                    curve.append(model.w.copy())
    require(len(steps)==(24 if mode=='full' else 12) and len(audit)==5,'budget')
    extra = source.nbytes if separate or mode=='active' else 0
    return dict(w=np.stack(curve),source=source,steps=steps,updated=model.updates-updates,
                anchors=len(model.fixed),drift=model.drift,policy=policy.size(),extra=extra,
                peak=model.peak,final=model.size(),changed=changed,audit=np.array(audit))


class Exams:
    """Common blind panels, with three domains grouped by opening."""
    def __init__(self, data: dict, draws: np.ndarray):
        rows,xs = [],[]
        self.boards = set()
        for i in range(sim.N):
            for row in data[str(i)]:
                rows.append(row)
                history = row['history']
                require(len(history)==AT[1+i%7] and history[:8]==data[str(i)][0]['history'][:8],
                        'opening')
                b,d = GoBoard(10),Delay(8)
                for p in history:
                    b.play(p)
                    d.push(p)
                self.boards.add(tuple(b.board))
                x = features(b,d)
                points = row['choices']
                require(len(set(points))==16 and set(points)<=set(b.legal_moves(include_pass=False)),
                        'illegal test menu')
                xs.append([x[points],operator(x,2)[points]])
        x = np.asarray(xs)
        self.x = [None,x[:,0].copy(),x[:,1].copy()]
        indices = np.array([r['choices'] for r in rows])
        ranks = np.array([r['ranks'] for r in rows])
        self.ties = indices[:,R]<indices[:,L]
        self.y = np.sign(ranks[:,:,R]-ranks[:,:,L]).transpose(1,0,2).copy()
        self.opposite = self.y[1]*self.y[2]<0
        self.draws = draws
        self.den = self.draw((self.y!=0).sum(2))
        self.conflict_n = self.draw(self.opposite.sum(1)[None,:])[0]
        require(self.conflict_n.min()>0 and self.den.min()>0,'denominator')

    def draw(self, counts: np.ndarray) -> np.ndarray:
        return counts.reshape(len(counts),sim.N,3).sum(2) @ self.draws.T

    def choice(self, task: int, w: np.ndarray) -> np.ndarray:
        """Return [snapshot,board,pair] decisions from linear scores."""
        d = w.shape[1]
        matrix = self.x[task][:,:,:d].reshape(-1,d)
        values = (w @ matrix.T).reshape(len(w),-1,16)
        margin = values[:,:,R]-values[:,:,L]
        return (margin>0.)|((margin==0.)&self.ties)

    def rates(self, p: np.ndarray, task: int) -> np.ndarray:
        ok = (p==(self.y[task]>0)) & (self.y[task]!=0)
        return self.draw(ok.sum(2))/self.den[task]

    def score(self, row: dict, order: list, mode: str) -> dict:
        s,_,t = order
        w = row['w']
        new = self.choice(s if mode=='wrong' else t,w)
        curve = self.rates(new,t)
        separate = mode in COLD or mode=='copy'
        old = self.choice(s,row['source'][None,:] if separate else w)
        retained = self.rates(old,s)
        target_ok = (new[[0,-1]]==(self.y[t]>0))&self.opposite
        both = target_ok & (old[[0,-1]]==(self.y[s]>0))
        conflict,joint = (self.draw(z.sum(2))/self.conflict_n for z in (target_ok,both))
        n80,stable = passage(curve.T)
        return dict(start=curve[0],early=curve[1:9].mean(0),end=curve[-1],gain=curve[-1]-curve[0],
                    early_gain=curve[1:9].mean(0)-curve[0],n80=n80,stable=stable,
                    reached=n80<25,held=stable<25,initial=n80==0,zero=stable==0,
                    paid_held=(stable>0)&(stable<25),source=retained[0],retained=retained[-1],
                    worst=retained[0]-retained.min(0),old_gain=retained[-1]-retained[0],
                    conflict=conflict[-1],joint=joint[-1],initial_conflict=conflict[0],
                    initial_joint=joint[0],curve=curve[:,0].tolist(),old_curve=retained[:,0].tolist())


def passage(rate: np.ndarray) -> tuple:
    """A common failure marker 25 under both budgets."""
    return tuple(np.where(x==rate.shape[1],25,x) for x in times(rate))


def draw(orders: np.ndarray) -> tuple:
    rng = np.random.default_rng(347144)
    users = np.ones((B+1,len(orders)))
    for t in (1,2):
        ix = np.flatnonzero(orders[:,2]==t)
        require(len(ix)==6,'balance')
        users[1:,ix] = rng.multinomial(6,np.full(6,1/6),B)
    loose = np.ones_like(users)
    loose[1:] = rng.multinomial(12,np.full(12,1/12),B)
    boards = np.ones((B+1,sim.N))
    boards[1:] = rng.multinomial(sim.N,np.full(sim.N,1/sim.N),B)
    return users/12,loose/12,boards


def measures(rows: list, orders: np.ndarray, exam: Exams, mode: str,
             users: np.ndarray, loose: np.ndarray) -> tuple:
    metrics,trials = {},[]
    for row,order in zip(rows,orders,strict=True):
        scores = exam.score(row,order,mode)
        trial = {'target':int(order[-1])}
        for k,v in scores.items():
            if isinstance(v,list):
                trial[k] = v
            else:
                metrics.setdefault(k,[]).append(v)
                trial[k] = v[0].item()
        trials.append(trial)
    results = {}
    for k,v in metrics.items():
        mat = np.stack(v,1)
        results[k] = (users*mat).sum(1)
        if k in ('start','early','end','gain','early_gain','n80','stable','held','reached',
                  'zero','worst','joint','conflict'):
            results['loose_'+k] = (loose*mat).sum(1)
            for t,name in [(1,'point'),(2,'neighbor')]:
                ix = orders[:,2]==t
                results[name+'_'+k] = 2*(users[:,ix]*mat[:,ix]).sum(1)
    reviews = np.stack([r['audit'] for r in rows])
    info = dict(anchors=sum(r['anchors'] for r in rows),drift=max(r['drift'] for r in rows),
                step=float(np.mean([r['steps'] for r in rows])),updates=sum(r['updated'] for r in rows),
                peak=max(r['peak'] for r in rows),final=max(r['final'] for r in rows),
                extra=rows[0]['extra'],policy=rows[0]['policy'],changed=sum(r['changed'] for r in rows))
    if mode in sim.ARMS:
        info['audit'] = [dict(total=int(a.size),correct=int((a==1).sum()),strict=int((a!=0).sum()))
                         for a in reviews.transpose(1,0,2)]
        for j,key in enumerate(('source_action','policy_action','action','old_action','p_return')):
            x = reviews[:,j,:]
            results[key] = (users@(x==1).sum(1))/(users@(x!=0).sum(1))
    return results,trials,info


def main() -> None:
    start = perf_counter()
    raw = json.loads(sim.OUT.read_text())
    require(raw['inputs']==sim.inputs(),'manifest')
    streams = [raw['streams'][str(seed)] for seed in sim.SEEDS]
    orders = np.array([s['order'] for s in streams])
    rows = {a:[] for a in ARMS}
    positions = set()
    for seed,stream in zip(sim.SEEDS,streams,strict=True):
        prepared = prepare(seed,stream,positions)
        for mode in ARMS:
            p = Learner()
            p.changed = True
            rows[mode].append(replay(mode,stream['order'],prepared,p))
        print('checked',seed,flush=True)
    users,loose,boards = draw(orders)
    exam = Exams(raw['tests'],boards)
    earlier = historical()
    for path in (sim.teacher.old.OUT,sim.teacher.OUT,DATA/'prism_engine_pilot_games.json'):
        old = json.loads(path.read_text())
        for group in old['tests'].values():
            for e in group:
                earlier.update(board_keys(e['history'],(len(e['history']),)))
        for s in old['streams'].values():
            for branch in s['paths'].values():
                for g in branch:
                    earlier.update(board_keys(g['history'],AT))
    require(len(exam.boards)==3*sim.N and not exam.boards&(positions|earlier),'duplicate')
    result = dict(raw=digest(sim.OUT),code=digest(ROOT/'experiments/harbor_engine_score.py'),
                  seconds=raw['seconds'],seeds=sim.SEEDS,orders=orders.tolist(),replicates=B,
                  live=len(positions),held=len(exam.boards),prior=len(earlier),
                  strict=exam.den[:,0].tolist(),opposite=int(exam.opposite.sum()),
                  games={},estimates={},details={},trials={},difference={})
    for arm in ('common',*sim.ARMS):
        gs = [g for s in streams for g in s['paths'][arm]]
        events = [e for g in gs for e in g['events']]
        paid = sum(e['buy'] for e in events)
        audit = sum(g['review'] for g in gs)*8
        require(paid+audit==sum(e['ranks'] is not None for e in events),'ledger')
        result['games'][arm] = dict(complete=len(gs),black=sum(g['score']>0 for g in gs),
                                    paid=paid,audit=audit,skipped=len(events)-paid-audit)
    first = {}
    for mode,group in rows.items():
        metrics,trials,info = measures(group,orders,exam,mode,users,loose)
        result['details'][mode] = info
        result['estimates'][mode] = {k:interval(v) for k,v in metrics.items()}
        result['trials'][mode] = trials
        if mode=='active':
            first = metrics
        else:
            result['difference'][mode] = {k:interval(first[k]-v) for k,v in metrics.items()}
        if mode=='cold':
            result['difference']['public'] = {
                prefix+k:interval(first[prefix+k]-metrics[prefix+'start'])
                for prefix in ('','point_','neighbor_','loose_') for k in ('early','end','start')}
        print(mode,interval(metrics['early']),interval(metrics['end']),flush=True)
    diff = result['difference']
    result['passed'] = dict(early=all(diff[a]['early'][1]>0 for a in ('cold','matched','public')),
                            active=diff['passive']['end'][1]>0,
                            noninferior=diff['full']['end'][1]>-.015,
                            continued=interval(first['gain'])[1]>0)
    save(OUT,result)
    print(result['passed'],perf_counter()-start)


if __name__=='__main__':
    main()
