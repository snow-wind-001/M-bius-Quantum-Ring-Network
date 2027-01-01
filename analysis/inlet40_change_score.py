"""Grade true temporal changes. None of these extra responses can train or stop a student."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from analysis import inlet40_score as first
from analysis.estuary38_stats import _interval, summarize, _cells, _validate
from experiments import inlet40_change as run, inlet40_change_panel as panel
from mqr.studies.inlet40_change import (
    ARMS, D, L, PRIOR, R, Change, SnapshotRing, fields, menu, require, views,
)

ref = first.scoring
OUT = run.env.DATA/'inlet40_change_score.json'
ROUTES = ('now','true','qwen','selected_lexical','selected_qwen')


def exam_for(records: list) -> tuple:
    """Return independent public features, teacher comparisons and overlap keys."""
    _,_,ties,seen = ref.ref.make_exam(records)
    x = np.empty((9,360,16,D))
    truth = np.empty((9,360,120),bool)
    equal = np.zeros_like(truth)
    for j,row in enumerate(records):
        ring = SnapshotRing(True)
        board,delay = run.env.GoBoard(10),ref.ref.Delay(8,True)
        for n,p in enumerate(row['history'],1):
            board.play(p)
            delay.push(p)
            if n>=8 and n%4==0:
                ring.push(board,delay)
        raw = np.array(row['ownership'],np.int64)
        maps = np.stack([fields(ring.read(t)[0]) for t in range(3)])
        pts = row['points']
        for i,(t,s) in enumerate(run.env.AXES):
            x[i,j] = views(maps,(t,s),pts)
            if j%40==0:
                np.testing.assert_array_equal(x[i,j],menu(ring,(t,s),pts))
            target = run.OPS[s,pts]@(raw[0]-raw[t] if t else raw[0])
            equal[i,j] = target[R]==target[L]
            truth[i,j] = np.where(equal[i,j],ties[j],target[R]>target[L])
    return x,truth,equal,seen


class Track:
    """Record the student before feedback, at each accepted payment and at all later lessons."""

    def __init__(self, tasks: list, shadow: str | None=None):
        self.keys = [t[1] for t in tasks]
        self.model = Change(shadow) if shadow else None
        self.anchors = []
        self.paths = []
        self.archive = []
        self.slack = []

    def record(self, i: int, phase: str, learner: Change, *args) -> None:
        s = self.model or learner
        if phase=='begin':
            if self.model:
                s.begin(self.keys[i])
            self.paths.append([s.w.copy()])
        elif phase=='paid':
            if self.model:
                s.update(*args)
            self.paths[i].append(s.w.copy())
            for key,z,floor in self.anchors:
                self.slack.append(z@s.recall(key)-1.5*floor)
        elif phase=='end':
            if self.model:
                s.seal()
            self.archive.append([s.recall(k) for k in self.keys[:i+1]])
            _,z,m = s.read(self.keys[i])
            if m>1.e-9:
                self.anchors.append((self.keys[i],z,m))
        else:
            raise ValueError(phase)


def grade(trace: Track,tasks: list,exam: tuple,route: str='online') -> dict:
    """Count prediction hits per opening, charging only actual in-stream answers."""
    x,truth,_,_ = exam
    hits = np.empty((9,17,120),np.uint16)
    old = np.zeros((9,9,120),np.uint16)
    end = []
    for i,(target,_,routes) in enumerate(tasks):
        query = routes['online']
        if route=='now':
            query = (0,query[1])
        elif route=='true':
            query = target
        elif route!='prior':
            query = routes[route]
        view = x[run.env.AXES.index(query)]
        key = truth[run.env.AXES.index(target)]
        w = np.stack(trace.paths[i]+[r[i] for r in trace.archive[i:]])
        if route=='prior':
            w[:] = PRIOR
        end.append(w[len(trace.paths[i])-1])
        scores = (view.reshape(-1,D) @ w.T).T.reshape(len(w),360,16)
        right = ((scores[:,:,R]-scores[:,:,L])>1.e-12)==key
        count = right.reshape(len(w),120,360).sum(-1)
        n = len(trace.paths[i])
        hits[i,:n] = count[:n]
        hits[i,n:] = count[n-1]
        old[i:,i] = count[n:]
        np.testing.assert_array_equal(hits[i,-1],old[i,i])
        if route=='online':
            a = view @ w[n-1]
            require(np.sum(((a[:,R]-a[:,L])>1.e-12)==key)==int(count[n-1].sum()),'direct score')
    paid = np.array([len(x)-1 for x in trace.paths])
    if route=='prior':
        paid.fill(0)
    return dict(paid=paid,hits=hits,old=old,end=np.stack(end))


def marks(chunk: tuple) -> list:
    seeds,keys = chunk
    exam = exam_for(panel.load())
    data = []
    for seed in seeds:
        logs = run.run.load(seed,keys,run.DIR)
        tasks = run.syllabus(seed)
        tracks = {m:Track(tasks) for m in ARMS}
        for name,mode in [('free','free'),('same','solo'),('metric_reset','weights')]:
            tracks[name] = Track(tasks,mode)
        for m in ARMS:
            def record(*args):
                tracks[m].record(*args)
                if m=='bank':
                    for k in ('free','same','metric_reset'):
                        tracks[k].record(*args)
            run.rollout(seed,m,saved=logs[m],observer=record)
            for g in logs[m]['games']:
                ref.verify_game(g,exam)
        direct = Track(tasks)
        run.rollout(seed,'bank',saved=logs['bank'],direct=True,observer=direct.record)
        for a,b in zip(direct.paths+direct.archive,tracks['bank'].paths+tracks['bank'].archive,strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-8,rtol=0.)
        row = {m:grade(trace,tasks,exam) for m,trace in tracks.items()}
        for m in (*ROUTES,'prior'):
            row[m] = grade(tracks['bank'],tasks,exam,m)
        for m,tr in tracks.items():
            errors = sum(z< -1.e-8 for z in tr.slack)
            require(m=='free' or errors==0,'old margin violation')
            row[m]['guard'] = np.array([len(tr.anchors),len(tr.slack),errors],np.int64)
        for m in ('weights','solo'):
            np.testing.assert_array_equal(row['bank']['hits'][0],row[m]['hits'][0])
        data.append(row)
        print(seed,flush=True)
    return data


def breakdown(arrays: dict, t: np.ndarray, draws: int=2500) -> dict:
    """Same bootstrap, split real current and historical comparisons before pooling."""
    arms,n,b = _validate(arrays)
    rng = np.random.default_rng(380013)
    def weights(size):
        return np.vstack([np.ones(size),rng.multinomial(size,np.full(size,1./size),draws)])
    people,boards = weights(n),weights(b)
    out = {}
    for name,mask in [('change',t>0),('level',t==0)]:
        assert np.all(mask.sum(1)==mask.sum(1)[0])
        means = {}
        for m,arm in arms.items():
            selected = []
            for i in range(0,len(people),64):
                ix = slice(i,i+64)
                c = _cells(arm,boards[ix])
                vals = np.stack([c[k] for k in ('cost','end','held','stable','start')],-1)
                selected.append(((mask*people[ix,:,None])[...,None]*vals).sum((1,2))/mask.sum())
            means[m] = np.concatenate(selected)
        def summary(x):
            return {k:_interval(y) for k,y in zip(('cost','end','held','stable','start'),x.T)}
        out[name] = {m:dict(own=summary(v),gap=summary(means['bank']-v)) for m,v in means.items()}
    return out


def main() -> None:
    keys = run.inputs()
    _,truth,equal,seen = exam_for(panel.load())
    for load in (run.judge.load,run.base.scene.load,ref.panel.load,first.sound39_life_panel.load,
                 first.sound39_confirm_panel.load,first.panel.load):
        require(not ref.ref.make_exam(load())[-1].intersection(seen),'exam overlap')
    with ProcessPoolExecutor(3) as pool:
        jobs = [(run.SEEDS[i:i+6],keys) for i in (0,6,12)]
        rows = [row for batch in pool.map(marks,jobs) for row in batch]
    arrays = {m:{k:np.stack([row[m][k] for row in rows]) for k in rows[0][m]} for m in rows[0]}
    result = summarize(arrays)
    result['gates'] = ref.ref.gates(result)
    result['beats_prior'] = result['difference']['prior']['late']['end'][1]>0.
    result['ties'] = equal.sum((1,2)).tolist()
    result['teacher_second'] = truth.sum((1,2)).tolist()
    tasks = [run.syllabus(s) for s in run.SEEDS]
    t = np.array([[a[0] for a,_,_ in course] for course in tasks])
    result['tasks'] = t.tolist()
    result['language'] = {k:sum(r[k]==a for c in tasks for a,_,r in c)
                          for k in ('online','qwen','selected_lexical','selected_qwen')}
    result['split'] = breakdown(arrays,t)
    logs = [run.run.load(seed,keys,run.DIR) for seed in run.SEEDS]
    result['ledger'] = {m:ref.account(logs,m) for m in ARMS}
    for m,bill in result['ledger'].items():
        for review,name in [(True,'review_calls'),(False,'training_calls')]:
            bill[name] = sum(e['calls'] for l in logs for g in l[m]['games'] if g['review']==review
                             for e in g['events'])
    result['guards'] = {m:dict(zip(('registered','checks','breached'),a['guard'].sum(0).tolist()))
                        for m,a in arrays.items() if 'guard' in a}
    result['exam_states'] = len(seen)
    result['cases'] = {str(s):ref.ref.digest(run.DIR/f'{s}.json') for s in run.SEEDS}
    result['exam'] = ref.ref.digest(panel.BANK)
    first.save(OUT,result,arrays)
    print(result['gates'],result['beats_prior'])


if __name__=='__main__':
    main()
