"""E38A. Replay real actions, hold the feedback fixed in counterfactuals and grade unseen boards."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from analysis.estuary38_stats import summarize
from experiments import estuary38_run as run
from mqr.studies.arc_engine import L,R,require
from mqr.studies.estuary38_student import Student, SnapshotRing, features
from mqr.studies.keel_agent import Delay

judge,env = run.judge, run.env
OUT = env.DATA/'estuary38_score.json'
NPZ = OUT.with_suffix('.npz')
EXTRA = ('same','free','offset','now','no_field')
ALL = (*run.ARMS,*EXTRA)


def digest(p) -> str:
    return sha256(p.read_bytes()).hexdigest()


def make_exam(records: list | None=None) -> tuple:
    """Public [9,360,16,3] inputs and corresponding hidden teacher features."""
    exam = judge.load() if records is None else records
    visible,teacher,points = [],[],[]
    seen,histories = set(),set()
    for row in exam:
        b,d,ring = env.GoBoard(10),Delay(8,True),SnapshotRing(True)
        pts = row['points']
        for k,p in enumerate(row['history'],1):
            b.play(p)
            d.push(p)
            if k>=8 and k%4==0:
                ring.push(b,d)
            if len(row['history'])-k in (0,4,8):
                histories.add(b.position_key())
        seen.add(b.position_key())
        require(all(b.is_legal(i) for i in pts),'exam menu')
        visible.append([features(ring,q,pts) for q in env.AXES])
        labels = []
        for t,j in env.AXES:
            field = judge.FILTERS[j,pts] @ np.array(row['ownership'][t])/1.e6
            labels.append(np.column_stack([judge.XY[pts],.9*field]))
        teacher.append(labels)
        points.append(pts)
    require(len(seen)==3*judge.N,'duplicate exam')
    x,y = [np.asarray(rows).transpose(1,0,2,3).copy() for rows in (visible,teacher)]
    pts = np.asarray(points)
    return x,y,pts[:,R]<pts[:,L],histories


def counts(x: np.ndarray,w: np.ndarray,truth: np.ndarray,tie: np.ndarray) -> np.ndarray:
    """Count hits in each three-style cluster, [readouts,120]."""
    z = (x.reshape(-1,3) @ w.T).T.reshape(len(w),-1,16)
    gap = z[:,:,R]-z[:,:,L]
    choose = np.where(abs(gap)<=1.e-12,tie,gap>0)
    return (choose==truth).reshape(len(w),judge.N,360).sum(2).astype(np.uint16)


class Trace:
    """Record only public readout trajectories. No exam features or labels during play."""

    def __init__(self, mode: str, keys: list):
        self.mode = mode
        self.student = Student('solo' if mode=='same' else mode) if mode in EXTRA else None
        self.keys = keys
        self.paths = []
        self.book = []
        self.anchors = []
        self.guards = []

    def observe(self,i,phase,student,*args):
        s = self.student or student
        if phase=='begin':
            if self.student:
                s.begin(self.keys[i])
            self.paths.append([s.mean()])
        elif phase=='paid':
            if self.student:
                delta,bit,ring,pts,pair,query = args
                if self.mode=='now':
                    x = features(ring,(0,query[1]),pts)
                    delta = x[pair[1]]-x[pair[0]]
                if self.mode=='no_field':
                    delta = delta.copy()
                    delta[-1] = 0.
                s.update(delta,bit)
            self.paths[i].append(s.mean())
            for key,a,level in self.anchors:
                self.guards.append(float(a@s.recall(key)-level))
        elif phase=='end':
            if self.student:
                s.seal()
            self.book.append([s.recall(k) for k in self.keys[:i+1]])
            _,a,b = s.book.read(self.keys[i])
            if b>1.e-10:
                self.anchors.append((self.keys[i],a,b))
        else:
            raise ValueError(phase)

    def check(self) -> dict:
        if self.mode!='free':
            require(min(self.guards,default=0.)>=-1.e-8,'old anchor failed')
        return dict(registered=len(self.anchors),checks=len(self.guards),
                    breached=sum(v< -1.e-8 for v in self.guards),lowest=min(self.guards,default=0.))


def replay(seed: int, logs: dict) -> tuple:
    tasks = judge.syllabus(seed)
    keys = [t[1] for t in tasks]
    traces = {m:Trace(m,keys) for m in ALL}
    def record(*args):
        for name in ('bank',*EXTRA):
            traces[name].observe(*args)
    run.rollout(seed,'bank',saved=logs['bank'],observer=record)
    simple = Trace('bank',keys)
    run.rollout(seed,'bank',saved=logs['bank'],direct=True,observer=simple.observe)
    for a,b in zip(traces['bank'].paths+traces['bank'].book,simple.paths+simple.book,strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-8,rtol=0.)
    run.rollout(seed,'solo',saved=logs['solo'],observer=traces['solo'].observe)
    return tasks,traces


def grade(trace: Trace, tasks: list, exam: tuple, lang: dict) -> dict:
    x,teacher,tie,_ = exam
    hits = np.empty((9,17,judge.N),np.uint16)
    old = np.zeros((9,9,judge.N),np.uint16)
    aux = []
    for i,(target,words,alternate,coeff) in enumerate(tasks):
        d = env.AXES.index(target)
        q = tuple(lang[k] for k in words)
        if trace.mode=='now':
            q = (0,q[1])
        view = x[env.AXES.index(q)]
        if trace.mode=='no_field':
            view = view.copy()
            view[:,:,-1] = 0.
        v = teacher[d] @ coeff
        truth = np.where(v[:,R]==v[:,L],tie,v[:,R]>v[:,L])
        w = np.array(trace.paths[i]+[r[i] for r in trace.book[i:]])
        marks = counts(view,w,truth,tie)
        n = len(trace.paths[i])
        hits[i,:n] = marks[:n]
        hits[i,n:] = marks[n-1]
        old[i:,i] = marks[n:]
        require(np.array_equal(hits[i,-1],old[i,i]),'inconsistent end')
        if trace.mode=='bank':
            fresh = env.AXES.index(tuple(lang[k] for k in alternate))
            alt = [counts(z,w[-1:],truth,tie).sum() for z in (x[fresh],x[q[1]],x[d])]
            # Intrinsic approximation limit of proxy with true private preference versus a spatial-only teacher.
            hand = view.copy()
            hand[:,:,-1] = 0.
            alt.extend(counts(z,coeff[None,:],truth,tie).sum() for z in (view,hand))
            aux.append(np.asarray(alt)/(360*judge.N))
    return dict(hits=hits,old=old,paid=np.array([len(p)-1 for p in trace.paths]),
                aux=aux,guard=trace.check())


def ledger(logs: list, exam: tuple) -> dict:
    report = {}
    for mode in run.ARMS:
        games = [g for r in logs for g in r[mode]['games']]
        overlap = 0
        review,asked = [],[]
        times,guide,train,steps = [],[],[],[]
        for game in games:
            b = env.GoBoard(10)
            for j,p in enumerate(game['history']):
                if j>=8 and j%4==0 and j<=48:
                    overlap += int(b.position_key() in exam[3])
                b.play(p)
            require(b.game_over and b.move_history[-2:]==[100,100],'game end')
            for e in game['events']:
                times.append(e['ns'][0])
                if game['review'] or e['buy']:
                    guide.append(e['ns'][1])
                    (review if game['review'] else asked).append(int(e['act']==e['bit']))
                else:
                    require(e['bit'] is None,'unpaid bit')
                if e['buy']:
                    train.append(e['ns'][2])
                    steps.append(e['change'])
        steps = np.asarray(steps)
        def stats(v):
            return [float(np.mean(v)),*np.percentile(v,[50,95]).tolist()]
        report[mode] = dict(n=len(games),actions=len(times),overlap=overlap,
            review=[sum(review),len(review)],paid=[sum(asked),len(asked)],
            adjusted=int((steps[:,2]!=0).sum()),rejected=int((steps[:,2]<0).sum()),
            nonzero=int((steps[:,0]>1.e-12).sum()),local=stats(steps[:,0]),shared=stats(steps[:,1]),
            decision_ns=stats(times),guide_ns=stats(guide),learn_ns=stats(train),
            peak=max(r[mode]['peak'] for r in logs),last=max(r[mode]['end'] for r in logs))
    return report


def gates(stats: dict) -> dict:
    ref = stats['difference']['solo']
    late = ref['late']
    low = stats['common_low']['solo']['late']
    return dict(cost=late['cost'][2]<0.,trend=ref['late_minus_early']['cost'][2]<0.,
                total=stats['cumulative']['solo'][-1][2]<0.,accuracy=late['end'][1]>-.01,
                held=late['held'][1]>=-.05-1.e-12,old=ref['all']['worst'][2]<.005,
                gain=stats['estimate']['bank']['late']['gain'][1]>0.,speed=late['stable'][2]<0.,
                joint=bool(low['n'] and low['valid_draws'] and low['difference']['stable'][2]<0.))


def main() -> None:
    lock = run.inputs()
    language = env.lang.load()
    exam = make_exam()
    logs,rows,files = [],[],{}
    for seed in judge.SEEDS:
        log = run.load(seed,lock)
        tasks,paths = replay(seed,log)
        result = {m:grade(paths[m],tasks,exam,language) for m in ALL}
        require(np.array_equal(result['bank']['hits'][:,0],result['solo']['hits'][:,0]),'start')
        rows.append(result)
        logs.append(log)
        files[str(seed)] = digest(run.DIR/f'{seed}.json')
        print(seed,flush=True)
    groups = {m:{k:np.stack([r[m][k] for r in rows]) for k in ('hits','old','paid')} for m in ALL}
    stats = summarize(groups)
    stats['gates'] = gates(stats)
    stats['ledger'] = ledger(logs,exam)
    stats['guards'] = {m:{k:sum(r[m]['guard'][k] for r in rows)
                          for k in ('registered','checks','breached')} for m in ALL}
    aux = np.asarray([r['bank']['aux'] for r in rows])
    stats['diagnostics'] = dict(zip(('reword','current','truth_query','private_known','only_xy'),
                                    aux.mean((0,1)).tolist(),strict=True))
    stats['cases'] = files
    stats['exams'] = {p.name:digest(p) for p in sorted(judge.BANK.glob('*.json'))}
    stats['exam_states'] = len(exam[-1])
    payload = {f'{m}_{k}':v for m,row in groups.items() for k,v in row.items()}
    payload['aux'] = aux
    if NPZ.exists():
        with np.load(NPZ,allow_pickle=False) as src:
            for k,v in payload.items():
                np.testing.assert_array_equal(src[k],v)
    else:
        with NPZ.open('xb') as f:
            np.savez_compressed(f,**payload)
    stats['arrays'] = digest(NPZ)
    if OUT.exists():
        require(stats==json.loads(OUT.read_bytes()),'score mismatch')
    else:
        with OUT.open('x') as f:
            json.dump(stats,f,allow_nan=False,indent=1)
    print(stats['gates'])


if __name__=='__main__':
    main()
