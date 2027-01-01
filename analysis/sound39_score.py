"""E39 paired histories, factorial interventions, protection and reciprocal evidence replay."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from analysis import estuary38_score as ref
from analysis.estuary38_cross import paired
from analysis.sound39_stats import summarize
from experiments import sound39_panel as panel, sound39_run as run
from mqr.studies.sound39_student import ARMS, Pupil, SnapshotRing, menu_data, require

env = run.env
L,R = ref.L,ref.R
EXTRA = ('same','static','map_only','free','now','no_field')
ALL = (*ARMS,*EXTRA,'cross')
OUT = env.DATA/'sound39_score.json'
NPZ = OUT.with_suffix('.npz')
DIR = env.DATA/'sound39_counts'
SOURCE = Path(__file__)


def build_exam(records: list) -> tuple:
    """[9,360,16,6] public features, [9,360,16,3] private teacher and tie/overlap keys."""
    old,teacher,tie,positions = ref.make_exam(records)
    x = np.empty((*old.shape[:-1],6))
    for j,record in enumerate(records):
        ring = SnapshotRing(True)
        b,d = env.GoBoard(10),ref.Delay(8,True)
        for i,p in enumerate(record['history'],1):
            b.play(p)
            d.push(p)
            if i>=8 and i%4==0:
                ring.push(b,d)
        for k,q in enumerate(env.AXES):
            x[k,j] = menu_data(ring,q,record['points'])
    np.testing.assert_allclose(x[...,:3],old,atol=1.e-13,rtol=0.)
    return x,teacher,tie,positions


def expanded(w: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """Absorb E38C scale into a linear [6] readout on the observed features."""
    return np.r_[w[:2],2.*w[2]*mix]


class Capture:
    """Follow all purchased states, including non-purchasing policies' old-task checks."""

    def __init__(self, mode: str, keys: list):
        self.mode,self.keys = mode,keys
        self.paths,self.archive,self.anchors,self.gaps = [],[],[],[]
        self.shadow = None
        if mode not in ARMS:
            name = dict(same='solo',cross='bank',no_field='bank',now='bank').get(mode,mode)
            self.shadow = Pupil(name)

    def record(self, i: int, phase: str, real: Pupil, *args) -> None:
        s = self.shadow or real
        if phase=='begin':
            if self.shadow:
                s.begin(self.keys[i])
            self.paths.append([])
        elif phase=='paid':
            if self.shadow:
                delta,bit,ring,points,pair,q = args
                if self.mode=='now':
                    x = menu_data(ring,(0,q[1]),points)
                    delta = x[pair[1]]-x[pair[0]]
                elif self.mode=='no_field':
                    delta = delta.copy()
                    delta[2:] = 0.
                s.update(delta,bit)
            self.gaps.extend(float(a@s.recall(key)-level) for key,a,level in self.anchors)
        elif phase=='end':
            if self.shadow:
                s.seal()
            self.archive.append([expanded(s.recall(k),s.maps[k]) for k in self.keys[:i+1]])
            _,a,b = s.book.read(self.keys[i])
            if b>1.e-10:
                self.anchors.append((self.keys[i],a,b))
            return
        else:
            raise ValueError(phase)
        self.paths[i].append(expanded(s.mean(),s.maps[self.keys[i]]))

    def guard(self) -> np.ndarray:
        bad = sum(v< -1.e-8 for v in self.gaps)
        require(self.mode=='free' or bad==0,'guard broken')
        return np.array([len(self.anchors),len(self.gaps),bad],np.int64)


def replay(seed: int, logs: dict, tasks: list) -> dict:
    keys = [t[1] for t in tasks]
    traces = {m:Capture(m,keys) for m in ALL}
    for arm in ARMS:
        others = EXTRA if arm=='bank' else ('cross',) if arm=='solo' else ()
        def notify(*args):
            for m in (arm,*others):
                traces[m].record(*args)
        run.rollout(seed,arm,saved=logs[arm],observer=notify)
    direct = Capture('bank',keys)
    run.rollout(seed,'bank',saved=logs['bank'],observer=direct.record,direct=True)
    for section in ('paths','archive'):
        for a,b in zip(getattr(direct,section),getattr(traces['bank'],section),strict=True):
            np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-8)
    return traces


def counts6(x: np.ndarray, w: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """One hit count per readout and public opening, first action resolves ties."""
    scores = (x.reshape(-1,6) @ w.T).T.reshape(len(w),-1,16)
    answers = (scores[:,:,R]-scores[:,:,L])>1.e-12
    return (answers==truth).reshape(len(w),120,360).sum(2).astype(np.uint16)


def mark(trace: Capture, tasks: list, exam: tuple, lang: dict) -> dict:
    x,teacher,tie,_ = exam
    hits = np.empty((9,17,120),np.uint16)
    old = np.zeros((9,9,120),np.uint16)
    aux = []
    for i,(target,words,_,private) in enumerate(tasks):
        t,j = [lang[k] for k in words]
        view = x[env.AXES.index((0 if trace.mode=='now' else t,j))]
        y = teacher[env.AXES.index(target)]
        v = y @ private
        truth = np.where(v[:,R]==v[:,L],tie,v[:,R]>v[:,L])
        w = np.stack(trace.paths[i]+[row[i] for row in trace.archive[i:]])
        if trace.mode=='no_field':
            w[:,2:] = 0.
        counts = counts6(view,w,truth)
        n = len(trace.paths[i])
        hits[i,:n] = counts[:n]
        hits[i,n:] = counts[n-1]
        old[i:,i] = counts[n:]
        np.testing.assert_array_equal(hits[i,-1],old[i,i])
        pure = y[:,:,:2] @ private[:2]
        conflict = truth!=(pure[:,R]>pure[:,L])
        u = view @ w[n-1]
        right = (u[:,R]-u[:,L]>1.e-12)==truth
        assert right.sum()==hits[i,-1].sum()
        aux.append([int(conflict.sum()),int((right&conflict).sum())])
    return dict(hits=hits,old=old,paid=np.array([len(p)-1 for p in trace.paths]),
                guard=trace.guard(),conflict=np.array(aux),end=np.stack([p[-1] for p in trace.paths]))


def provenance(seed: int) -> str:
    return '/'.join(ref.digest(p) for p in (SOURCE,run.DIR/f'{seed}.json',panel.BANK))


def verify_game(log: dict, exam: tuple) -> None:
    b = env.GoBoard(10)
    for j,p in enumerate(log['history']):
        if 8<=j<=48 and j%4==0:
            require(b.position_key() not in exam[-1],'overlap')
        b.play(p)
    require(b.game_over and b.move_history[-2:]==[100,100],'unfinished')


def one(job: tuple) -> int:
    seeds,keys = job
    exam = build_exam(panel.load())
    for seed in seeds:
        logs = run.run.load(seed,keys,run.DIR)
        tasks = run.scene.tasks(seed)
        traces = replay(seed,logs,tasks)
        lang = env.lang.load()
        for arm in ARMS:
            for game in logs[arm]['games']:
                verify_game(game,exam)
        rows = {m:mark(t,tasks,exam,lang) for m,t in traces.items()}
        for row in rows.values():
            np.testing.assert_array_equal(row['hits'][:,0],rows['bank']['hits'][:,0])
        arrays = {f'{m}_{k}':v for m,r in rows.items() for k,v in r.items()}
        path = DIR/f'{seed}.npz'
        if not path.exists():
            with path.open('xb') as f:
                np.savez_compressed(f,**arrays,signature=provenance(seed))
        else:
            with np.load(path,allow_pickle=False) as z:
                assert z['signature']==provenance(seed)
                for k,v in arrays.items():
                    np.testing.assert_array_equal(v,z[k])
        print('scored',seed,flush=True)
    return len(seeds)


def account(logs: list, name: str) -> dict:
    games = [g for data in logs for g in data[name]['games']]
    paid,review,clock,guide,train,step = [],[],[],[],[],[]
    for game in games:
        for row in game['events']:
            clock.append(row['ns'][0])
            if game['review'] or row['buy']:
                guide.append(row['ns'][1])
                (review if game['review'] else paid).append(int(row['bit']==row['act']))
            else:
                assert row['bit'] is None
            if row['buy']:
                train.append(row['ns'][2])
                step.append(row['change'])
    step = np.asarray(step)
    def summary(a):
        return [float(np.mean(a)),*np.percentile(a,[50,95]).tolist()]
    weights = np.array([[lesson['weights'] for lesson in d[name]['lessons']] for d in logs])
    return dict(games=len(games),actions=len(clock),paid=[sum(paid),len(paid)],
                review=[sum(review),len(review)],adjusted=int((step[:,2]>0).sum()),
                rejected=int((step[:,2]<0).sum()),nonzero=int((step[:,0]>1.e-12).sum()),
                local=summary(step[:,0]),shared=summary(step[:,1]),decision_ns=summary(clock),
                guide_ns=summary(guide),learn_ns=summary(train),weights=weights.mean(0).tolist(),
                peak=max(d[name]['peak'] for d in logs),last=max(d[name]['end'] for d in logs))


def combine(keys: dict) -> None:
    arrays = []
    for seed in run.SEEDS:
        with np.load(DIR/f'{seed}.npz',allow_pickle=False) as z:
            assert z['signature']==provenance(seed)
            arrays.append({k:z[k] for k in z.files if k!='signature'})
    whole = {k:np.stack([a[k] for a in arrays]) for k in arrays[0]}
    payload = {m:{k:whole[f'{m}_{k}'] for k in ('paid','old','hits')} for m in ALL}
    result = summarize(payload)
    result['gates']['field'] = (result['estimate']['no_field']['late']['end'][0]<.8
                                 and result['difference']['no_field']['late']['end'][1]>0.)
    result['reciprocal'] = paired({k:payload[k] for k in ('bank','solo','same','cross')})
    logs = [run.run.load(s,keys,run.DIR) for s in run.SEEDS]
    result['ledger'] = {m:account(logs,m) for m in ARMS}
    exam = ref.make_exam(panel.load())
    for earlier in (ref.make_exam(),ref.make_exam(run.scene.load())):
        require(not exam[-1].intersection(earlier[-1]),'old exam overlap')
    result['exam_states'] = len(exam[-1])
    result['guards'],result['conflict'] = {},{}
    for m in ALL:
        guard = whole[f'{m}_guard'].sum(0)
        result['guards'][m] = dict(zip(('registered','checks','breached'),guard.tolist(),strict=True))
        n,hits = whole[f'{m}_conflict'].sum((0,1)).tolist()
        result['conflict'][m] = dict(count=n,hits=hits,accuracy=hits/n)
    result['cases'] = {str(s):ref.digest(run.DIR/f'{s}.json') for s in run.SEEDS}
    result['exam'] = ref.digest(panel.BANK)
    if NPZ.exists():
        with np.load(NPZ,allow_pickle=False) as z:
            for k,v in whole.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        with NPZ.open('xb') as f:
            np.savez_compressed(f,**whole)
    result['arrays'] = ref.digest(NPZ)
    if OUT.exists():
        assert json.loads(OUT.read_bytes())==result
    else:
        with OUT.open('x') as f:
            json.dump(result,f,indent=1,allow_nan=False)
    print(result['gates'])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true',help='score batches as new classrooms finish')
    parser.add_argument('--jobs',type=int,choices=(1,2,3),default=2)
    args = parser.parse_args()
    keys = run.inputs()
    DIR.mkdir(exist_ok=True)
    pending = set(run.SEEDS)
    deadline = monotonic()+1800.
    while pending:
        ready = [s for s in sorted(pending) if (run.DIR/f'{s}.json').exists()]
        if args.follow and len(ready)<min(4,len(pending)):
            if monotonic()>deadline:
                raise TimeoutError('incomplete classrooms')
            sleep(3.)
            continue
        require(args.follow or len(ready)==len(pending),'missing games')
        parts = [ready[i::args.jobs] for i in range(args.jobs)]
        with ProcessPoolExecutor(args.jobs) as pool:
            completed = sum(pool.map(one,[(s,keys) for s in parts if s]))
            require(completed==len(ready),'missing counts')
        pending.difference_update(ready)
    combine(keys)


if __name__=='__main__':
    main()
