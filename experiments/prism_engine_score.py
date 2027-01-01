"""E33. Replay purchases and old readout access before measuring simultaneous novel tests."""
from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from experiments import prism_engine as sim
from experiments.arc_engine_score import interval, observe, times
from experiments.arc_engine_log_score import boards as board_keys
from experiments.dune_engine import AT, DATA, ROOT, digest, require
from experiments.loom_engine_score import B, draw, historical
from experiments.reef_engine_dev import save
from mqr.studies.arc_engine import L, R
from mqr.studies.loom_engine import extend
from mqr.studies.prism_engine import TASKS, Student

OUT = DATA/'prism_engine.json'
ARMS = (*sim.ARMS,'matched','permuted','copy')


def prepare(seed: int, stream: dict, positions: set) -> dict:
    paths = {}
    for arm,games in stream['paths'].items():
        paths[arm] = []
        for j,g in enumerate(games,0 if arm=='source' else 7):
            require((g['task'],g['domain'],g['review'])==sim.lesson(seed,j,stream['order']),
                    'assignment')
            require(j==g['j'] and g['history'][-2:]==[100,100],'unfinished')
            rows = []
            for k,(t,e) in enumerate(zip(AT,g['events'],strict=True)):
                x,board = observe(g['history'][:t],e['choices'])
                positions.add(board)
                require(e['buy']==sim.purchase(j,k) and g['history'][t]==e['choices'][e['pick']],
                        'purchase or move')
                require((e['ranks'] is not None)==(g['review'] or e['buy']),'missing or extra receipt')
                if e['ranks'] is not None:
                    require(len(e['ranks'])==16 and all(type(y) is int and 0<=y<16 for y in e['ranks']),
                            'unexpected feedback')
                else:
                    require(e['step']==0.,'step without supervision')
                rows.append(extend(x))
            paths[arm].append((g,rows))
    return paths


def replay(seed: int, mode: str, order: list, paths: dict) -> dict:
    pupil = Student('cold' if mode=='matched' else mode,seed,order[0])
    live = mode in sim.ARMS
    trajectory, audits, steps, updates = [],[],[],[]
    path = paths['source']+paths[mode if live else 'bridge']
    for j,(g,views) in enumerate(path):
        task = g['task']
        if j%7==0 and j<21:
            if j:
                pupil.switch(task,j==14)
            trajectory.append([pupil.read(task).copy()])
            steps.append([])
            updates.append([])
        if g['review']:
            audits.append([])
        for e,x in zip(g['events'],views,strict=True):
            pick,margin = pupil.choose(task,x,e['choices'])
            if live:
                require((pick,margin)==(e['pick'],e['margin']),'incorrect live prediction')
            if g['review']:
                a,b = e['ranks'][:2]
                audits[-1].append((int(b>a)-int(a>b))*(2*pick-1))
                require(not e['buy'] and e['step']==0.,'review update')
            elif e['buy']:
                before = pupil.model.updates
                step = pupil.learn(task,x,e['ranks'])
                if live:
                    require(e['step']==step,'incorrect update')
                steps[-1].append(step)
                updates[-1].append(pupil.model.updates-before)
                trajectory[-1].append(pupil.read(task).copy())
    require(len(audits)==5 and all(len(w)==25 for w in trajectory),'schedule')
    if mode!='carry':
        for i,task in enumerate(order):
            require(np.array_equal(trajectory[i][-1],pupil.read(task)),'old head drift')
    return dict(w=np.array(trajectory),audits=np.array(audits),steps=np.array(steps),
                updates=np.array(updates),peak=pupil.peak,final=pupil.size(),drift=pupil.model.drift,
                fixed=len(pupil.model.fixed))


class Exams:
    """All paired board prefixes and task labels remain in the evaluator."""
    def __init__(self, raw: dict, samples: np.ndarray):
        bank = [r for i in range(sim.N) for r in raw[str(i)]]
        for i in range(sim.N):
            for r in raw[str(i)]:
                require(r['history'][:8]==raw[str(i)][0]['history'][:8]
                        and len(r['history'])==AT[1+i%7],'prefix')
        public, ids = zip(*(observe(r['history'],r['choices']) for r in bank))
        self.boards = set(ids)
        self.x = extend(np.array(public))
        p = np.array([r['ranks'] for r in bank])
        self.y = np.sign(p[:,:,R]-p[:,:,L]).transpose(1,0,2).copy()
        self.strict = self.y!=0
        moves = np.array([r['choices'] for r in bank])
        self.ties = moves[:,R]<moves[:,L]
        self.samples = samples
        self.den = self.draw(self.strict.sum(2))
        self.conflicts = {(s,t):self.y[s]*self.y[t]<0 for s in range(3) for t in range(3) if s!=t}
        self.denom = {k:self.draw(v.sum(1)[None,:])[0] for k,v in self.conflicts.items()}
        require(min(v.min() for v in self.denom.values())>0,'empty conflict')

    def draw(self, matrix: np.ndarray) -> np.ndarray:
        """[measure,board] to [measure,replicate], sharing each prefix across domains."""
        return matrix.reshape(len(matrix),sim.N,3).sum(2) @ self.samples.T

    def picks(self, w: np.ndarray) -> np.ndarray:
        fields = (w @ self.x.reshape(-1,w.shape[1]).T).reshape(len(w),len(self.x),16)
        m = fields[:,:,R]-fields[:,:,L]
        return (m>0) | ((m==0)&self.ties)

    def rates(self, picks: np.ndarray, t: int) -> np.ndarray:
        correct = (picks==(self.y[t]>0)) & self.strict[t]
        return self.draw(correct.sum(2))/self.den[t]

    def disagreement(self, source: int, target: int, old: np.ndarray, now: np.ndarray) -> tuple:
        key = (source,target)
        ok = (now==(self.y[target]>0)) & self.conflicts[key]
        joint = ok & (old==(self.y[source]>0))
        return self.draw(np.stack([ok,joint]).sum(2))/self.denom[key]


def measures(mode: str, rows: list, orders: np.ndarray, exam: Exams, users: np.ndarray,
             loose: np.ndarray) -> tuple:
    """Stratify six curricula; reserve unstratified resampling for sensitivity."""
    metrics, trials = {},[]
    categories = {'all':[], 'related':[], 'cross':[], 'has_ownership':[],
                  'only_policy':[], 'to_policy':[], 'to_point':[], 'to_neighbor':[]}
    for i,(row,order) in enumerate(zip(rows,orders,strict=True)):
        checkpoints,estimates = [],[]
        trials.append([])
        for j,t in enumerate(order):
            picks = exam.picks(row['w'][j])
            curve = exam.rates(picks,t)
            first,stable = times(curve.T)
            values = dict(start=curve[0],early=curve[1:9].mean(0),end=curve[-1],
                          half=.5+(curve[-1]-.5)*exam.den[t]/(3*sim.N*120),
                          n80=first,stable=stable,reached=first<25,held=stable<25,
                          free=first==0,paid_held=(stable>0)&(stable<25))
            record = dict(task=int(t),curve=curve[:,0].tolist(),first=int(first[0]),
                          stable=int(stable[0]))
            if j:
                previous = order[j-1]
                available = 0 if t==0 else int(any(d>0 for d in order[:j]))
                category = 'related' if previous>0 and t>0 else 'cross'
                memory = ('to_policy' if t==0 else 'has_ownership' if available else 'only_policy')
                for tag in ('all',category,memory):
                    categories[tag].append((i,j))
                if t>0:
                    categories['to_point' if t==1 else 'to_neighbor'].append((i,j))
                old = picks[-1] if mode=='carry' else checkpoints[-1]
                conflict,joint = exam.disagreement(previous,t,old,picks[-1])
                values.update(conflict=conflict,joint=joint)
                record.update(conflict=float(conflict[0]),joint=float(joint[0]),
                              category=category,memory=memory)
            if j<2:
                if mode=='carry':
                    future = row['w'][j+1:,1:].reshape(-1,row['w'].shape[-1])
                    old_rates = exam.rates(exam.picks(future),t)
                else:
                    old_rates = curve[-1:]
                values.update(worst=np.maximum(0.,curve[-1]-old_rates.min(0)),
                              retained=old_rates[-1])
                record.update(worst=float(values['worst'][0]),retained=float(old_rates[-1,0]))
            checkpoints.append(picks[-1])
            estimates.append(values)
            trials[-1].append(record)
        for j,data in enumerate(estimates):
            for key,value in data.items():
                metrics.setdefault(key,{})[i,j] = value

    def aggregate(key: str, subset: list, weight: np.ndarray) -> np.ndarray:
        mat = np.stack([metrics[key][idx] for idx in subset],1)
        w = weight[:,[i for i,_ in subset]]
        require(w.sum(1).min()>0,'empty sample')
        return (mat*w).sum(1)/w.sum(1)

    result = {}
    for tag,subset in categories.items():
        require(len(subset)>0,'category')
        for key in ('start','early','end','half','n80','stable','reached','held','free','paid_held',
                    'conflict','joint'):
            label = key if tag=='all' else tag+'_'+key
            result[label] = aggregate(key,subset,users)
    for key in ('early','end','conflict','joint','held','stable'):
        result['loose_'+key] = aggregate(key,categories['all'],loose)
    for key in ('worst','retained'):
        result[key] = aggregate(key,[(i,j) for i in range(12) for j in (0,1)],users)
    for key in ('early','end','held','stable'):
        result['source_'+key] = aggregate(key,[(i,0) for i in range(12)],users)
    if mode in sim.ARMS:
        reviews = np.array([r['audits'] for r in rows])
        for name,idx in [('action',[1,2]),('return',[3,4])]:
            p = reviews[:,idx].reshape(len(rows),-1)
            n = users @ (p!=0).sum(1)
            require(n.min()>0,'review denominator')
            result[name] = (users @ (p==1).sum(1))/n
            result[name+'_half'] = (1.+users@p.mean(1))/2.
    return result,trials


def summary(rows: list, live: bool) -> dict:
    audit = np.stack([r['audits'] for r in rows])
    data = dict(peak=max(r['peak'] for r in rows),final=max(r['final'] for r in rows),
                drift=max(r['drift'] for r in rows),fixed=sum(r['fixed'] for r in rows),
                steps=np.stack([r['steps'] for r in rows]).mean((0,2)).tolist(),
                updates=np.stack([r['updates'] for r in rows]).sum((0,2)).tolist())
    if live:
        data['audit'] = [dict(n=x.size,strict=int((x!=0).sum()),correct=int((x==1).sum()))
                         for x in audit.transpose(1,0,2)]
    return data


def accounting(streams: list) -> dict:
    result = {}
    for arm in ('source',*sim.ARMS):
        gs = [g for s in streams for g in s['paths'][arm]]
        events = [e for g in gs for e in g['events']]
        paid = sum(e['buy'] for e in events)
        audit = 8*sum(g['review'] for g in gs)
        require(sum(e['ranks'] is not None for e in events)==paid+audit,'ledger')
        result[arm] = dict(complete=len(gs),black=sum(g['score']>0 for g in gs),
                           paid=paid,audit=audit,skipped=len(events)-audit-paid)
    return result


def main() -> None:
    start = perf_counter()
    raw = json.loads(sim.OUT.read_text())
    require(sim.inputs()==raw['inputs'],'manifest')
    streams = [raw['streams'][str(seed)] for seed in sim.SEEDS]
    orders = np.array([s['order'] for s in streams])
    rows = {a:[] for a in ARMS}
    positions = set()
    for seed,stream in zip(sim.SEEDS,streams,strict=True):
        prepared = prepare(seed,stream,positions)
        for mode in ARMS:
            rows[mode].append(replay(seed,mode,stream['order'],prepared))
        for mode in ('cold','matched','permuted'):
            require(np.array_equal(rows['bridge'][-1]['w'][:,0],rows[mode][-1]['w'][:,0]),
                    'different starting behavior')
        print('checked',seed,flush=True)
    users,boards = draw(orders)
    loose = np.ones_like(users)
    loose[1:] = np.random.default_rng(339773).multinomial(12,np.full(12,1./12),B)
    loose /= 12.
    exam = Exams(raw['tests'],boards)
    earlier = historical()
    old = json.loads(sim.old.OUT.read_text())
    for group in old['tests'].values():
        for e in group:
            earlier.update(board_keys(e['history'],(len(e['history']),)))
    for s in old['streams'].values():
        for path in s['paths'].values():
            for g in path:
                earlier.update(board_keys(g['history'],AT))
    require(len(exam.boards)==3*sim.N and not exam.boards & (positions|earlier),'reused board')
    pairs = {}
    for s,t in [(0,1),(0,2),(1,2)]:
        pairs[TASKS[s]+TASKS[t]] = dict(both=int((exam.strict[s]&exam.strict[t]).sum()),
                                       opposite=int(exam.conflicts[s,t].sum()))
    result = dict(raw=digest(sim.OUT),code=digest(ROOT/'experiments/prism_engine_score.py'),
                  seconds=raw['seconds'],orders=orders.tolist(),seeds=sim.SEEDS,
                  games=accounting(streams),held=len(exam.boards),live=len(positions),prior=len(earlier),
                  pairs=pairs,strict=exam.strict.sum((1,2)).tolist(),replicates=B,
                  trials={},estimates={},difference={},details={})
    baseline = None
    for arm,group in rows.items():
        metrics,trials = measures(arm,group,orders,exam,users,loose)
        result['estimates'][arm] = {k:interval(v) for k,v in metrics.items()}
        result['trials'][arm] = trials
        result['details'][arm] = summary(group,arm in sim.ARMS)
        if baseline is None:
            baseline = metrics
        else:
            result['difference'][arm] = {k:interval(baseline[k]-v) for k,v in metrics.items()}
        print(arm,interval(metrics['early']),interval(metrics['end']),flush=True)
    result['passed'] = all(result['difference'][a]['early'][1]>0
                           for a in ('cold','matched','permuted'))
    save(OUT,result)
    print('passed',result['passed'],'seconds',perf_counter()-start)


if __name__=='__main__':
    main()
